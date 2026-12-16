"""ctllaw.py: the Python mirror of regen-core ctl_legality.rs (control-legality@1), for the producers
(ctlfit fits with it, ctltable checks deletions against it). ctljudge decodes with the real engine, so
drift shows there as WORSE or unexplained words, never a silent pass.
"""

RULES = ("JOINT", "WBAR", "RBAR", "WAIT", "ABS")
FORMAT = "control-legality@1"
REQUIRED = ("format", "joint_classes", "joint_default", "reuse_slots", "absent_slot_needs_no_yield",
            "no_write_barrier", "no_read_barrier", "no_wait")
KNOWN = REQUIRED + ("joint_class", "split", "exempt", "source")
SPLIT_KEYS = ("field", "printed", "renders")
SPLIT_REFINES = ("joint", "no_write_barrier", "no_read_barrier", "no_wait")


def malformed(t):
    """Why the engine would read t as MALFORMED (ctl_legality.rs ControlLegality::parse), or None.
    check() assumes a valid table; the producers call this on every table they evaluate or write."""
    if not isinstance(t, dict):
        return "not an object"
    if t.get("format") != FORMAT:
        return f"format {t.get('format')!r}, this engine reads {FORMAT}"
    for k in t:
        if k not in KNOWN:
            return f"unknown key {k!r}"
    for k in REQUIRED:
        if k not in t:
            return f"missing key {k!r}"
    jc = t["joint_classes"]
    if not isinstance(jc, list) or not jc:
        return "joint_classes: empty or not a list"
    for x in jc:
        if not isinstance(x, str) or len(x) != 128 or any(c not in "0123456789abcdefABCDEF" for c in x):
            return "joint_classes: an entry is not 128 hex digits"
    ok_class = lambda i: isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(jc)   # noqa: E731
    for k in ("joint_class", "split", "exempt"):
        if k in t and not isinstance(t[k], dict):
            return f"{k}: not an object"
    if not ok_class(t["joint_default"]) or not all(ok_class(i) for i in t.get("joint_class", {}).values()):
        return "a joint class index names no joint class"
    rs = t["reuse_slots"]
    if not isinstance(rs, int) or isinstance(rs, bool) or not 0 <= rs < 16:
        return "reuse_slots: not an integer below 16"
    if not isinstance(t["absent_slot_needs_no_yield"], bool):
        return "absent_slot_needs_no_yield: not a bool"
    for k in ("no_write_barrier", "no_read_barrier", "no_wait"):
        if not isinstance(t[k], list) or not all(isinstance(x, str) for x in t[k]):
            return f"{k}: not a list of names"
    for vk, tags in t.get("exempt", {}).items():
        if not isinstance(tags, list) or any(g not in RULES for g in tags):
            return f"exempt {vk}: not a list of rules"
    for vk, entries in t.get("split", {}).items():
        if not isinstance(entries, list) or not entries:
            return f"split {vk}: not a non-empty list"
        for e in entries:
            if not isinstance(e, dict):
                return f"split {vk}: an entry is not an object"
            bad = [k for k in e if k not in SPLIT_KEYS + SPLIT_REFINES]
            if bad:
                return f"split {vk}: unknown key {bad[0]!r}"
            keys = [k for k in SPLIT_KEYS if k in e]
            if len(keys) != 1 or ("printed" in e and e["printed"] is not True):
                return f"split {vk}: exactly one of field, printed: true or renders"
            if "field" in e:
                bad_field = _malformed_field(e["field"])
                if bad_field:
                    return f"split {vk}: field: {bad_field}"
            r = e.get("renders")
            if "renders" in e and not (isinstance(r, int) and not isinstance(r, bool) and r >= 0 or
                                       isinstance(r, list) and 1 <= len(r) <= 8 and
                                       all(isinstance(p, int) and not isinstance(p, bool) and p >= 0 for p in r)):
                return f"split {vk}: renders: not an operand position or a list of 1-8 of them"
            if not any(k in e for k in SPLIT_REFINES):
                return f"split {vk}: an entry refines nothing"
            j = e.get("joint", {})
            if not isinstance(j, dict) or not all(_joint_key(k) is not None and ok_class(i) for k, i in j.items()):
                return f"split {vk}: joint is not {{value: joint class}}"
            for k in ("no_write_barrier", "no_read_barrier", "no_wait"):
                if not isinstance(e.get(k, []), list) or not all(_u64(x) is not None for x in e.get(k, [])):
                    return f"split {vk}: {k} is not a list of key values"
    return None


def _joint_key(k):
    """The u64 the engine reads from a joint key (`str::parse::<u64>`: an optional '+', then ASCII digits,
    below 2**64; so "+1" and "01" are both 1), or None when it refuses the key."""
    if not isinstance(k, str):
        return None
    d = k[1:] if k.startswith("+") else k
    if not d or not (d.isascii() and d.isdigit()):
        return None
    v = int(d)
    return v if v < 1 << 64 else None


def _joint_class(j, k):
    """The joint class a split entry's `joint` gives key value k, or None: the engine parses every key to a u64
    and inserts them in document order, so of the spellings of one value the last one wins."""
    hit = None
    for key, c in j.items():
        if _joint_key(key) == k:
            hit = c
    return hit


def _malformed_field(f):
    """Why ctl_legality.rs parse_split refuses a split `field`, or None: a non-empty list of [start, width]
    windows (no single-window shorthand), each 1+ bits wide inside the word, at most 32 bits in all."""
    if not isinstance(f, list):
        return "not a list"
    width = 0
    for x in f:
        if not isinstance(x, list) or len(x) != 2:
            return "a window is not [start, width]"
        st, n = _u64(x[0]), _u64(x[1])
        st, n = ((1 << 64) - 1 if st is None else st), (0 if n is None else n)
        if n == 0 or st + n > 128:
            return f"window {x} is outside the word"
        width += n
    if not f or width > 32:
        return "no window, or wider than 32 bits"
    return None


def getf(ic, s, n):
    return (ic >> s) & ((1 << n) - 1)


def joint(ic):
    """The joint field j = [105,5] | [122,4] << 5 (stall, yield, reuse; LSB first)."""
    return getf(ic, 105, 5) | (getf(ic, 122, 4) << 5)


def never_legal(rows, keep=lambda wi: True):
    """NEVER (ctlfit): joint values the kept witnesses' J words take that no kept word of any kind takes
    legally (rows: (vk, witness, kind, ic, legal)). B and W words count, since NEVER joins the default
    class; keep() lets the hold-out fit on even witnesses only.
    """
    seen, ok = set(), set()
    for vk, wi, kind, ic, legal in rows:
        if not keep(wi):
            continue
        if kind == "J":
            seen.add(joint(ic))
        if legal:
            ok.add(joint(ic))
    return frozenset(seen - ok)


def wins(f):
    return [tuple(x) for x in f] if f and isinstance(f[0], list) else [tuple(f)]


def keyval(ic, f):
    v = sh = 0
    for s, n in wins(f):
        v |= getf(ic, s, n) << sh
        sh += n
    return v


def operand_slots(o):
    """The reuse slots an operand names: its reuse_bit, or a flags entry named "reuse" (sm_103a SHF_0219 Rb)."""
    m = 0
    rb = o.get("reuse_bit")
    if isinstance(rb, int) and 122 <= rb < 126:
        m |= 1 << (rb - 122)
    for f in o.get("flags") or []:
        if isinstance(f, dict) and f.get("name") == "reuse" and isinstance(f.get("bit"), int) and 122 <= f["bit"] < 126:
            m |= 1 << (f["bit"] - 122)
    return m


def declared_slots(v):
    """Bit k set when an operand of v names reuse bit 122 + k (ctl_legality.rs slots_of)."""
    m = 0
    for o in (v or {}).get("operands") or []:
        m |= operand_slots(o)
    return m


def _target(t, ln):
    if t == -1:
        return (1 << ln) - 1
    return None if t < 0 else t


def simple_when(o):
    """True when o's presence is its emit_when alone, in the bit/field vocabulary this mirror reads
    (decoder::operand_renders: no emit_force_when, not emit never, every condition a bit or field test)."""
    ew = o.get("emit_when")
    if not isinstance(ew, list) or "emit_force_when" in o or o.get("emit") == "never":
        return False
    for c in ew:
        if not isinstance(c, dict):
            return False
        if "bit" in c:
            continue
        if "field" in c and isinstance(c["field"], list) and c["field"]:
            continue
        return False
    return True


def when_holds(ic, when):
    for c in when:
        if "bit" in c:
            if getf(ic, c["bit"], 1) != c.get("bit_equals", 1):
                return False
            continue
        f = c["field"]
        raw, ln = (keyval(ic, f), sum(n for _, n in wins(f))) if isinstance(f[0], list) else (getf(ic, f[0], f[1]), f[1])
        if "value_in" in c:
            if raw not in set(c["value_in"]):
                return False
            continue
        if "equals" in c:
            t = _target(c["equals"], ln)
            if t is None or raw != t:
                return False
            continue
        t = _target(c.get("not_equals", 0), ln)
        if t is None or raw == t:
            return False
    return True


class NotMirrored(Exception):
    """A renders split on an operand whose presence this mirror does not read (see operand_present)."""


class MissingOperand(Exception):
    """A renders position the variant does not have: the engine refuses the word (MALFORMED)."""


def operand_present(ic, o):
    """decoder::operand_renders for the operands the producers key splits on: one with no presence rule
    at all renders, a simple_when one renders when its emit_when holds.  Anything else (emit_force_when,
    emit nonsentinel/nonzero/never, an op_index condition) is not mirrored and raises NotMirrored."""
    if not any(k in o for k in ("emit_when", "emit_force_when", "emit")):
        return True
    if simple_when(o):
        return when_holds(ic, o["emit_when"])
    raise NotMirrored(f"operand presence {({k: o[k] for k in ('emit', 'emit_when', 'emit_force_when') if k in o})}")


def split_key(sp, v, ic, printed, present=None):
    """The key value of split sp ({"field"} | {"printed"} | {"renders": position or [positions]}) on ic;
    printed = the printed slot mask, or a zero-argument callable returning it.  renders: bit i set when the
    i-th named operand renders, by present(ic, operand) (default operand_present, the simple_when subset)."""
    if sp.get("printed"):
        return printed() if callable(printed) else printed
    if "renders" in sp:
        pos = sp["renders"] if isinstance(sp["renders"], list) else [sp["renders"]]
        ops = (v or {}).get("operands") or []
        if any(p >= len(ops) for p in pos):
            raise MissingOperand(f"renders position {max(pos)} of {len(ops)} operands")
        present = present or operand_present
        return sum(int(present(ic, ops[p])) << i for i, p in enumerate(pos))
    return keyval(ic, sp["field"])


# The engine's full presence decision, for the routing mirror (tools/variant_resolve.py), which
# needs
# the printed mask exactly as slots_of computes it: clause-for-clause ports; operand_decorated is
# passed in.

def _u64(x):
    return x if isinstance(x, int) and not isinstance(x, bool) and 0 <= x < 1 << 64 else None


def _i64(x):
    return x if isinstance(x, int) and not isinstance(x, bool) and -(1 << 63) <= x < 1 << 63 else None


def _pair(p):
    """(start, len) of a [start, len] window, each 0 when absent or not an unsigned integer (serde unwrap_or(0))."""
    st = _u64(p[0]) if len(p) > 0 else None
    ln = _u64(p[1]) if len(p) > 1 else None
    return (st or 0, ln or 0)


def field_value(bits, ic):
    v = consumed = 0
    for w in bits:
        if not isinstance(w, list):
            continue
        st, ln = _pair(w)
        if consumed < 128:
            v |= getf(ic, st, ln) << consumed
        consumed += ln
    return v, consumed


def _in_set(vals, raw):
    return any(_u64(x) == raw for x in vals)


def cond_holds(v, ic, when):
    """decoder::conditional_holds: every clause holds (bit; field, one window or a window list, with value_in,
    equals or not_equals; op_index, the operand's first bits window, with value_in or equals)."""
    if not isinstance(when, list):
        return False
    ops = (v or {}).get("operands")
    ops = ops if isinstance(ops, list) else None
    for c in when:
        if not isinstance(c, dict):
            return False
        b = _u64(c.get("bit"))
        if b is not None:
            want = _u64(c.get("bit_equals"))
            if getf(ic, b, 1) != (1 if want is None else want):
                return False
            continue
        fld = c.get("field")
        if isinstance(fld, list):
            if fld and isinstance(fld[0], list):
                raw, ln = field_value(fld, ic)
            else:
                st, ln = _pair(fld)
                raw = getf(ic, st, ln)
            if isinstance(c.get("value_in"), list):
                if not _in_set(c["value_in"], raw):
                    return False
                continue
            eq = _i64(c.get("equals"))
            if eq is not None:
                t = _target(eq, ln)
                if t is not None and raw == t:
                    continue
                return False
            ne = _i64(c.get("not_equals"))
            t = _target(0 if ne is None else ne, ln)
            if t is not None and raw != t:
                continue
            return False
        idx = _u64(c.get("op_index"))
        if idx is None or ops is None or idx >= len(ops) or not isinstance(ops[idx], dict):
            return False
        bits = ops[idx].get("bits")
        if not isinstance(bits, list) or not bits or not isinstance(bits[0], list):
            return False
        st, ln = _pair(bits[0])
        raw = getf(ic, st, ln)
        if isinstance(c.get("value_in"), list):
            if not _in_set(c["value_in"], raw):
                return False
            continue
        eq = _i64(c.get("equals"))
        t = None if eq is None else _target(eq, ln)
        if t is None or raw != t:
            return False
    return True


def when_verdict(v, ic, o):
    """decoder::operand_when_verdict: True (emit_force_when holds), False (emit never, or emit_when fails),
    the emit_when verdict, or None when no presence rule decides."""
    if "emit_force_when" in o and cond_holds(v, ic, o["emit_force_when"]):
        return True
    if o.get("emit") == "never":
        return False
    if "emit_when" in o:
        return cond_holds(v, ic, o["emit_when"])
    return None


def operand_renders(v, ic, o, decorated):
    """decoder::operand_renders: the when verdict, then constant text, then the emit nonsentinel / nonzero
    elision unless decorated(o, v, ic) (the engine's operand_decorated) says a decoration renders."""
    w = when_verdict(v, ic, o)
    if w is False:
        return False
    if isinstance(o.get("constant_text"), str) or w is True:
        return True
    emit = o.get("emit")
    if emit in ("nonsentinel", "nonzero") and isinstance(o.get("bits"), list):
        fv, flen = field_value(o["bits"], ic)
        elided = fv == (1 << min(flen, 128)) - 1 if emit == "nonsentinel" else fv == 0
        if elided and not decorated(o, v, ic):
            return False
    return True


def printed_slots(v, ic, decorated):
    """The printed half of ctl_legality.rs slots_of: bit k set when an operand naming reuse bit 122 + k renders
    on ic (constant-text and bundle operands print no .reuse)."""
    m = 0
    for o in (v or {}).get("operands") or []:
        if not isinstance(o, dict):
            continue
        bit = operand_slots(o)
        if not bit or "constant_text" in o or o.get("bundle") is True:
            continue
        if operand_renders(v, ic, o, decorated):
            m |= bit
    return m


def check(t, vk, v, ic, printed, renders=None):
    """ctl_legality.rs ControlLegality::check, rule for rule; None when legal.  printed: the reuse slots the
    routed form prints on ic (the engine's slots_of; the producers read it from the grid's probes), or a
    zero-argument callable returning them, called at most once and only when a rule reads them.  renders:
    present(ic, operand) for `renders` splits (default operand_present).
    t must be a table malformed() passes (the engine refuses every word of one it does not)."""
    if callable(printed):
        memo, compute = [], printed

        def printed():
            if not memo:
                memo.append(compute())
            return memo[0]
    ex = set(t.get("exempt", {}).get(vk, []))
    i = t.get("joint_class", {}).get(vk, t.get("joint_default"))
    nw, nr = vk in t.get("no_write_barrier", []), vk in t.get("no_read_barrier", [])
    nwait = vk in t.get("no_wait", [])
    joint_set = False
    try:
        keyed = [(sp, split_key(sp, v, ic, printed, renders)) for sp in t.get("split", {}).get(vk, [])]
    except MissingOperand:
        return "MALFORMED"      # the engine refuses the word, before any rule
    for sp, k in keyed:
        if not joint_set:
            c = _joint_class(sp.get("joint", {}), k)
            if c is not None:
                i, joint_set = c, True
        nw = nw or k in sp.get("no_write_barrier", [])
        nr = nr or k in sp.get("no_read_barrier", [])
        nwait = nwait or k in sp.get("no_wait", [])
    if i is not None and int(t["joint_classes"][i], 16) >> joint(ic) & 1 and "JOINT" not in ex:
        return "JOINT"
    if getf(ic, 110, 3) != 7 and nw and "WBAR" not in ex:
        return "WBAR"
    if getf(ic, 113, 3) != 7 and nr and "RBAR" not in ex:
        return "RBAR"
    if getf(ic, 116, 6) != 0 and nwait and "WAIT" not in ex:
        return "WAIT"
    r = getf(ic, 122, 4)
    slots = t.get("reuse_slots", 0)
    if (t.get("absent_slot_needs_no_yield") and getf(ic, 109, 1) and r & slots and "ABS" not in ex
            and declared_slots(v) and r & slots & ~(printed() if callable(printed) else printed)):
        return "ABS"
    return None
