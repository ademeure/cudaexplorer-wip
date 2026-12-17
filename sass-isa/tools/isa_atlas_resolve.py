"""Resolve SASS lines as someone wrote them to ISA-atlas targets
(`sass-isa/atlas-resolve@1`, and `sass-isa/atlas-lines@1` for many lines)."""
from __future__ import annotations

import collections
import functools
import math
import os
import re
import threading
import time
import urllib.parse

import isa_atlas_doc
import isa_atlas_timing as _AT
from rsi_core import identity
from isa_atlas_forms import (ENGINE_VERSION, GLOSSARY_PATH, ResolveError, _KIND_TEMPLATES,
                             _align_sample, _split_head, _split_top, _token_fits, token_class)


FORMAT_RESOLVE = "sass-isa/atlas-resolve@1"
RESOLVE_CONTEXTS = ("listing", "inline")
RESOLVE_TEXT_MAX = 512
# A misspelt mnemonic: build documents for the nearest (two edits at most),
# closest and busiest first; this bounds a cold resolve.
RESOLVE_FUZZY_CAP = 6
RESOLVE_ALTERNATIVES = 3

# Costs: lower is closer. tests/test_isa_atlas.py pins what they do, not values.
W_MNEM_EDIT = 4.0        # per edit of the mnemonic; the uniform twin costs one
W_TOK_SYNONYM = 1.0      # U64 read as 64; a PTX name read as the head's token
W_TOK_EDIT = 2.0         # per edit of a misspelt modifier
W_TOK_DROP = 6.0         # a written modifier the target does not print
W_TOK_ADD_REQ = 1.0      # the target prints a token on an axis with no "none"
W_TOK_ADD_OPT = 4.0      # the target prints an optional token nobody wrote
W_DECLARED = 2.5         # the target combination is a schema hypothesis
W_ORDER_KEEP = -0.25     # the written order is already nvdisasm's
W_OP_LOOSE = 1.0         # an operand fits its slot only loosely
W_OP_WRONG = 6.0         # an operand does not fit its slot's kind
W_OP_MISSING = 3.0       # a slot nvdisasm prints was not written
W_OP_EXTRA = 4.0         # a written operand has no slot
W_ROWS = 0.01            # per decade of corpus rows: breaks ties


# A named scratch register's name, after its class (VP_keep, D_t0): vsass.REG_NAME, held to it by
# studio/kernelscope/tests/test_vsass_classes.py. Its first character is a lowercase letter, '_' or '-' (not before a
# digit), so VP0 stays a number and QNAN an immediate.
REG_NAME = '(?:[a-z_]|-(?![0-9]))(?:[A-Za-z0-9_]|-(?![0-9]))*(?!(?:[A-Za-z0-9_]|-(?![0-9])))'
# a number or a name after a class (the scratch patterns below take no re.I)
_VNUM = r"(?:\d+\b|%s)" % REG_NAME
# a scratch predicate in the re.I guard and negation patterns: a numbered one in any case, as before, and a named one
# only as written, class and all, as inline SASS reads it (syntax.py's _VPRED_RE), so `!vptr` stays a binder
_VPRED = r"(?:U?VP\d+\b|(?-i:U?VP%s))" % REG_NAME
_RS_WIDTH_SYN = re.compile(r"^[USB](8|16|32|64|128|256)$")
_RS_GUARD = re.compile(r"^@!?(?:U?P[0-6T]|%s)$" % _VPRED, re.I)
_RS_LABEL = re.compile(r"^[A-Za-z_.$][\w.$]*\s*:$")
_RS_SPAN_TOKEN = re.compile(r"^(?:!|[SsYyWwRrBb][-0-9,]*)$")
# KernelScope inline references (inline_sass/syntax.py): $x, !x, !$x with an
# optional unit. `!P0`, `!PT`, `!VP0` and `!VP_keep` negate a predicate instead.
_RS_REF = re.compile(r"(?<![\w$!.])(?P<kind>[$!])(?:(?<=!)\$)?(?P<name>[A-Za-z_]\w*)"
                     r"(?:\.(?:[0-7]|[xyzw]|lo|hi)(?!\w))?")
# an inline row's short reuse flag (`$a.r`, `|R4|.r`, `Vtmp-.r`): the pattern of syntax.py's long_reuse
_RS_SHORT_REUSE = re.compile(r"(?<=[\w\]|}\-])\.r(?!\w)")
# a negated predicate at a place in a row (`!P0`, `!VP_keep`, `!VP-tmp`), its name ended as _RS_REF ends a
# binder (\w), so `!P0é` stays a binder, as syntax.py reads it
_RS_NEG = re.compile(r"(?:U?P[0-6T]|%s|U?R\d+|U?RZ)(?!\w|-(?![0-9]))" % _VPRED, re.I)
# KernelScope vsass register classes (name, file, group size); held to
# vsass.VREG_CLASSES by studio/kernelscope/tests/test_vsass_classes.py.
VREG_CLASSES = (
    ("V", "R", 1), ("E", "R", 1), ("O", "R", 1),
    ("D", "R", 2), ("Q", "R", 4), ("X", "R", 8),
    ("UV", "UR", 1), ("UD", "UR", 2), ("UQ", "UR", 4), ("UX", "UR", 8),
)

VREG_ALIASES = {"EV": "E", "OV": "O", "DV": "D", "QV": "Q", "XV": "X", "UDV": "UD", "UQV": "UQ", "UXV": "UX"}
TOKEN_START = r"(?<![\w$.])"

def _vreg_re(file):
    """A scratch register of `file`'s classes, numbered or named, longest class first. A group
    member (Q1.z, UX0.5, Q_y.z) is one register; `.64` after D0 is the address pair suffix."""
    names = [n for n, f, _ in VREG_CLASSES if f == file]
    names += [old for old, new in VREG_ALIASES.items() if new in names]
    names.sort(key=lambda n: (-len(n), n))
    # after `#` a word is a plan define (#Dsize), not a register
    return re.compile(TOKEN_START + r"(?<!#)(?:%s)%s(?:\.(?:[xyzw]|[0-7])(?!\w))?" % ("|".join(names), _VNUM))


_RS_VREG = ((re.compile(r"(?<!#)\bUVP%s" % _VNUM), "UP1"), (re.compile(r"(?<!#)\bVP%s" % _VNUM), "P1"),
            (_vreg_re("UR"), "UR8"), (_vreg_re("R"), "R8"))
# lower-case registers (r0, ur4, pt, sr_tid.x); keywords keep their case
_RS_LOWER = re.compile(r"\b(?:u?r|u?p)(?:\d+|z|t)\b|\bsr_\w+(?:\.[xyzw])?", re.I)
_RS_SENTINEL = ("PT", "!PT", "RZ", "URZ", "UPT", "!UPT")


def _rs_osa(a: str, b: str) -> int:
    """Optimal string alignment distance (edits, adjacent swaps count one)."""
    la, lb = len(a), len(b)
    d = [[i] + [0] * lb for i in range(la + 1)]       # d[i][0] = i
    d[0] = list(range(lb + 1))                          # d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]


def _rs_is_span(group: str) -> bool:
    """A `{...}` group is a control span when every token is a span token and
    one is an S field (KernelScope's rule); `{R4, R5}` is an operand list."""
    body = group.strip()
    if not (body.startswith("{") and body.endswith("}")):
        return False
    body = body[1:-1].strip()
    if body.startswith("!"):
        body = body[1:].strip()
    toks = body.split()
    return bool(toks) and all(_RS_SPAN_TOKEN.match(t) for t in toks) \
        and any(t[:1] in "Ss" for t in toks)


def _rs_lex(text: str) -> dict:
    """One line as written: guard, head and its span in `text`, operands,
    control span. Comments, the editor's `[0x10]`/`[NEW]` origin, a control
    span and `;` are blanked, not cut, so `at` indexes `text` itself."""
    def blank(s, a, b):
        return s[:a] + " " * (b - a) + s[b:]
    # a `/*` without its `*/`, like `//`, runs to the end
    s = re.sub(r"/\*.*?\*/|/\*.*|//.*", lambda m: " " * len(m.group(0)), text, flags=re.S)
    span = None
    m = re.match(r"\s*(\[(?:0x[0-9a-fA-F]+|NEW)\])", s)
    if m:
        s = blank(s, *m.span(1))
    m = re.match(r"\s*(\{[^{}]*\})", s)
    if m and _rs_is_span(m.group(1)):
        span = m.group(1)
        s = blank(s, *m.span(1))
    for _ in range(2):              # `... {S5} ;` and `... ; {S5}`
        t = s.rstrip()
        if t.endswith(";"):
            s = blank(s, len(t) - 1, len(t))
            t = s.rstrip()
        m = re.search(r"(\{[^{}]*\})\s*$", t)
        if m and span is None and _rs_is_span(m.group(1)):
            span = m.group(1)
            s = blank(s, *m.span(1))
    guard = ""
    m = re.match(r"\s*(@\S*)", s)
    if m:
        guard = m.group(1)
        s = blank(s, *m.span(1))
    m = re.match(r"\s*(\S+)", s)
    head, at, rest = "", None, ""
    if m:
        head, at, rest = m.group(1), [m.start(1), m.end(1)], s[m.end(1):]
    return {"guard": guard, "head": head, "at": at, "operands": _split_top(rest), "span": span}


def _rs_fit_text(op: str, context: str, read: dict) -> str:
    """A written operand as plain SASS; `read` collects what was read through."""
    s = op.strip()
    if context == "inline":
        s = _RS_SHORT_REUSE.sub(".reuse", s)
        if "desc[AUTO]" in s:
            s = s.replace("desc[AUTO]", "desc[UR4]")
            read["desc"] = True

        def ref(m):
            # `!P0` negates a predicate, but `!$VPtr` is a binder's last use: the `$` says binder (syntax.py)
            # The name is read from the text on, not from the reference's \w name, because a named predicate may
            # hold a '-' (`!VP-tmp`)
            if m.group("kind") == "!" and "$" not in m.group(0) and _RS_NEG.match(s, m.start("name")):
                return m.group(0)
            read.setdefault("binders", []).append(m.group(0))
            return "R8"
        s = _RS_REF.sub(ref, s)
        for rx, rep in _RS_VREG:
            def vsub(m, rep=rep):
                read.setdefault("scratch", []).append(m.group(0))
                return rep
            s = rx.sub(vsub, s)
    s = s.replace(".reuse", "")
    up = _RS_LOWER.sub(lambda m: m.group(0).upper(), s)
    if up != s:
        read["lower"] = True
    return up


def _rs_names(xs: list, cap: int = 4) -> str:
    out = list(dict.fromkeys(xs))
    return ", ".join(out[:cap]) + (", …" if len(out) > cap else "")


class _RsDoc:
    """What resolve reads from one shared atlas-op@1 document."""

    def __init__(self, d: dict):
        self.d = d
        self.mn = d["mnemonic"]
        self.axes = d["axes"]
        self.has_none = [any(v["tok"] == "" for v in ax["values"]) for ax in self.axes]
        self.vocab = {}                  # TOKEN -> the token as the atlas spells it
        for ax in self.axes:
            for v in ax["values"]:
                if v["tok"]:
                    self.vocab.setdefault(v["tok"].upper(), v["tok"])
        self.forms = {f["id"]: f for f in d["forms"]}
        # Candidates: seen combinations, listed declared ones (atlas.js d<i>),
        # and a seen head that a form only declares (t<i>), which only the
        # row's bytes can pick.
        self.pool = [{"id": c["id"], "vals": c["vals"], "head": c["head"], "rows": c["rows"],
                      "forms": dict(c["forms"]), "seen": True} for c in d["combos"]]
        for i, c in enumerate((d.get("declared") or {}).get("combos") or []):
            toks = [t for t in c["vals"] if t]
            self.pool.append({"id": f"d{i}", "vals": c["vals"], "rows": 0, "seen": False,
                              "head": self.mn + ("." + ".".join(toks) if toks else ""),
                              "forms": {f: 0 for f in c["forms"]}})
        for i, c in enumerate(d["combos"]):
            only = [f for f in c.get("decl_forms") or [] if f not in c["forms"]]
            if only:
                self.pool.append({"id": f"t{i}", "vals": c["vals"], "rows": 0, "seen": False,
                                  "head": c["head"], "forms": {f: 0 for f in only},
                                  "twin": c["id"]})
        # PTX's own name for a one-token head (rsqrt -> RSQ), from the oracle lowerings
        self.ptx = {}
        for c in d["combos"]:
            toks = [t for t in c["vals"] if t]
            if len(toks) != 1:
                continue
            for x in (c.get("ptx") or {}).get("oracle") or []:
                name = str(x.get("ptx") or "").split(".")[0].upper()
                if name and name not in self.vocab:
                    self.ptx.setdefault(name, collections.Counter())[toks[0]] += c["rows"]
        for c in self.pool:
            # Where the head prints each token. A token on no axis (nvdisasm's
            # ???0) is an extra, matched where written and never pinned (key -1-k).
            ht = c["head"].split(".")[1:]
            up = [t.upper() for t in ht]
            have, taken, pos = {}, set(), {}
            for j, t in enumerate(c["vals"]):
                if not t:
                    continue
                have.setdefault(t.upper(), []).append(j)
                parts = t.upper().split(".")
                at = next((s for s in range(len(up) - len(parts) + 1)
                           if up[s:s + len(parts)] == parts
                           and not taken & set(range(s, s + len(parts)))), None)
                pos[j] = len(up) + j if at is None else at
                if at is not None:
                    taken.update(range(at, at + len(parts)))
            extra = []
            for s_, t in enumerate(ht):
                if t and s_ not in taken:
                    pos[-1 - len(extra)] = s_
                    have.setdefault(t.upper(), []).append(-1 - len(extra))
                    self.vocab.setdefault(t.upper(), t)
                    extra.append(t)
            c["have"], c["extra"], c["pos"] = have, extra, pos
        self.multi = {s["label"] for s in d.get("slots") or [] if len(s["kinds"]) > 1}
        self.fits: dict = {}


def _rs_read_token(v: _RsDoc, w: str, known_by: dict, known: set, g: dict, arch: str) -> list:
    """One written modifier's readings [(token, cost, kind, note)]."""
    mn, W = v.mn, w.upper()
    if W in v.vocab:
        return [(v.vocab[W], 0.0, "exact", None)]
    m = _RS_WIDTH_SYN.match(W)
    if m and m.group(1) in v.vocab:
        return [(v.vocab[m.group(1)], W_TOK_SYNONYM, "synonym",
                 f"{w} read as .{m.group(1)}: {mn} prints the width alone")]
    # A real modifier of another instruction (RN on FFMA) is never respelt
    # into a real token of this one (RN -> RZ would change the rounding).
    if W in known:
        cls = token_class(g, mn, W)
        js = [j for j, ax in enumerate(v.axes) if cls and cls in (ax.get("classes") or [])]
        if js and all(v.has_none[j] for j in js):
            ax = v.axes[js[0]]
            vals = [x["tok"] or "none" for x in ax["values"]]
            note = (f"{mn} prints no {w}; its {ax.get('label') or 'modifier'} takes "
                    + ", ".join(vals[:8]) + (", …" if len(vals) > 8 else ""))
            return [(None, W_TOK_DROP / 2, "drop-class", note)]
        users = [o for o, toks in known_by.items() if W in toks][:3]
        return [(None, W_TOK_DROP, "drop",
                 f"{w} is a modifier of {', '.join(users)}, not of {mn}; left out")]
    alias = v.ptx.get(W)
    if alias:
        canon = alias.most_common(1)[0][0]
        return [(canon, W_TOK_SYNONYM, "ptx",
                 f"{w} is PTX's name; ptxas lowers {w.lower()} to {mn}.{canon}")]
    cands = []                  # (edits, 0 when the real token prefixes what was written)
    for tu, canon in v.vocab.items():
        dist = _rs_osa(W, tu)
        if dist <= (1 if len(W) <= 4 else 2):
            cands.append((dist, 0 if len(tu) >= 2 and W.startswith(tu) else 1, canon))
    if not cands:
        return [(None, W_TOK_DROP, "drop", f"{mn} has no {w} on {arch}; left out")]
    cands.sort(key=lambda x: (x[0], x[1]))
    tied = [c for c in cands if c[:2] == cands[0][:2]]
    reads = []
    for dist, _pre, canon in tied:
        alt = ", ".join(c[2] for c in tied if c[2] != canon)
        note = f"{mn} has no {w}; read as {canon}" + (f" (as close: {alt})" if alt else "")
        reads.append((canon, W_TOK_EDIT * dist, "ambiguous" if alt else "respell", note))
    return reads


def _rs_combo_cost(v: _RsDoc, combo: dict, reads: list, order_: list) -> "tuple[float, list]":
    """(cost, notes) of one combination against the written modifiers."""
    cost, used, noted, placed = 0.0, set(), {}, {}
    for i in order_:
        best = None
        for canon, c, kind, note in reads[i]:
            free = [] if canon is None else [j for j in combo["have"].get(canon.upper(), ()) if j not in used]
            if canon is None or free:
                cand = (c, kind, note, free[0] if free else None)
            else:
                cand = (c + W_TOK_DROP, "drop" if kind == "exact" else kind,
                        f"{canon} is not in {combo['head']}", None)
            if best is None or cand[0] < best[0]:
                best = cand
        cost += best[0]
        if best[2]:
            noted[i] = (best[1], best[2])
        if best[3] is not None:
            used.add(best[3])
            placed[i] = best[3]
    notes = [noted[i] for i in sorted(noted)]
    order = [combo["pos"][placed[i]] for i in sorted(placed)]
    for k, t in enumerate(combo.get("extra") or ()):
        if -1 - k not in used:
            cost += W_TOK_ADD_REQ
            notes.append(("add", f"{combo['head']} prints .{t}"))
    for j, t in enumerate(combo["vals"]):
        if t and j not in used:
            what = v.axes[j].get("label") or "modifier"
            if not v.has_none[j]:
                cost += W_TOK_ADD_REQ
                notes.append(("add", f"{v.mn} always prints its {what}: .{t} added"))
            else:
                cost += W_TOK_ADD_OPT
                notes.append(("add-opt", f".{t} ({what}) added"))
    if not combo["seen"]:
        cost += W_DECLARED
        notes.append(("hypothesis", f"no corpus row prints {combo['head']}"
                      + (" with this form" if combo.get("twin") else "")
                      + "; the schema declares it (ask nvdisasm)"))
    if order == sorted(order):
        cost += W_ORDER_KEEP
    elif len(order) > 1:
        notes.append(("reorder", f"nvdisasm prints {combo['head']}"))
    return cost, notes


def _rs_fit(A_tok: str, kind: str) -> int:
    """How well a written operand fits a slot kind (2, 1, 0): an address fits
    fully only with the same register files; `???` fits any slot loosely."""
    if A_tok.startswith("???"):
        return 1
    f = _token_fits(A_tok, kind)
    if f == 2 and "[" in kind and "[" in A_tok:
        want = sorted(re.findall(r"\b(UR|R)\{", _KIND_TEMPLATES.get(kind, "")))
        got = sorted(k for k, _ in re.findall(r"\b(UR|R)(\d+|Z)\b", A_tok))
        if want and want != got:
            return 1
    return f


_RS_SHAPE_TOK = re.compile(r"\?\?\?\d*|0x[0-9a-fA-F]+(?![\w.])"
                           r"|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.])"
                           r"|[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")
_RS_SHAPE_REG = re.compile(r"(UR|UP|R|P)(?:\d+|Z|T)")
_RS_SHAPE_NUM = re.compile(r"0x[0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|INF|QNAN|NAN",
                           re.I)


@functools.lru_cache(maxsize=8192)
def _rs_shape(tok: str) -> str:
    """An operand's print shape: register files, prefixes, immediates (I),
    words (W) and `???` in place; values, suffixes, signs, an address offset
    and repeats in a {list} dropped. `[R4.64+UR3+0x5]` is `[R+UR]`."""
    s = re.sub(r"\s+", "", tok)

    def one(m):
        t = m.group(0)
        if t.startswith("???"):
            return "???"
        if m.end() < len(s) and s[m.end()] == "[":
                return t
        base = t.split(".")[0]
        r = _RS_SHAPE_REG.fullmatch(base)
        if r:
            return r.group(1)
        if re.fullmatch(r"U?PR", base):
            return base
        return "I" if _RS_SHAPE_NUM.fullmatch(t) else "W"
    s = _RS_SHAPE_TOK.sub(one, s)
    s = re.sub(r"[!~|]", "", s).replace("-", "+")
    s = re.sub(r"(^|[\[{(,])\++", r"\1", s)
    s = re.sub(r"\++", "+", s)
    s = re.sub(r"(?<=[^\[+])\+I(?=\])", "", s)   # an offset prints only when not 0
    return re.sub(r"\{([^{}]*)\}", lambda m: "{" + ",".join(dict.fromkeys(m.group(1).split(","))) + "}", s)


def _rs_slot_fit(A_tok: str, kind: str, p_tok: "str | None") -> int:
    """_rs_fit at a slot whose print is known (`p_tok`, the form's sample
    token). The print is the oracle: an operand of its shape fits fully; a
    register or immediate of another shape (bracketed vs bare) is loose. A
    `???` print judges nothing."""
    f = _rs_fit(A_tok, kind)
    if p_tok is None:
        return f
    shape, p_shape = _rs_shape(A_tok), _rs_shape(p_tok)
    if f == 2 and kind in ("R", "UR", "I", "FI") and shape != p_shape and p_shape != "???":
        return 1
    if f < 2 and shape == p_shape:
        return 2
    return f


def _rs_form_cost(v: _RsDoc, fid: str, written: list, shown: "list | None" = None) -> tuple:
    """(cost, notes, slots): the written operands aligned to one form's slots
    by DP. `shown`: the operands as written, for the notes."""
    if not written:
        # a head alone: nothing is missing and the rows pick the form
        return (0.0, [], [])
    key = (fid, tuple(written), tuple(shown) if shown else None)
    said = shown or written
    hit = v.fits.get(key)          # views may be shared by concurrent requests
    if hit is not None:
        return hit
    f = v.forms[fid]
    ops = [o for o in f["operands"] if not o["never"]]
    sg, sh, rest = _split_head(f.get("sample") or "")
    samp = _split_top(rest)
    # operands the form's own print leaves out: none if it printed none, unknown without a sample
    printed = _align_sample(samp, [o["kind"] for o in ops], _rs_fit) if samp else \
        ([None] * len(ops) if sh else None)
    n, m = len(written), len(ops)
    INF = float("inf")
    best = [[INF] * (m + 1) for _ in range(n + 1)]
    move: list = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0

    def skip_cost(j):
        if ops[j]["cond"] or (printed is not None and printed[j] is None):
            return 0.0
        return W_OP_MISSING + 0.01 * (m - j)      # a tie makes the later slot missing
    for i in range(n + 1):
        for j in range(m + 1):
            b = best[i][j]
            if b == INF:
                continue
            if i < n and j < m:
                fv = _rs_slot_fit(written[i], ops[j]["kind"], printed[j] if printed else None)
                c = b + (0.0, W_OP_LOOSE, W_OP_WRONG)[2 - fv]
                if c < best[i + 1][j + 1]:
                    best[i + 1][j + 1], move[i + 1][j + 1] = c, ("take", i, j, fv)
            if j < m and b + skip_cost(j) < best[i][j + 1]:
                best[i][j + 1], move[i][j + 1] = b + skip_cost(j), ("skip", i, j, None)
            extra = b + W_OP_EXTRA + 0.01 * (n - i)  # a tie makes the last operand extra
            if i < n and extra < best[i + 1][j]:
                best[i + 1][j], move[i + 1][j] = extra, ("extra", i, j, None)
    i, j, path = n, m, []
    while (i, j) != (0, 0):         # each move holds the cell it came from
        path.append(move[i][j])
        i, j = path[-1][1:3]
    path.reverse()
    notes, slots = [], []
    for kind, i, j, fv in path:
        if kind == "take":
            slots.append({"i": i, "slot": ops[j]["label"], "kind": ops[j]["kind"], "fit": fv})
            if fv == 0:
                notes.append(("operand", f"operand {i + 1} ({said[i]}) does not fit "
                                         f"{ops[j]['label']} ({ops[j]['kind_label']})"))
            elif fv == 1:
                p = printed[j] if printed else None
                notes.append(("loose", f"operand {i + 1} ({said[i]}) fits "
                                       f"{ops[j]['label']} ({ops[j]['kind_label']}) only loosely"
                                       + (f"; the form's corpus sample prints {p} there" if p else "")))
        elif kind == "skip" and skip_cost(j):
            fill = printed[j] if printed and printed[j] in _RS_SENTINEL else None
            notes.append(("missing", f"missing {ops[j]['label']} ({ops[j]['kind_label']})"
                                     + (f"; nvdisasm prints {fill} when unused" if fill else "")))
        elif kind == "extra":
            notes.append(("extra", f"operand {i + 1} ({said[i]}) has no slot"))
    res = (best[n][m], notes, slots)
    v.fits[key] = res
    return res


def _rs_quote(s: str) -> str:
    """viewer/atlas.js buildRoute's quoting, so both spell one route alike."""
    return urllib.parse.quote(s, safe="=:+@$!*'()")


def _rs_route(arch: str, op: "str | None", pins=(), ops=(), form: "str | None" = None,
              hyp: bool = False) -> str:
    """The atlas route: #arch:<sm>/<OP>/m:<pins>/o:<kinds>/f:<form>[/hyp:1]."""
    r = "#arch:" + _rs_quote(arch)
    if not op:
        return r
    r += "/" + _rs_quote(op)
    if pins:
        r += "/m:" + ",".join(_rs_quote(p) for p in pins)
    if ops:
        r += "/o:" + ",".join(_rs_quote(o) for o in ops)
    if form:
        r += "/f:" + _rs_quote(form)
    return r + ("/hyp:1" if hyp else "")


def _rs_operands(f: dict, combo_id: "str | None") -> list:
    """The form's operands for a hover card, with this combination's spans."""
    rw = ((f.get("rw_by_combo") or {}).get(combo_id) if combo_id else None) or f.get("rw") or {}
    rops = rw.get("ops") or []
    return [{"slot": o["label"], "kind": o["kind"], "kind_label": o["kind_label"],
             "dir": o["dir"], "cond": o["cond"], "text": o["text"],
             "regs": rops[i] if i < len(rops) else o.get("regs") or []}
            for i, o in enumerate(o for o in f["operands"] if not o["never"])]


def _rs_word(ic) -> "int | None":
    if ic is None or ic == "":
        return None
    if isinstance(ic, int) and not isinstance(ic, bool):
        if 0 <= ic < 1 << 128:
            return ic
        raise ResolveError("bad_ic", "ic must be the row's 128-bit word")
    s = str(ic).strip()
    if not re.fullmatch(r"[0-9a-fA-F]{1,32}", s):
        raise ResolveError("bad_ic", "ic must be 1-32 hex digits (the row's 128-bit word)")
    return int(s, 16)


def _rs_route_word(inp, word: int) -> "tuple[str | None, str | None]":
    """(the form's variant key, None) for the row's word, or (None, why)."""
    try:
        import schema_decode as SD
        vk = SD.find_variant_keys(inp.schema, [word])[0]
    except Exception as e:
        why = f"{type(e).__name__}: {e}".splitlines()[0][:160]
        return None, f"the row's bytes could not be routed here ({why}); form chosen by the text"
    if vk is None:
        return None, "the row's bytes route to no form of this schema; form chosen by the text"
    return vk, None


def _rs_tier(kinds: set, cost: float, combo) -> str:
    if combo is None:
        return "op"
    if not kinds:
        return "exact"
    if kinds == {"reorder"}:
        return "reordered"
    if kinds <= {"reorder", "synonym", "ptx", "respell", "add", "drop-class", "loose"} \
            and cost <= 6:
        return "close"
    return "guess"


def resolve_input(text, context: str = "listing", ic=None) -> "int | None":
    """Validate a resolve request (ResolveError bad_text, bad_context,
    bad_ic); returns the row's word, or None without `ic`."""
    if context not in RESOLVE_CONTEXTS:
        raise ResolveError("bad_context", "context must be listing or inline")
    if not isinstance(text, str) or not text.strip() or "\n" in text or "\r" in text \
            or len(text) > RESOLVE_TEXT_MAX:
        raise ResolveError("bad_text", f"text must be one SASS line of 1-{RESOLVE_TEXT_MAX} characters")
    return _rs_word(ic)


def _rs_reading_notes(lx, read) -> list:
    """`info` notes on how the line was read (guard, binders, scratch, desc, case)."""
    info = []
    guard = lx["guard"]
    if guard and not _RS_GUARD.match(guard):
        info.append({"kind": "guard", "text": (
            f"{guard}: inline SASS binds no predicate with $; use a scratch predicate (VP0)"
            if guard.lstrip("@!").startswith("$") else f"{guard} is not a predicate guard")})
    if read.get("binders"):
        info.append({"kind": "binder", "text": "binders read as registers: "
                     + _rs_names(read["binders"])})
    if read.get("scratch"):
        info.append({"kind": "scratch", "text": "scratch registers read as registers of their "
                     "file: " + _rs_names(read["scratch"])})
    if read.get("desc"):
        info.append({"kind": "desc", "text": "desc[AUTO] read as the descriptor desc[URn]"})
    head = lx["head"]
    if head != head.upper() or read.get("lower"):
        info.append({"kind": "case", "text": "read in upper case (SASS is upper case)"})
    return info


def _rs_not_an_instruction(text, head) -> "str | None":
    """Why the line holds no instruction (a label, nothing, a directive), or None."""
    stripped = re.sub(r"//.*$", "", text).strip()
    if _RS_LABEL.match(stripped):
        return f"{stripped} is a label, not an instruction"
    if not head:
        return "no instruction on this line"
    if head.startswith("."):
        return f"{head} is a directive, not an instruction"
    return None


def _rs_mnemonic_candidates(M, written, ops_ix, arch, where) -> list:
    """[(op, cost, note)]: the written mnemonic and its other-datapath twin when an
    operand bank names it (IMAD UR4, ...), else the near misspellings."""
    cands = []
    first = written[0] if written else ""
    if M in ops_ix:
        cands.append((M, 0.0, None))
        if re.fullmatch(r"UR(\d+|Z)", first) and ("U" + M) in ops_ix:
            cands.append(("U" + M, W_MNEM_EDIT, (
                "mnemonic", f"{first} is a uniform register: read as U{M}, the uniform datapath's {M}")))
        elif re.fullmatch(r"R(\d+|Z)", first) and M.startswith("U") and M[1:] in ops_ix:
            cands.append((M[1:], W_MNEM_EDIT, (
                "mnemonic", f"{first} is a general register: read as {M[1:]}; {M} is its "
                            f"uniform-datapath twin")))
        return cands
    near = sorted((_rs_osa(M, name), -int(o.get("rows") or 0), name)
                  for name, o in ops_ix.items() if abs(len(name) - len(M)) <= 2)
    near = [(d, name) for d, _r, name in near if 0 < d <= 2]
    kept = near[:RESOLVE_FUZZY_CAP]
    # A uniform op written with the U in front (ULDC UR4, ...) is always a candidate as its
    # U-suffixed twin (LDCU): build7's row counts pushed LDCU past RESOLVE_FUZZY_CAP on sm_103a.
    twin = M[1:] + "U"
    if M.startswith("U") and re.fullmatch(r"UR(\d+|Z)", first) and twin in ops_ix \
            and twin not in {name for _d, name in kept}:
        kept.append((_rs_osa(M, twin), twin))
    near = kept
    on = f" (it is on {', '.join(where)})" if where else ""
    for d, name in near:
        cands.append((name, W_MNEM_EDIT * d, (
            "mnemonic", f"{M} is not an {arch} mnemonic{on}; read as {name}")))
    return cands


def _rs_view(doc, views, name):
    """The prepared view of an op's document, kept per SM in `views`."""
    d = doc(name)
    if d is None:
        return None
    v = views.get(name) if views is not None else None
    if v is None or v.d is not d:
        v = _RsDoc(d)
        if views is not None:
            views[name] = v
    elif len(v.fits) > 4096:
        v.fits.clear()
    return v


def _rs_rank_op(v, name, routed, reads, written, shown):
    """(ranked [(cost, combo, fid, notes, slots)], whether the bytes chose the form)
    for one candidate op, given each written modifier's `reads`: every (combination,
    form), best first, only the form the row's bytes route to when they do. With no
    combination the routed form, else the cheapest form, opens bare."""
    only = None
    if routed is not None:
        only = next((f["id"] for f in v.d["forms"] if f["vk"] == routed), None)
    # The surest readings claim their axes first: in F2F.B16.F16 the exact F16 takes
    # its axis before the ambiguous B16 (F16 or BF16) is weighed.
    order_ = sorted(range(len(reads)), key=lambda i: (min(r[1] for r in reads[i]), i))
    ranked = []
    for combo in v.pool:
        if combo.get("twin") and only is None:
            continue
        pairs = [(f, r) for f, r in combo["forms"].items()
                 if f in v.forms and (only is None or f == only)]
        if not pairs:
            continue
        cc, cn = _rs_combo_cost(v, combo, reads, order_)
        for fid, rows in pairs:
            fc, fn, slots = _rs_form_cost(v, fid, written, shown)
            ranked.append((cc + fc - W_ROWS * math.log10(1 + rows), combo, fid, cn + fn, slots))
    ranked.sort(key=lambda x: x[0])
    if only is not None and not ranked:
        # the routed form lists no combination: open it bare
        cost, _notes, slots = _rs_form_cost(v, only, written, shown)
        ranked = [(cost, None, only, [("op-only", f"{routed} lists no combination; opened on "
                                                  "the form the bytes route to")], slots)]
    elif not ranked and v.forms:
        cost, fid = min((_rs_form_cost(v, fid, written, shown)[0]
                         - W_ROWS * math.log10(1 + int(f.get("rows") or 0)), fid)
                        for fid, f in v.forms.items())
        ranked = [(cost, None, fid, [("op-only", f"{name} lists no combination; "
                                                 "opened without picks")],
                   _rs_form_cost(v, fid, written, shown)[2])]
    return ranked, only is not None


def _rs_target(name, combo, fid, slots, v, by_bytes, guard, as_written):
    """(target, canonical spelling) of the winning pick."""
    f = v.forms[fid]
    tslots = [dict(s, text=as_written[s["i"]]) for s in slots]
    opp = [f"{s['slot']}={s['kind']}" for s in slots if s["slot"] in v.multi]
    if combo is not None:
        pins = [f"x{j}={t}" for j, t in enumerate(combo["vals"])]
        hyp = not combo["seen"]
        target = {"op": name, "head": combo["head"], "combo": combo["id"], "seen": combo["seen"],
                  "rows": combo["rows"], "form_rows": int(combo["forms"].get(fid) or 0)}
        canonical = " ".join(x for x in (guard, combo["head"], ", ".join(as_written)) if x)
    else:
        pins, hyp, canonical = [], False, None
        target = {"op": name, "head": name, "combo": None, "seen": False, "rows": 0,
                  "form_rows": 0}
    target.update({"form": f["vk"], "form_id": fid, "opcode_hex": f.get("opcode_hex"),
                   "form_from": "bytes" if by_bytes else "text", "pins": pins, "ops": opp,
                   "hyp": hyp, "slots": tslots,
                   "operands": _rs_operands(f, combo["id"] if combo else None)})
    return target, canonical


def _rs_alternatives(arch, scored, head) -> list:
    """Up to RESOLVE_ALTERNATIVES runner-up combinations with other heads."""
    alts, heads = [], {head}
    for acost, aname, acombo, afid, _n, aslots, av, _b in scored[1:]:
        if acombo is None or acombo["head"] in heads:
            continue
        heads.add(acombo["head"])
        apins = [f"x{j}={t}" for j, t in enumerate(acombo["vals"])]
        aops = [f"{s['slot']}={s['kind']}" for s in aslots if s["slot"] in av.multi]
        alts.append({"op": aname, "head": acombo["head"], "combo": acombo["id"],
                     "form": av.forms[afid]["vk"], "seen": acombo["seen"],
                     "rows": acombo["rows"], "cost": round(acost, 2),
                     "route": _rs_route(arch, aname, apins, aops, av.forms[afid]["vk"],
                                        not acombo["seen"])})
        if len(alts) == RESOLVE_ALTERNATIVES:
            break
    return alts


def resolve(inp, text: str, *, context: str = "listing", ic=None,
            doc=None, index: "dict | None" = None, views: "dict | None" = None) -> dict:
    """One SASS line as written -> `sass-isa/atlas-resolve@1`: the closest
    atlas target, its route, what differs and how sure.

    `context`: "listing" or "inline" (a KernelScope `__sass__` line). `ic`:
    the row's word, whose bytes decide the form. `doc(op)` returns an
    atlas-op@1 document (default: built once per call); `index` is the SM's
    atlas-index@1; `views` lets a caller keep prepared documents per SM. Pure."""
    word = resolve_input(text, context, ic)
    if doc is None:
        doc = functools.cache(functools.partial(isa_atlas_doc.build_op, inp))
    if index is None:
        index = isa_atlas_doc.build_index(inp)
    arch = inp.arch
    lx = _rs_lex(text)
    out = {"format": FORMAT_RESOLVE, "engine": ENGINE_VERSION, "arch": arch,
           "schema_sha256": inp.schema_sha256, "input": text, "context": context,
           "written": {k: lx[k] for k in ("guard", "head", "at", "operands", "span")}}
    read: dict = {}
    written = [_rs_fit_text(o, context, read) for o in lx["operands"]]
    info = _rs_reading_notes(lx, read)

    def nothing(why):
        return {**out, "confidence": "none", "score": 0.0, "target": None,
                "route": _rs_route(arch, None), "canonical": None,
                "differs": [{"kind": "mnemonic", "text": why}], "form_from": None,
                "alternatives": [], "info": info}
    head = lx["head"]
    why = _rs_not_an_instruction(text, head)
    if why:
        return nothing(why)
    M = head.split(".")[0].upper()
    toks = [t for t in head.split(".")[1:] if t]
    ops_ix = {o["mnemonic"]: o for o in index.get("ops") or []}
    known_by = {o["mnemonic"]: {t.upper() for t in o.get("tokens") or []}
                for o in index.get("ops") or []}
    known = set().union(*known_by.values()) if known_by else set()
    where = [a for a in inp.fleet if a != arch
             and M in ((inp.xarch.get(a) or {}).get("by_base") or {})]
    cands = _rs_mnemonic_candidates(M, written, ops_ix, arch, where)
    if not cands:
        return nothing(f"{M} is not an {arch} mnemonic"
                       + (f" (it exists on {', '.join(where)})" if where else
                          " (nor of any other SM the atlas knows)"))
    routed, routed_op = None, None
    if word is not None:
        routed, why = _rs_route_word(inp, word)
        if why:
            info.append({"kind": "bytes", "text": why})
        elif routed is not None:
            rv = inp.schema["variants"][routed]
            routed_op = rv.get("base_name") or routed.split("_", 1)[0]
    scored = []                                  # (cost, op, combo, fid, notes, slots, v, bytes)
    for name, mcost, mnote in cands:
        v = _rs_view(doc, views, name)
        if v is None:
            continue
        reads = [_rs_read_token(v, w, known_by, known, inp.glossary, arch) for w in toks]
        ranked, by_bytes = _rs_rank_op(v, name, routed if routed_op == name else None, reads,
                                       written, lx["operands"])
        for cost, combo, fid, notes, slots in ranked:
            scored.append((cost + mcost, name, combo, fid,
                           ([mnote] if mnote else []) + notes, slots, v, by_bytes))
    if not scored:
        return nothing(f"{M} has no form the atlas can open on {arch}")
    scored.sort(key=lambda x: x[0])
    cost, name, combo, fid, notes, slots, v, by_bytes = scored[0]
    if routed is not None and routed_op != name:
        info.append({"kind": "bytes", "text": f"the row's bytes route to {routed} "
                     f"({routed_op}), not {name}; form chosen by the text"})
    target, canonical = _rs_target(name, combo, fid, slots, v, by_bytes, lx["guard"],
                                   lx["operands"])
    if not written and any(not o["never"] and not o["cond"] for o in v.forms[fid]["operands"]):
        info.append({"kind": "operands", "text": "most common form"})
    route = _rs_route(arch, name, target["pins"], target["ops"], target["form"], target["hyp"])
    return {**out, "confidence": _rs_tier({k for k, _ in notes}, cost, combo),
            "score": round(math.exp(-max(0.0, cost) / 10.0), 3),
            "target": target, "route": route, "canonical": canonical,
            "differs": [{"kind": k, "text": t} for k, t in notes],
            "form_from": target["form_from"],
            "alternatives": _rs_alternatives(arch, scored, target["head"]), "info": info}


FORMAT_LINES = "sass-isa/atlas-lines@1"
RESOLVE_LINES_MAX = 256          # lines one resolve_lines call accepts
_LINES_DIFFERS, _LINES_INFO, _LINES_ALSO = 2, 2, 3
_LINES_DOCS_MAX = 256            # prepared documents kept per arch
_LINES_ARCHES = 1                # arches whose inputs stay loaded (~0.7 GB each)
_LINES_CACHE: "collections.OrderedDict" = collections.OrderedDict()
_LINES_LOCK = threading.Lock()   # guards _LINES_CACHE and the per-arch build locks
_LINES_BUILDING: dict = {}       # (schemas_dir, arch) -> Lock: one inputs build at a time
_LINES_IDLE_S = 600.0            # an entry unused this long is dropped (its ~0.7 GB freed)
_LINES_REAPER: list = []         # the running reaper thread, if any
_RS_HEAD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*\Z")


def compact_verdict(res: dict) -> dict:
    """One `atlas-resolve@1` answer reduced to what KernelScope's inline-SASS
    hover, hint and quick fix show: `verdict`, `head`, `use` (the head to
    write when only the head changes), `differs`, `info`, `also` (other
    heads; not for exact or reordered) and `hyp` when no corpus row prints it."""
    conf = res.get("confidence")
    t = res.get("target") or {}
    out = {"verdict": conf}
    if t.get("head"):
        out["head"] = t["head"]
    written = (res.get("written") or {}).get("head") or ""
    head = t.get("head")
    if conf in ("reordered", "close") and isinstance(head, str) \
            and _RS_HEAD.match(head) and head != written:
        out["use"] = head
    if conf != "exact":
        d = [x["text"] for x in res.get("differs") or [] if x.get("text")]
        if d:
            out["differs"] = d[:_LINES_DIFFERS]
    info = [x["text"] for x in res.get("info") or []
            if x.get("text") and x.get("kind") != "binder"]
    if info:
        out["info"] = info[:_LINES_INFO]
    if conf not in ("exact", "reordered"):
        also = [a["head"] for a in res.get("alternatives") or [] if a.get("head")]
        if also:
            out["also"] = also[:_LINES_ALSO]
    if t and t.get("hyp"):
        out["hyp"] = True
    return out


class _LinesEntry:
    """One arch's inputs, index and prepared documents for resolve_lines, and what building them
    read (`reads`, an rsi_core.identity read set, None once a build could not say or read two
    versions of one file: the entry is then not served again). The loaders note what they run or
    read from disk (tools/stall/sass_rw.py, rw_annotations.json, the timing law's catalogs), so
    the hand key below need not name them."""

    def __init__(self, key, schemas_dir, arch):
        self.key = key
        self.used = time.monotonic()
        with identity.reading() as r:
            self.inp = isa_atlas_doc.inputs_from_dir(schemas_dir, arch)
            self.index = isa_atlas_doc.build_index(self.inp)
        self.reads = r.capture()
        self.docs: "collections.OrderedDict" = collections.OrderedDict()
        self.views: dict = {}
        self.lock = threading.Lock()   # resolve mutates views: one batch at a time; guards reads

    def current(self) -> bool:
        reads = self.reads
        return reads is not None and reads.current()

    def joined(self, reads) -> bool:
        """Join a later build's read set (call under self.lock); False when the entry can no
        longer say what it holds, so what that build made is not kept."""
        self.reads = None if self.reads is None else identity.Reads.merge([self.reads, reads])
        return self.reads is not None

    def doc(self, op):
        d = self.docs.get(op)
        if d is None and op not in self.docs:
            with identity.reading() as r:
                d = isa_atlas_doc.build_op(self.inp, op)
            if self.joined(r.capture()):
                self.docs[op] = d
                while len(self.docs) > _LINES_DOCS_MAX:
                    gone, _ = self.docs.popitem(last=False)
                    self.views.pop(gone, None)
        else:
            self.docs.move_to_end(op)
        return d


def _lines_reap() -> None:
    """Drop the entries idle past _LINES_IDLE_S; the thread ends with the cache."""
    while True:
        time.sleep(min(60.0, _LINES_IDLE_S))
        with _LINES_LOCK:
            now = time.monotonic()
            for ck in [k for k, e in _LINES_CACHE.items()
                       if now - e.used > _LINES_IDLE_S and not e.lock.locked()]:
                del _LINES_CACHE[ck]
            if not _LINES_CACHE:
                _LINES_REAPER.clear()
                return


def _lines_ident(path: str):
    return identity.file_sig(path)      # the full stat: None when there is no file


def _lines_key(schemas_dir: str, arch: str, sp: str) -> tuple:
    """The identity of every file inputs_from_dir reads for `arch`, the
    glossary and the timing law: a changed input rebuilds."""
    d = os.path.join(schemas_dir, arch)
    own = [sp, os.path.join(d, "rw_synth.json.gz")] + [
        os.path.join(d, f"{k}.json") for k in isa_atlas_doc.ASSET_NAMES]
    try:
        sibs = sorted(a for a in os.listdir(schemas_dir) if re.fullmatch(r"sm_\d+[a-z]?", a))
    except OSError:
        sibs = []
    xs = [os.path.join(schemas_dir, a, "corpus_attest.json") for a in sibs]
    own += [p + ".gz" for p in own if not p.endswith(".gz")]
    return (tuple((p, _lines_ident(p)) for p in own + xs + [
                GLOSSARY_PATH, _AT.TIMING_RESOLVE, _AT.TIMING_LAW]),
            _AT.identical_inputs(arch))


def _lines_entry(schemas_dir: str, arch: str, deadline) -> "_LinesEntry | None":
    """The cached entry for (schemas_dir, arch), built when missing or when
    its schema, attestation or glossary changed. None when another caller
    is building it past `deadline`."""
    sp = isa_atlas_doc.schema_file(schemas_dir, arch)
    if sp is None:
        raise ResolveError("unknown_arch", f"no schema for {arch} under {schemas_dir}")
    key = _lines_key(schemas_dir, arch, sp)
    ck = (schemas_dir, arch)
    with _LINES_LOCK:
        hit = _LINES_CACHE.get(ck)
        if hit is not None and hit.key == key and hit.current():
            _LINES_CACHE.move_to_end(ck)
            return hit
        building = _LINES_BUILDING.setdefault(ck, threading.Lock())
    wait = -1 if deadline is None else max(0.0, deadline - time.monotonic())
    if not building.acquire(timeout=wait):
        return None
    try:
        with _LINES_LOCK:
            hit = _LINES_CACHE.get(ck)
            if hit is not None and hit.key == key and hit.current():
                return hit
            _LINES_CACHE.pop(ck, None)
        ent = _LinesEntry(key, schemas_dir, arch)
        if ent.reads is None:           # a build that cannot say what it read serves this call only
            return ent
        with _LINES_LOCK:
            _LINES_CACHE[ck] = ent
            while len(_LINES_CACHE) > _LINES_ARCHES:
                _LINES_CACHE.popitem(last=False)
            if not _LINES_REAPER:
                t = threading.Thread(target=_lines_reap, daemon=True,
                                     name="isa-atlas-lines-reaper")
                _LINES_REAPER.append(t)
                t.start()
        return ent
    finally:
        building.release()


def resolve_lines(arch: str, lines, *, context: str = "inline",
                  schemas_dir: "str | None" = None, deadline: "float | None" = None) -> dict:
    """Many SASS lines as written -> `sass-isa/atlas-lines@1`: one
    `compact_verdict` per line in order, `{i, verdict, ...}` or, for a line
    `resolve_input` refuses, `{i, code, error}`; plus `unjudged: {count, why}`.

    Keeps one arch's inputs (~0.7 GB, a few seconds cold) loaded between calls
    until idle for _LINES_IDLE_S. Lines not reached by `deadline` (a
    `time.monotonic()` instant) are counted in `unjudged`, never guessed; a
    started cold load still finishes. Raises ResolveError: `unknown_arch`,
    `bad_lines` (not a list of at most RESOLVE_LINES_MAX strings),
    `bad_context`, `busy`. Pure."""
    if not isinstance(arch, str) or not re.fullmatch(r"sm_\d+[a-z]?", arch):
        raise ResolveError("unknown_arch", f"{arch!r} is not an SM name (sm_120a)")
    if context not in RESOLVE_CONTEXTS:
        raise ResolveError("bad_context", "context must be listing or inline")
    if not isinstance(lines, (list, tuple)) or len(lines) > RESOLVE_LINES_MAX \
            or not all(isinstance(x, str) for x in lines):
        raise ResolveError("bad_lines", f"lines must be a list of at most {RESOLVE_LINES_MAX} strings")
    ent = _lines_entry(schemas_dir or isa_atlas_doc.default_schemas_dir(), arch, deadline)
    if ent is None:
        raise ResolveError("busy", f"the atlas inputs for {arch} are being built by another call")
    out = {"format": FORMAT_LINES, "engine": ENGINE_VERSION, "arch": arch,
           "schema_sha256": ent.inp.schema_sha256, "context": context, "lines": []}
    wait = -1 if deadline is None else max(0.0, deadline - time.monotonic())
    if not ent.lock.acquire(timeout=wait):
        out["unjudged"] = {"count": len(lines), "why": "another call held the atlas past the deadline"}
        return out
    ent.used = time.monotonic()
    try:
        with identity.reading() as r:   # a resolve reads the timing law's catalogs lazily
            for i, text in enumerate(lines):
                if deadline is not None and time.monotonic() > deadline:
                    out["unjudged"] = {"count": len(lines) - i,
                                       "why": "the deadline passed before these lines"}
                    break
                try:
                    res = resolve(ent.inp, text, context=context, doc=ent.doc,
                                  index=ent.index, views=ent.views)
                except ResolveError as e:
                    out["lines"].append({"i": i, "code": e.code, "error": str(e)})
                    continue
                out["lines"].append({"i": i, **compact_verdict(res)})
        ent.joined(r.capture())
    finally:
        ent.used = time.monotonic()
        ent.lock.release()
    return out
