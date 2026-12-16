"""The modifier axes of one mnemonic for the ISA atlas: the heads nvdisasm printed
(seen) and the picks the schema declares, laid out on aligned columns.

`build_axes` runs the phases in order: collect each form's carriers and seen heads,
gather order evidence (co-occurrence and print precedence), class the tokens, order
each form's carriers, align the columns, then list the seen combinations, the axes
and the declared picks placed on those axes. Columns are presentation only: a
declared pick is a schema hypothesis, labelled as such (see isa_atlas.py).
"""
from __future__ import annotations

import collections
import functools
import itertools
import math
import operator
from dataclasses import dataclass, field

import modcombo as MC
import schema_decode as SD
from isa_atlas_align import (_carrier_precedence, _closed, _label_axes, _loose_pairs,
                             _print_order, _settle, _Union, _weak_order, align_into,
                             merge_columns)
from isa_atlas_forms import _carrier_options, is_reserved, token_class

# Per-variant cap on the declared product; over it the count stays exact but the
# combinations are not listed (`declared.complete: false`).
DECLARED_CAP = 4096
DECLARED_DOC_CAP = 3000
ALIGN_CHOICES_PER_CARRIER = 512


@dataclass(slots=True)
class Form:
    """One variant of the mnemonic and what the axis phases learn about it."""
    fid: str
    vk: str
    v: dict
    carriers: list
    inst: list                     # the instruction-level carriers
    opts: list                     # per carrier: [(tokens, reserved, writes)]
    toks: list                     # per carrier: its unreserved tokens
    reserved: int                  # instruction-carrier choices with a reserved name
    overlap: bool                  # two instruction carriers share a bit
    bits: list = field(default_factory=list)       # per carrier: its bit windows
    before: set = field(default_factory=set)       # (i, j): carrier i prints before j
    free: set = field(default_factory=set)         # carrier pairs nothing orders
    key: list = field(default_factory=list)        # per carrier: (lowest bit, index)
    declared_n: int = 0
    declared_listed: bool = True
    declared_unplaced: int = 0
    unplaced_toks: set = field(default_factory=set)
    declared_loose: list = field(default_factory=list)


@dataclass(slots=True)
class Axes:
    forms: list                    # [Form]
    combos: list                   # the seen combinations, commonest first
    axes: list                     # the columns as documents
    declared: dict                 # the `declared` document
    per_form: collections.Counter  # fid -> distinct declared combinations
    tok_axes: dict                 # token -> {column}


def _mods_tokens(mods: str) -> tuple:
    return tuple(t for t in mods.split(".") if t and not is_reserved(t))


def _collect_forms(items, head_combos):
    """(forms, seen heads {mods: {"rows", "forms"}})."""
    forms = []
    seen = collections.OrderedDict()
    for fi, (vk, v) in enumerate(items):
        cs = MC.carriers(v)
        inst = [c for c in cs if c.where == "instruction"]
        opts = [_carrier_options(c) for c in inst]
        unreserved = [{t for ts, res, _ in o if not res for t in ts} for o in opts]
        reserved = sum(any(is_reserved(t) for t in (ch.name or "").split(".") if t)
                       for c in inst for ch in c.choices)
        masks = [_bits_mask(c.bits) for c in inst]
        overlap = any(a & b for a, b in itertools.combinations(masks, 2))
        fid = f"f{fi}"
        forms.append(Form(fid, vk, v, cs, inst, opts, unreserved, reserved, overlap))
        for mods, n in (head_combos.get(vk) or {}).items():
            rec = seen.setdefault(mods, {"rows": 0, "forms": {}})
            rec["rows"] += int(n)
            rec["forms"][fid] = rec["forms"].get(fid, 0) + int(n)
    return forms, seen


class _Evidence:
    """Which tokens print together (`cooc`) and in which order (`before`), from the
    seen heads, the schema's modifier orders and the declared carrier options."""

    def __init__(self):
        self.cooc: set = set()
        self.before: collections.Counter = collections.Counter()
        self.seqs: list = []                # seen [(tokens, rows, "seen")], commonest first
        self.decl_seqs: list = []           # declared [(tokens, 0.0, "declared")]
        self.seen_before = collections.Counter()
        self.seen_after = collections.defaultdict(set)

    def note_seq(self, toks, w):
        for a, b in itertools.combinations(toks, 2):
            if a != b:
                self.cooc.add(frozenset((a, b)))
                self.before[(a, b)] += w

    def note_modifier_orders(self, orders):
        """The decoder's print order places tokens the corpus never printed."""
        for mo in orders:
            if isinstance(mo, list) and len(mo) > 1:
                ranked = [p for t in mo if isinstance(t, str)
                          for p in t.split(".") if p and not is_reserved(p)]
                for a, b in itertools.combinations(ranked, 2):
                    if a != b:
                        self.before[(a, b)] += 0.25

    def note_seen(self, seen):
        for mods, rec in sorted(seen.items(), key=lambda kv: -kv[1]["rows"]):
            toks = _mods_tokens(mods)
            self.note_seq(toks, rec["rows"])
            self.seqs.append((toks, rec["rows"], "seen"))
            for a, b in itertools.combinations(toks, 2):
                self.seen_before[(a, b)] += rec["rows"]
                self.seen_after[a].add(b)

    def corpus_order(self, toks):
        """Lay a declared compound value out in the order the corpus prints it
        (sm_103a's older tree declares IMAD `X.WIDE`, nvdisasm prints WIDE.U32.X):
        move a token ahead only of tokens the corpus prints after it and never
        before it; a pair printed both ways keeps its spelling."""
        sb = self.seen_before
        out = []
        for t in toks:
            i = len(out)
            while i > 0 and sb[(t, out[i - 1])] and not sb[(out[i - 1], t)]:
                i -= 1
            out.insert(i, t)
        return tuple(out)

    def note_declared(self, forms):
        """Each form's carrier options. Joint tables can declare hundreds of thousands
        of compound values (sm_103a F2I_1D05: 196,096), so alignment sees every single
        token plus at most ALIGN_CHOICES_PER_CARRIER compounds, those closest to what
        the corpus printed (a seen head holds all its tokens) first; counts always use
        the full declaration."""
        seen_sets = [frozenset(s) for s, _, _ in self.seqs]
        for f in forms:
            for a, b in itertools.combinations(range(len(f.opts)), 2):
                if f.inst[a].kind != "conditional" or f.inst[b].kind != "conditional":
                    self.cooc.update(frozenset((x, y)) for x in f.toks[a] for y in f.toks[b] if x != y)
            for o in f.opts:
                multi = {toks for toks, res, _ in o if not res and len(toks) > 1}
                singles = {toks for toks, res, _ in o if not res and len(toks) == 1}
                if len(multi) > ALIGN_CHOICES_PER_CARRIER:
                    multi = sorted(multi, key=lambda m: (not any(frozenset(m) <= s for s in seen_sets),
                                                         -len(m), m))[:ALIGN_CHOICES_PER_CARRIER]
                for toks in sorted(multi):
                    self.note_seq(self.corpus_order(toks), 0.5)
                    self.decl_seqs.append((toks, 0.0, "declared"))
                self.decl_seqs += [(toks, 0.0, "declared") for toks in sorted(singles)]


def _order_separated(ev: _Evidence, f: Form, c, a, b) -> bool:
    """Whether another carrier's token prints between a and b, by the seen heads or
    the form's modifier_order."""
    others = set().union(*(ts for c2, ts in zip(f.inst, f.toks) if c2 is not c))
    for x, y in ((a, b), (b, a)):
        if any(u in ev.seen_after[x] and y in ev.seen_after[u] for u in others):
            return True
    mo = [p for t in (f.v.get("modifier_order") or []) if isinstance(t, str)
          for p in t.split(".") if p]
    if a in mo and b in mo:
        i, j = sorted((mo.index(a), mo.index(b)))
        return any(u in others for u in mo[i + 1:j])
    return False


def _token_classes(g, mnemonic, forms, ev: _Evidence):
    """cls_of(token) -> a class root or None: the glossary class unioned with the
    token's single-token carrier mates. A carrier whose tokens span two glossary
    classes unions nothing when they print together or at different positions
    (IMAD's X and XOR share bits, U32 prints between them), which would chain
    unrelated classes."""
    uf = _Union()
    for f in forms:
        for c, o in zip(f.inst, f.opts):
            singles = sorted({t[0] for t, res, _ in o if len(t) == 1 and not res})
            if c.kind != "group" or len(singles) < 2:
                continue
            known = {token_class(g, mnemonic, t) for t in singles} - {None}
            if len(known) > 1 and any(
                    frozenset((a, b)) in ev.cooc or (
                        token_class(g, mnemonic, a) != token_class(g, mnemonic, b)
                        and _order_separated(ev, f, c, a, b))
                    for a, b in itertools.combinations(singles, 2)):
                continue
            for t in singles[1:]:
                uf.union(("tok", singles[0]), ("tok", t))
    all_toks = {t for s, _, _ in ev.seqs + ev.decl_seqs for t in s}
    for t in all_toks:
        c = token_class(g, mnemonic, t)
        if c:
            uf.union(("tok", t), ("cls", c))
    @functools.cache
    def cls_of(t):
        root = uf.find(("tok", t))
        return None if root == ("tok", t) and not any(
            uf.find(("tok", u)) == root for u in all_toks if u != t) else root
    return cls_of


def _order_carriers(forms, head_combos, before) -> None:
    """Each form's carrier print order. The text does not say which carrier printed
    which token (F2FP's To and From share one vocabulary): take it from the form's
    seen heads, its modifier_order, the same fields in other forms, then `before`
    on the tokens only one carrier holds; carriers printed on both sides of each
    other stay unordered (`free`)."""
    votes = collections.Counter()
    unknown = collections.defaultdict(list)
    for f in forms:
        seen_e, mo_e = _carrier_precedence(f.opts, head_combos.get(f.vk),
                                           f.v.get("modifier_order"))
        f.bits = [tuple(tuple(b) for b in (c.bits or ())) for c in f.inst]
        for a, b in itertools.combinations(range(len(f.inst)), 2):
            d = _print_order(seen_e, mo_e, a, b)
            if d is None:
                unknown[f.fid].append((a, b))
                continue
            if d:
                f.before.add((a, b) if d > 0 else (b, a))
            ba, bb = f.bits[a], f.bits[b]
            if ba and bb and ba != bb:
                if d >= 0:
                    votes[(ba, bb)] += 1
                if d <= 0:
                    votes[(bb, ba)] += 1
    for f in forms:
        for a, b in unknown[f.fid]:
            # votes only ever name two different, non-empty windows
            x, y = votes[(f.bits[a], f.bits[b])], votes[(f.bits[b], f.bits[a])]
            if bool(x) == bool(y):
                ta, tb = f.toks[a] - f.toks[b], f.toks[b] - f.toks[a]
                x = sum(before[(p, q)] for p in ta for q in tb)
                y = sum(before[(q, p)] for p in ta for q in tb)
            if x and not y:
                f.before.add((a, b))
            elif y and not x:
                f.before.add((b, a))
            elif not x and not y:
                f.free.add(frozenset((a, b)))
        f.before = _closed(f.before, len(f.inst))
        f.free = {p for p in f.free
                  if not any(q in f.before for q in itertools.permutations(p))}
        f.key = [(min(b[0] for b in bits) if bits else 1 << 30, i)
                 for i, bits in enumerate(f.bits)]


def _lay_out_columns(ev: _Evidence, cls_of) -> tuple:
    """(the aligned columns left to right, {a seen head's tokens: [column index per
    token]}, {token: {column index}}). Align the seen heads, then the multi-token
    declared choices (they carry order); a single declared token joins a column
    holding it, else its class mates' column, else gets its own."""
    decl_multi = sorted({s for s, _, _ in ev.decl_seqs if len(s) > 1},
                        key=lambda s: (-len(s), s))
    decl_single = sorted({s for s, _, _ in ev.decl_seqs if len(s) == 1})
    cols: list = []
    order = ev.seqs + [(ev.corpus_order(s), 0.0, "declared") for s in decl_multi]
    places = align_into(cols, order, cls_of, ev.before)
    placed = collections.defaultdict(collections.Counter)   # tok -> id(col) -> n
    colobj = {}
    for (toks, _, _), place in zip(order, places):
        for t, c in zip(toks, place):
            placed[t][id(c)] += 1
            colobj[id(c)] = c
    extra = []
    for s in decl_single:
        t = s[0]
        if t in placed:
            extra.append((s, [colobj[placed[t].most_common(1)[0][0]]]))
            continue
        root = cls_of(t)
        votes = collections.Counter()
        for u, cnt in placed.items():
            if root is not None and cls_of(u) == root:
                votes.update(cnt)
        target = next((colobj[cid] for cid, _ in votes.most_common()
                       if not any(frozenset((t, u)) in ev.cooc for u in colobj[cid].toks)), None)
        if target is not None:
            target.add(t, 0.0, root)
            place = [target]
        else:
            place = align_into(cols, [(s, 0.0, "declared")], cls_of, ev.before)[0]
        for c in place:
            colobj[id(c)] = c
        placed[t][id(place[0])] += 1
        extra.append((s, place))
    all_seqs = order + [(s, 0.0, "declared") for s, _ in extra]
    all_places = places + [p for _, p in extra]
    merge_columns(cols, all_places, ev.cooc)
    cols = [c for c in cols if c.toks]
    index = {id(c): j for j, c in enumerate(cols)}
    seen_place = {}
    tok_axes = collections.defaultdict(set)
    for (toks, _, prov), place in zip(all_seqs, all_places):
        pl = [index[id(c)] for c in place]
        if prov == "seen":
            seen_place.setdefault(toks, pl)
        for t, j in zip(toks, pl):
            tok_axes[t].add(j)
    return cols, seen_place, tok_axes


def _seen_combos(mnemonic, seen, ncols: int, seen_place: dict) -> list:
    combos = []
    for mods, rec in sorted(seen.items(), key=lambda kv: -kv[1]["rows"]):
        toks = _mods_tokens(mods)
        vals = [""] * ncols
        for t, j in zip(toks, seen_place.get(toks) or []):
            vals[j] = t
        combos.append({"id": f"c{len(combos)}", "mods": mods,
                       "head": mnemonic + ("." + mods if mods else ""),
                       "vals": vals, "rows": rec["rows"], "forms": rec["forms"],
                       "reserved": any(is_reserved(t) for t in mods.split(".") if t)})
    return combos


def _axes_of(g, mnemonic, cols, combos) -> list:
    """One document per column: its values (seen with rows, or declared) and classes."""
    axes = []
    for j, c in enumerate(cols):
        vals = collections.OrderedDict()
        for cb in combos:
            t = cb["vals"][j]
            e = vals.setdefault(t, {"tok": t, "rows": 0, "seen": True, "declared": False})
            e["rows"] += cb["rows"]
        for t in c.toks:
            vals.setdefault(t, {"tok": t, "rows": 0, "seen": False, "declared": True})
        classes = collections.Counter(token_class(g, mnemonic, t) for t in vals if t)
        axes.append({"id": f"x{j}", "classes": [k for k, _ in classes.most_common() if k],
                     "values": list(vals.values())})
    _label_axes(g, mnemonic, axes)
    return axes


class _DeclaredPlacer:
    """Places each declared pick (one value per carrier) whole, so its columns read
    in print order. By the first of: (1) order known and it spells a seen head: that
    head's layout; (2) order known: the best increasing run of columns (`_run`);
    (3) order unknown, one seen head allows it: that head's layout; (4) `_settle`.
    A pick that fits nowhere is counted (declared_unplaced), not listed."""

    def __init__(self, cols, combos, cls_of, corpus_order):
        self.ncols = len(cols)
        self.cls_of = cls_of
        self.printed = functools.cache(corpus_order)  # a carrier value in print order
        self.col_rows = [collections.Counter() for _ in cols]
        self.col_toks = [set(c.toks) for c in cols]
        self.col_cls = [{cls_of(t) for t in c.toks} - {None} for c in cols]
        self.seen_at: dict = {}                       # printed tokens -> [(token, column)]
        self.seen_multi = collections.defaultdict(list)
        for cb in combos:
            for j, t in enumerate(cb["vals"]):
                if t:
                    self.col_rows[j][t] += cb["rows"]
            if cb["reserved"]:
                continue
            seq = tuple(t for t in cb["mods"].split(".") if t)
            at = [(t, j) for j, t in enumerate(cb["vals"]) if t]
            self.seen_at.setdefault(seq, at)
            self.seen_multi[tuple(sorted(seq))].append((seq, at))
        # a dict, not functools.cache(self.fit): a cached bound method is a cycle that
        # keeps the placer and its evidence alive past build_axes
        self.fit_cache: dict = {}                     # per pick shape, for this mnemonic

    def col_toks_of(self, t):
        return {j for j in range(self.ncols) if t in self.col_toks[j]}

    def cands_of(self, t):
        """The columns that hold t or its class (a set: `_settle` reads no order)."""
        root = self.cls_of(t)
        return {j for j in range(self.ncols)
                if t in self.col_toks[j] or (root is not None and root in self.col_cls[j])}

    def _run(self, seq):
        """The best strictly increasing run of columns for a printed sequence."""
        n, m = len(seq), self.ncols
        if n == 0:
            return []
        NEG = float("-inf")
        score = []
        for t in seq:
            top = max((self.col_rows[j][t] for j in range(m)), default=0) or 1
            root = self.cls_of(t)
            score.append([10 + self.col_rows[j][t] / top if t in self.col_toks[j]
                          else 5 if root is not None and root in self.col_cls[j] else NEG
                          for j in range(m)])
        best = [row[:] for row in score]
        back = [[-1] * m for _ in range(n)]
        for i in range(1, n):
            lead, arg = NEG, -1
            for j in range(m):
                if best[i][j] > NEG:
                    best[i][j] = score[i][j] + lead if lead > NEG else NEG
                    back[i][j] = arg
                if best[i - 1][j] > lead:
                    lead, arg = best[i - 1][j], j
        j = max(range(m), key=lambda k: (best[n - 1][k], -k)) if m else -1
        if j < 0 or best[n - 1][j] == NEG:
            return None
        out = [0] * n
        for i in range(n - 1, -1, -1):
            out[i] = j
            j = back[i][j]
        return out

    @staticmethod
    def _allows(seq, groups, prec):
        """Whether a printed sequence keeps each group's and every known carrier
        order (a token printed twice: no)."""
        pos = {t: i for i, t in enumerate(seq)}
        if len(pos) != len(seq):
            return False
        if any(pos[a] >= pos[b] for grp in groups for a, b in zip(grp, grp[1:])):
            return False
        return all(max(pos[t] for t in groups[i]) < min(pos[t] for t in groups[j])
                   for i, j in prec)

    def fit(self, groups, prec, weak):
        """[(token, column)] for a pick, or None. `groups`: its carrier values in
        carrier order, each in printed order; `prec`/`weak` as `_settle`."""
        key = (groups, prec, weak)
        if key in self.fit_cache:
            return self.fit_cache[key]
        k = len(groups)
        both = prec | weak
        res = None
        if all((i, j) in both or (j, i) in both for i in range(k) for j in range(i + 1, k)):
            rank = sorted(range(k), key=lambda i: sum((j, i) in both for j in range(k)))
            seq = tuple(t for gi in rank for t in groups[gi])
            res = self.seen_at.get(seq)
            if res is None:
                place = self._run(seq)
                # a canonical order never pushes a token out of its columns
                if place is not None and (not weak or all(
                        j in self.col_toks_of(t) or not self.col_toks_of(t)
                        for t, j in zip(seq, place))):
                    res = list(zip(seq, place))
        else:
            fits = [at for seq, at in
                    self.seen_multi.get(tuple(sorted(t for grp in groups for t in grp)), ())
                    if self._allows(seq, groups, both)]
            if len(fits) == 1:
                res = fits[0]
        if res is None:
            res = _settle(groups, prec, self.cands_of, self.col_toks_of,
                          lambda t, j: self.col_rows[j][t], self.ncols, weak)
        self.fit_cache[key] = res
        return res

    def place_form(self, f: Form, declared: dict) -> None:
        """Place every pick of one form's declared product into `declared`
        ({column values: {"vals", "forms"}}). A carrier with only reserved choices
        zeroes the product; one with no choices prints nothing (a factor of one).
        When carriers share bits, only the picks one word can encode are declared,
        and a token two of them print shows once, as the decoder collapses a repeat
        (decoder.rs, the multi-emit dedup)."""
        opts = [[o for o in opt if not o[1]] if opt else [((), False, ((),))] for opt in f.opts]
        f.declared_n, picks = _encodable_picks(f.inst, opts)
        f.declared_listed = f.declared_n <= DECLARED_CAP
        if not f.declared_listed:
            return
        for pick in picks:
            own, printed = [], set()             # with shared bits, a token an earlier carrier printed
            for toks, _, _ in pick:
                own.append(tuple(t for t in toks if t not in printed))
                if f.overlap:
                    printed.update(toks)
            present = [ci for ci, toks in enumerate(own) if toks]
            groups = tuple(self.printed(own[ci]) for ci in present)
            prec = frozenset((x, y) for x, cx in enumerate(present)
                             for y, cy in enumerate(present) if (cx, cy) in f.before)
            placed = self.fit(groups, prec, _weak_order(present, prec, f.free, f.key))
            if placed is None:
                f.declared_unplaced += 1
                f.unplaced_toks.add(frozenset(t for grp in groups for t in grp))
                continue
            vals = [""] * self.ncols
            for t, j in placed:
                vals[j] = t
            rec = declared.setdefault(tuple(vals), {"vals": list(vals), "forms": []})
            if f.fid not in rec["forms"]:
                rec["forms"].append(f.fid)


@functools.cache
def _bits_mask(wins) -> int:
    """The instruction bits a window list covers, as a mask."""
    return SD.write_windows(0, wins, (1 << sum(n for _, n in wins)) - 1)


def _written(writes) -> tuple:
    """(mask, word): the instruction bits one choice's raw writes set, and their values."""
    mask = word = 0
    for wins, val in writes:
        mask |= _bits_mask(wins)
        word = SD.write_windows(word, wins, val)
    return mask, word


def _encodable_picks(inst, opts) -> tuple:
    """(count, picks) of a form's declared product (one option per carrier). Carriers
    that share no bit multiply; each set of carriers linked by shared bits keeps only
    the picks one word can encode (`_agreeing_picks`), and is counted on its own."""
    linked = []                                  # [(carrier indices, the bits they cover)]
    for i, c in enumerate(inst):
        m = _bits_mask(c.bits)
        touching = [g for g in linked if g[1] & m]
        linked = [g for g in linked if not g[1] & m]
        linked.append((sorted([i, *(j for g in touching for j in g[0])]),
                       functools.reduce(operator.or_, (g[1] for g in touching), m)))
    linked.sort()
    parts = [[(o,) for o in opts[ix[0]]] if len(ix) == 1 else
             _agreeing_picks([inst[i] for i in ix], [opts[i] for i in ix]) for ix, _ in linked]

    def picks():
        for combo in itertools.product(*parts):
            pick = [None] * len(inst)
            for (ix, _), part in zip(linked, combo):
                for i, o in zip(ix, part):
                    pick[i] = o
            yield tuple(pick)
    return math.prod(len(p) for p in parts), picks()


def _agreeing_picks(inst, opts) -> list:
    """The picks (one option per carrier) that one word can encode: some encoding of
    each option agrees with the others' on every bit two carriers share, as
    modcombo.solve_variant refuses an unencodable pair (`_readback_ok`). An option
    of the values a wide window does not name must still leave one such value
    under the bits the others set."""
    masks = [_bits_mask(c.bits) for c in inst]

    @functools.cache
    def named(i):                                # the raw values carrier i names
        return tuple(sorted({ch.value for ch in inst[i].choices}))

    def ways(i, writes):
        """The distinct (mask, word, unnamed)s an option can set on the bits carrier i
        shares; for a wide window's unnamed values, `unnamed` is (its windows, the raw
        values it names), checked at the end."""
        c, shared = inst[i], masks[i] & functools.reduce(operator.or_, masks[:i] + masks[i + 1:], 0)
        width = sum(n for _, n in c.bits)
        out = set()
        for w in writes:
            if w is not None:
                m, word = _written(w)
                out.add((m & shared, word & shared, None))
            elif width <= 12:                    # a small window lists its unnamed values
                out |= {(masks[i] & shared, SD.write_windows(0, c.bits, r) & shared, None)
                        for r in sorted(set(range(1 << width)) - set(named(i)))}
            else:
                out.add((0, 0, (c.bits, named(i))))
        return out

    choices = [[ways(i, o[2]) for o in opt] for i, opt in enumerate(opts)]

    @functools.cache
    def named_under(named, pinned):              # how many named values show each pinned value
        return collections.Counter(r & pinned for r in named)

    def unnamed_left(wins, named, mask, word):
        pinned = SD.read_windows(mask, wins)     # in the window's own raw bits
        free = sum(n for _, n in wins) - bin(pinned).count("1")
        return named_under(named, pinned)[SD.read_windows(word, wins) & pinned] < 1 << free

    def walk(i, mask, word, pick, unnamed):
        if i == len(choices):
            if all(unnamed_left(wins, values, mask, word) for wins, values in unnamed):
                yield pick
            return
        for k, encodings in enumerate(choices[i]):
            for m, w, u in encodings:
                if (w ^ word) & m & mask == 0:
                    yield from walk(i + 1, mask | m, word | w, pick + (k,), unnamed + ((u,) if u else ()))
    # one entry per pick, however many encodings reach it
    return [tuple(opt[k] for opt, k in zip(opts, ks)) for ks in dict.fromkeys(walk(0, 0, 0, (), ()))]


def _declare(forms, combos, axes, placer: _DeclaredPlacer):
    """Place every form's declared picks; mark the axes and seen combinations they
    declare. Returns (the `declared` document, distinct declared combinations per form)."""
    declared = {}
    for f in forms:
        placer.place_form(f, declared)
    for key in declared:
        for j, t in enumerate(key):
            for e in axes[j]["values"]:
                if e["tok"] == t:
                    e["declared"] = True
                    break
            else:
                axes[j]["values"].append({"tok": t, "rows": 0, "seen": False, "declared": True})
    per_form = collections.Counter(fid for rec in declared.values() for fid in rec["forms"])
    seen_keys = {tuple(cb["vals"]) for cb in combos}
    # A seen head is listed once, as seen; `decl_forms` names the forms whose
    # product also declares it, so any group of forms reads back whole.
    for cb in combos:
        rec = declared.get(tuple(cb["vals"]))
        cb["declared"] = rec is not None
        cb["decl_forms"] = list(rec["forms"]) if rec is not None else []
    # A pick no columns can hold (two values of one axis: HMNMX2's .NAN and
    # .XORSIGN) is never drawn, so each form lists those pairs instead.
    for f in forms:
        f.declared_loose = _loose_pairs(
            f.unplaced_toks or (), placer.col_toks,
            [rec["vals"] for rec in declared.values() if f.fid in rec["forms"]]
            + [cb["vals"] for cb in combos if f.fid in cb["forms"]])
    # `listed`: the combinations are in the document; `complete`: no form's
    # product went over DECLARED_CAP.
    doc = {"count": sum(f.declared_n for f in forms), "distinct": len(declared),
           "listed": len(declared) <= DECLARED_DOC_CAP,
           "complete": all(f.declared_listed for f in forms),
           "cap_per_form": DECLARED_CAP}
    if doc["listed"]:
        doc["combos"] = [{"vals": rec["vals"], "forms": rec["forms"]}
                         for k, rec in declared.items() if k not in seen_keys]
    return doc, per_form


def build_axes(inp, mnemonic: str, items) -> Axes:
    """The axes of `mnemonic` (its schema variants `items`) over `inp`'s evidence."""
    g = inp.glossary
    head_combos = inp.attest.get("head_combos") or {}
    forms, seen = _collect_forms(items, head_combos)
    ev = _Evidence()
    ev.note_modifier_orders([v.get("modifier_order") for _, v in items]
                            + [(inp.schema.get("_modifier_order") or {}).get(mnemonic)])
    ev.note_seen(seen)
    ev.note_declared(forms)
    cls_of = _token_classes(g, mnemonic, forms, ev)
    _order_carriers(forms, head_combos, ev.before)
    cols, seen_place, tok_axes = _lay_out_columns(ev, cls_of)
    combos = _seen_combos(mnemonic, seen, len(cols), seen_place)
    axes = _axes_of(g, mnemonic, cols, combos)
    placer = _DeclaredPlacer(cols, combos, cls_of, ev.corpus_order)
    declared, per_form = _declare(forms, combos, axes, placer)
    return Axes(forms, combos, axes, declared, per_form, tok_axes)
