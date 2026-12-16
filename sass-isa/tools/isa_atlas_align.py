"""Column alignment for the ISA atlas: printed modifier chains laid out as
ordered columns of mutually exclusive alternatives, and declared picks placed
on them."""
import collections
import itertools
import operator


class _Col:
    __slots__ = ("toks", "cls")

    def __init__(self):
        self.toks: collections.Counter = collections.Counter()
        self.cls: collections.Counter = collections.Counter()

    def main_cls(self):
        return self.cls.most_common(1)[0][0] if self.cls else None

    def add(self, tok, weight, cls):
        self.toks[tok] += weight
        if cls is not None:
            self.cls[cls] += max(weight, 1e-6)


class _Union:
    def __init__(self):
        self.p: dict = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if repr(ra) < repr(rb):
                self.p[rb] = ra
            else:
                self.p[ra] = rb


def align_into(cols: list, seqs, cls_of, before) -> list:
    """Lay token sequences out on the ordered column list `cols` (mutated).

    seqs: [(tokens, weight, prov)], heaviest first. cls_of(tok) -> class or
    None. before[(a, b)]: evidence weight that a prints before b. One sequence
    puts at most one token in a column, so tokens it prints together never share one.

    A token matches a column holding it (10), else a same-class column (5),
    else opens a new column (-3); insert ties go to the gap breaking the least
    precedence evidence. Returns, per sequence, the column objects its tokens
    landed in, which later inserts never invalidate.
    """
    out = []
    for toks, weight, _ in seqs:
        n, m = len(toks), len(cols)
        if n == 0:
            out.append([])
            continue
        classes = [cls_of(tok) for tok in toks]
        pen = []
        for tok in toks:
            # cost(g) = sum_{j<g} before[tok,u] + sum_{j>=g} before[u,tok], as running sums
            after_cost = [sum(before.get((u, tok), 0.0) for u in col.toks) for col in cols]
            before_cost = [sum(before.get((tok, u), 0.0) for u in col.toks) for col in cols]
            acc_b = itertools.accumulate(before_cost, initial=0.0)
            acc_a = itertools.accumulate(after_cost, operator.sub, initial=sum(after_cost))
            pen.append([b + a for b, a in zip(acc_b, acc_a)])
        NEG = (-1e18, 0.0)
        dp = [[NEG] * (m + 1) for _ in range(n + 1)]
        bt = [[None] * (m + 1) for _ in range(n + 1)]
        dp[0][0] = (0.0, 0.0)
        for i in range(n + 1):
            for j in range(m + 1):
                if i == 0 and j == 0:
                    continue
                best, how = NEG, None
                if j > 0 and dp[i][j - 1] > best:                  # skip col j-1
                    best, how = dp[i][j - 1], "skip"
                if i > 0 and j > 0:
                    tok, cls, col = toks[i - 1], classes[i - 1], cols[j - 1]
                    # Same class is enough: one sequence puts at most one token per column,
                    # and formats that print together elsewhere (F2FP's F16.E4M3) are still
                    # alternatives at each position.
                    same_cls = cls is not None and cls == col.main_cls()
                    s = 10.0 if tok in col.toks else (5.0 if same_cls else None)
                    if s is not None:
                        prev = dp[i - 1][j - 1]
                        cand = (prev[0] + s, prev[1])
                        if cand > best:
                            best, how = cand, "match"
                if i > 0:                                           # new col at gap j
                    prev = dp[i - 1][j]
                    cand = (prev[0] - 3.0, prev[1] - pen[i - 1][j])
                    if cand > best:
                        best, how = cand, "insert"
                dp[i][j], bt[i][j] = best, how
        place = [None] * n
        inserts = collections.defaultdict(list)            # gap -> [token idx], ascending
        i, j = n, m
        while i > 0 or j > 0:
            how = bt[i][j]
            if how == "skip":
                j -= 1
            elif how == "match":
                i, j = i - 1, j - 1
                place[i] = cols[j]
            else:
                i -= 1
                inserts[j].insert(0, i)
        if inserts:
            rebuilt = []
            for gap in range(m + 1):
                for ti in inserts.get(gap, ()):
                    nc = _Col()
                    place[ti] = nc
                    rebuilt.append(nc)
                if gap < m:
                    rebuilt.append(cols[gap])
            cols[:] = rebuilt
        for col, tok, cls in zip(place, toks, classes):
            col.add(tok, weight, cls)
        out.append(place)
    return out


def merge_columns(cols: list, placements: list, cooc) -> None:
    """Merge columns of mutually exclusive alternatives when moving one onto
    the other breaks no sequence's print order; never across known classes or
    shared tokens. Mutates `cols` and the columns inside `placements`."""
    while True:
        index = {id(c): k for k, c in enumerate(cols)}
        occ = [{index[id(c)] for c in place} for place in placements]
        for i, k in itertools.combinations(range(len(cols)), 2):
            a, b = cols[i], cols[k]
            ca, cb = a.main_cls(), b.main_cls()
            if ca is not None and cb is not None and ca != cb:
                continue
            if set(a.toks) & set(b.toks):
                continue
            if any(frozenset((x, y)) in cooc for x in a.toks for y in b.toks):
                continue
            between = set(range(i + 1, k))
            safe_k_to_i = not any((k in o) and (o & between) for o in occ)
            safe_i_to_k = not any((i in o) and (o & between) for o in occ)
            if not (safe_k_to_i or safe_i_to_k):
                continue
            keep, drop = (a, b) if safe_k_to_i else (b, a)
            keep.toks.update(drop.toks)
            keep.cls.update(drop.cls)
            cols.remove(drop)
            for place in placements:
                for t, c in enumerate(place):
                    if c is drop:
                        place[t] = keep
            break
        else:                       # no pair merges: done
            return


def _label_axes(g: dict, mnemonic: str, axes: list) -> None:
    """Name each column: an opcode-specific label for a class's k-th column,
    else the class label, numbered when it repeats."""
    per_op = (g["opcodes"].get(mnemonic) or {}).get("axis_labels") or {}
    seen = collections.Counter()
    total = collections.Counter(ax["classes"][0] if ax["classes"] else "misc"
                                for ax in axes)
    for ax in axes:
        cls = ax["classes"][0] if ax["classes"] else "misc"
        seen[cls] += 1
        k = seen[cls]
        label = per_op.get(f"{cls}#{k}") or per_op.get(cls)
        if not label:
            base = (g["classes"].get(cls) or {}).get("label") or "Modifier"
            label = base if total[cls] == 1 else f"{base} {k}"
        ax["label"] = label
        ax["class"] = cls


def _carrier_precedence(opts: list, heads: dict, modifier_order) -> tuple:
    """({(a, b): rows} from the form's seen heads, {(a, b): n} from its
    modifier_order): evidence that carrier a prints before b. Only a token
    exactly one carrier can print says where that carrier printed."""
    owner = collections.defaultdict(set)
    for i, o in enumerate(opts):
        for toks, res, _ in o:
            if not res:
                for t in toks:
                    owner[t].add(i)

    def carriers_of(tokens):
        return [next(iter(owner[t])) for t in tokens if len(owner.get(t, ())) == 1]
    seen_e, mo_e = collections.Counter(), collections.Counter()
    for mods, n in (heads or {}).items():
        for a, b in itertools.combinations(carriers_of(t for t in mods.split(".") if t), 2):
            if a != b:
                seen_e[(a, b)] += int(n)
    mo = [p for t in (modifier_order or []) if isinstance(t, str) for p in t.split(".") if p]
    for a, b in itertools.combinations(carriers_of(mo), 2):
        if a != b:
            mo_e[(a, b)] += 1
    return seen_e, mo_e


def _print_order(seen_e, mo_e, a: int, b: int) -> "int | None":
    """+1: a prints first; -1: b does; 0: each prints on both sides (IMAD's
    WIDE, U32, X); None: nothing says."""
    for e in (seen_e, mo_e):
        x, y = e.get((a, b), 0), e.get((b, a), 0)
        if x and y:
            return 0
        if x or y:
            return 1 if x else -1
    return None


def _reach(pairs: set, n: int) -> set:
    rel = set(pairs)
    for k in range(n):
        for i in range(n):
            if (i, k) in rel:
                for j in range(n):
                    if (k, j) in rel:
                        rel.add((i, j))
    return rel


def _closed(before: set, n: int) -> set:
    """Transitive closure of a precedence relation on n carriers. Orders
    within a cycle contradict each other and are dropped, and nothing is
    inferred through the cycle."""
    reach = _reach(before, n)
    kept = {(i, j) for i, j in before if i != j and (j, i) not in reach}
    return {(i, j) for i, j in _reach(kept, n) if i != j}


def _settle(groups: tuple, prec, cands, hold, rows, ncols: int,
            weak=frozenset()) -> "list | None":
    """A pick's tokens in distinct columns, [(token, column)] or None when no
    placement keeps every group's printed order. Minimizes, in order: broken
    carrier orders, tokens in a column that does not hold them, broken weak
    (canonical) orders, then maximizes corpus rows. Exact: a DP over columns
    whose state is the set of tokens placed. `weak` keeps mirror picks (IMMA's
    A=S8,B=U8 and A=U8,B=S8) in two layouts."""
    slots = [(gi, t) for gi, grp in enumerate(groups) for t in grp]
    n = len(slots)
    if n == 0:
        return []
    cs = [set(cands(t)) for _, t in slots]
    if not all(cs):
        return None
    hs = [hold(t) for _, t in slots]
    # An order breaks when a later group's token lands left of the earlier
    # group's last token; it is counted once, as that last token is placed.
    k = len(groups)
    hard = [0] * n                      # a group's earlier tokens
    gmask = [0] * k
    for i, (gi, _) in enumerate(slots):
        hard[i] = gmask[gi]
        gmask[gi] |= 1 << i
    last = {gi: i for i, (gi, _) in enumerate(slots)}
    later = [[gj for gj in range(k) if (gi, gj) in prec] for gi in range(k)]
    later_w = [[gj for gj in range(k) if (gi, gj) in weak] for gi in range(k)]
    states = {0: ((0, 0, 0, 0), None)}  # placed -> (cost, back pointer)
    for col in range(ncols):
        nxt = dict(states)              # leaving the column empty
        for mask, (cost, back) in states.items():
            for i in range(n):
                bit = 1 << i
                if mask & bit or col not in cs[i] or hard[i] & ~mask:
                    continue
                gi, t = slots[i]
                ends = last[gi] == i
                c = (cost[0] + (sum(1 for gj in later[gi] if mask & gmask[gj]) if ends else 0),
                     cost[1] + (col not in hs[i]),
                     cost[2] + (sum(1 for gj in later_w[gi] if mask & gmask[gj]) if ends else 0),
                     cost[3] - rows(t, col))
                if mask | bit not in nxt or c < nxt[mask | bit][0]:
                    nxt[mask | bit] = (c, (back, i, col))
        states = nxt
    end = states.get((1 << n) - 1)
    if end is None:
        return None
    out, back = [], end[1]
    while back is not None:
        back, i, col = back
        out.append((slots[i][1], col))
    return out[::-1]


def _weak_order(present: list, prec, free: set, key: list) -> frozenset:
    """The canonical order of unordered (`free`) carrier pairs: the linear
    extension of `prec` that takes the lowest-bit carrier first."""
    left, line = set(range(len(present))), []
    while left:
        ready = [i for i in left if not any((j, i) in prec for j in left)]
        if not ready:
            break
        i = min(ready, key=lambda i_: key[present[i_]])
        line.append(i)
        left.remove(i)
    pos = {g: n for n, g in enumerate(line)}
    return frozenset((i, j) for i in pos for j in pos
                     if pos[i] < pos[j] and (i, j) not in prec
                     and frozenset((present[i], present[j])) in free)


def _loose_pairs(unplaced, col_toks: list, held_tuples) -> list:
    """Value pairs [a, x, b, y] (a < b) that unplaced picks put together and
    no placed combination does; '' marks a column holding none of a pick's
    tokens. `unplaced`: each pick's token set."""
    if not unplaced:
        return []
    held = {(a_, vals[a_], b_, vals[b_]) for vals in held_tuples
            for a_, b_ in itertools.combinations(range(len(vals)), 2)}
    n = len(col_toks)
    loose = set()
    for toks_ in unplaced:
        at = [{t for t in toks_ if t in col_toks[j]} or {""} for j in range(n)]
        loose.update((a_, x, b_, y) for a_, b_ in itertools.combinations(range(n), 2)
                     for x in at[a_] for y in at[b_])
    return [list(p) for p in sorted(loose - held)]
