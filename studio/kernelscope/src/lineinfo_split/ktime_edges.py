"""Dependency edges between marks: the tag grammar and the analysis (docs/KTIME_PLAN.md D2.4).

    name   := label tag*            (then, on a copy, the serve's " · k/N")
    tag    := " " ( "<" | ">" ) edge
    edge   := [A-Za-z0-9_.-]+

``label >edge`` produces ``edge`` (the warp finished writing it); ``label <edge`` consumes it
(the warp entered the stage reading it); several tags may follow. Every ``<``/``>`` starts a tag,
so :func:`tag_why` refuses one elsewhere, a tag with no edge or glued to a word, a word after a
tag, a repeated edge, and a mark both needing and producing one edge. The serve's copy suffix is
stripped first (``·`` and spaces are not edge characters).

:func:`analyze` runs over rows ``(name, warp, fire, iter, t)`` per firing of a timed arrival
mark (``t``: cycles from the grid's first entry). Iteration k of a mark in a warp is its k-th
kept firing; a warp firing fewer times is not in iteration k, and marks whose counts differ
between warps are noted. Per (edge, k) the last producer is the latest tick (ties: smaller warp,
then name), ``lateness`` = last - median. Per consumer firing: ``inputs_ready`` = the latest
last-producer tick over its needed edges (``ready_edge``; None with ``missing`` when an edge has
no producer at k); ``slack`` = entered - inputs_ready (> 0 late, < 0 ``wait``); ``busy`` = the
last mark the warp passed in between.

The critical chain of iteration k (:func:`chain`): a consumer can go at max(entered,
inputs_ready). Start at the latest go; step back through its ``delay`` (when late), the last
producer P of its ready edge, then P's warp's latest consumer firing with go <= P (a ``stage``
segment), until P's warp has none (a ``head`` segment from the first tagged tick). Segments tile
the iteration exactly; ``share`` = cycles / span. Stdlib only (``inline_sass.syntax`` imports
the grammar).
"""
from __future__ import annotations

import bisect
import re
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple

__all__ = ["EDGE_TOKEN", "Tags", "tag_why", "parse", "base_of", "tags_of", "analyze",
           "chain", "median", "p95"]

EDGE_TOKEN = "[A-Za-z0-9_.-]+"
_EDGE_RE = re.compile(EDGE_TOKEN)
#: the serve's copy suffix for a mark reached twice ("tile · 1/2"; ktime_marks' _INSTANCE_RE)
_INSTANCE_RE = re.compile(r"(.+) · [0-9]+/[0-9]+", re.DOTALL)
_WHAT = "dependency tags ('label >edge' produces, 'label <edge' needs; edge [A-Za-z0-9_.-]+)"


class Tags(NamedTuple):
    """A mark name's label and the edges it needs (``<``) and produces (``>``), in order."""
    label: str
    consumes: Tuple[str, ...]
    produces: Tuple[str, ...]

    @property
    def tagged(self) -> bool:
        return bool(self.consumes or self.produces)


def base_of(name: str) -> str:
    """``name`` without the serve's copy suffix (``"a >x · 1/2"`` -> ``"a >x"``)."""
    m = _INSTANCE_RE.fullmatch(name) if isinstance(name, str) else None
    return m.group(1) if m else name


def _read(name: str) -> Tuple[Optional[Tags], Optional[str]]:
    base = base_of(name)
    cut = [k for k in (base.find("<"), base.find(">")) if k >= 0]
    if not cut:
        return Tags(base, (), ()), None
    i = min(cut)
    if i == 0:
        return None, f"{_WHAT}: a tagged name starts with its label, not '{base[0]}'"
    if base[i - 1] != " ":
        near = base[max(0, i - 12):i + 12]
        return None, (f"{_WHAT}: '{base[i]}' starts a tag and follows one space; '{near}' "
                      f"glues it to the word before (write 'label {base[i]}edge')")
    label = base[:i - 1]
    if label.endswith(" "):
        return None, f"{_WHAT}: one space, not more, between the label and the first tag"
    need: List[str] = []
    make: List[str] = []
    seen: Dict[str, str] = {}
    for w in base[i:].split(" "):
        if not w:
            return None, f"{_WHAT}: one space, not more, between two tags, and none after the last"
        if w[0] not in "<>":
            return None, f"{_WHAT}: the tags come last; '{w}' follows a tag"
        edge = w[1:]
        if not edge:
            return None, f"{_WHAT}: '{w}' names no edge"
        if not _EDGE_RE.fullmatch(edge):
            return None, f"{_WHAT}: '{edge}' is not an edge name"
        if edge in seen:
            if seen[edge] == w[0]:
                return None, f"{_WHAT}: edge '{edge}' is tagged twice"
            return None, (f"{_WHAT}: one mark both needs and produces edge '{edge}' (its slack "
                          "would be 0 by construction); use two marks")
        seen[edge] = w[0]
        (need if w[0] == "<" else make).append(edge)
    return Tags(label, tuple(need), tuple(make)), None


def tag_why(name: str) -> Optional[str]:
    """Why ``name``'s tags break the grammar, or None (no ``<``/``>``: an ordinary mark)."""
    if not isinstance(name, str):
        return "a mark name is a string"
    return _read(name)[1]


def parse(name: str) -> Tags:
    """``name`` read by the grammar; ValueError with the :func:`tag_why` text otherwise."""
    tags, why = _read(name) if isinstance(name, str) else (None, "a mark name is a string")
    if why is not None:
        raise ValueError(why)
    return tags


def tags_of(names: Iterable[str]) -> Dict[str, Tags]:
    """The tagged names with their tags; names breaking the grammar (older captures) are left
    out for :func:`analyze`'s caller to list as ``bad``."""
    out = {}
    for n in names:
        t, why = _read(n) if isinstance(n, str) else (None, "not a string")
        if why is None and t.tagged:
            out[n] = t
    return out


# numbers
def median(v: List[Any]):
    """The middle value or mean of the two middles (``ktime_sqlguard`` ``median()``)."""
    v = sorted(v)
    if not v:
        return None
    h = len(v) >> 1
    if len(v) % 2:
        return v[h]
    a, b = v[h - 1], v[h]
    if isinstance(a, int) and isinstance(b, int) and not (a + b) % 2:
        return (a + b) // 2
    s = (a + b) / 2
    return int(s) if isinstance(s, float) and s.is_integer() else s


def p95(v: List[Any]):
    """The engine's nearest rank (``pctl(x, 95)``): sorted element floor(n * 95 / 100)."""
    v = sorted(v)
    return v[min(len(v) - 1, (len(v) * 95) // 100)] if v else None


# analysis
def analyze(ticks: Iterable[tuple], tags: Dict[str, Tags],
            spans: Optional[Dict[str, Tags]] = None) -> dict:
    """The per-iteration numbers (module docstring) over ``ticks`` (every kept firing of every
    timed arrival mark, tagged or not, since an untagged mark can be what a warp was busy in;
    ``iter`` is the firing's own number where known) and ``tags`` (:func:`tags_of`). ``spans``:
    tagged brackets and blocks, which are not edge ends (noted). -> ``{edges, edge_iters,
    consumers, fires, needs, first, last}``; ``first`` and ``last`` feed :func:`chain`."""
    producers: Dict[str, List[str]] = {}
    needs: Dict[str, Tuple[str, ...]] = {}
    for name in sorted(tags):
        tg = tags[name]
        for e in tg.produces:
            producers.setdefault(e, []).append(name)
        if tg.consumes:
            needs[name] = tg.consumes
    edge_names = sorted(set(producers) | {e for es in needs.values() for e in es})
    by_warp: Dict[Any, List[tuple]] = {}
    prod: Dict[tuple, List[tuple]] = {}
    cons: List[tuple] = []
    fires: Dict[str, Dict[Any, int]] = {}
    renumbered: Dict[str, int] = {}
    first: Dict[int, tuple] = {}
    for name, warp, fire, it, t in ticks:
        if t is None or fire is None:
            continue
        by_warp.setdefault(warp, []).append((t, name))
        tg = tags.get(name)
        if tg is None:
            continue
        f = fires.setdefault(name, {})
        f[warp] = f.get(warp, 0) + 1
        if it != fire:
            renumbered[name] = renumbered.get(name, 0) + 1
        cur = first.get(fire)
        if cur is None or (t, _wkey(warp), name) < (cur[0], _wkey(cur[1]), cur[2]):
            first[fire] = (t, warp, name)
        for e in tg.produces:
            prod.setdefault((e, fire), []).append((t, warp, name))
        if tg.consumes:
            cons.append((name, fire, warp, t))
    sorted_marks: Dict[Any, Tuple[List[Any], List[str]]] = {}
    for w, lst in by_warp.items():
        lst.sort()
        sorted_marks[w] = ([t for t, _n in lst], [n for _t, n in lst])
    last: Dict[tuple, dict] = {}
    edge_iters = []
    for (e, k) in sorted(prod):
        ps = prod[(e, k)]
        t, w, nm = min(ps, key=lambda x: (-x[0], _wkey(x[1]), x[2]))
        med = median([x[0] for x in ps])
        row = {"edge": e, "iter": k, "n": len(ps), "first_t": min(x[0] for x in ps),
               "med_t": med, "last_t": t, "lateness": t - med, "last_mark": nm,
               "last_warp": w}
        last[(e, k)] = row
        edge_iters.append(row)
    consumers = []
    for name, k, warp, entered in sorted(cons, key=lambda x: (x[0], x[1], _wkey(x[2]))):
        got = [(last[(e, k)]["last_t"], e) for e in needs[name] if (e, k) in last]
        missing = sorted(e for e in needs[name] if (e, k) not in last)
        row = {"consumer": name, "iter": k, "warp": warp, "entered": entered,
               "inputs_ready": None, "ready_edge": None, "ready_mark": None,
               "ready_warp": None, "slack": None, "busy": None,
               "missing": ",".join(missing) or None}
        if not missing:
            ready, edge = min(got, key=lambda x: (-x[0], x[1]))
            lp = last[(edge, k)]
            row.update(inputs_ready=ready, ready_edge=edge, ready_mark=lp["last_mark"],
                       ready_warp=lp["last_warp"], slack=entered - ready,
                       busy=_busy(sorted_marks.get(warp) or ([], []), ready, entered))
        consumers.append(row)
    span_edges: Dict[str, List[str]] = {}
    for name, tg in sorted((spans or {}).items()):
        for e in tg.consumes + tg.produces:
            span_edges.setdefault(e, []).append(name)
    edges = []
    for e in sorted(set(edge_names) | set(span_edges)):
        users = sorted(c for c, es in needs.items() if e in es)
        made = producers.get(e, [])
        why = []
        if not made:
            why.append("no mark produces it")
        elif not any(x == e for x, _k in prod):
            why.append("its producers never fired")
        if not users:
            why.append("no mark needs it")
        for m in made + users:
            per_warp = (fires.get(m) or {}).values()
            lo_hi = (min(per_warp), max(per_warp)) if per_warp else None
            if lo_hi and lo_hi[0] != lo_hi[1]:
                why.append(f"'{m}' fires {lo_hi[0]}-{lo_hi[1]} times per warp: iteration k is "
                           "each warp's k-th firing, so a warp that fires it less is not in "
                           "the later iterations")
            if renumbered.get(m):
                why.append(f"'{m}' kept only some firings (loops last / stats, or a wrapped "
                           "ring): iteration k is its k-th KEPT firing, not the k-th trip")
        for m in span_edges.get(e, []):
            why.append(f"'{m}' is a span (bracket or block), not an arrival: it is no end "
                       "of the edge")
        edges.append({"edge": e, "producers": made, "consumers": users,
                      "producer_firings": sum(len(v) for (x, _k), v in prod.items() if x == e),
                      "consumer_firings": sum(1 for c in cons if c[0] in users),
                      "iters": sum(1 for (x, _k) in prod if x == e),
                      "note": "; ".join(dict.fromkeys(why)) or None})
    return {"edges": edges, "edge_iters": edge_iters, "consumers": consumers,
            "fires": {n: (min(f.values()), max(f.values())) for n, f in sorted(fires.items())},
            "needs": needs, "first": first, "last": last}


def _wkey(w):
    return (isinstance(w, str), w)


def _busy(marks: Tuple[List[Any], List[str]], lo, hi) -> Optional[str]:
    """The latest mark with lo < t < hi in the parallel (tick, name)-sorted lists, or None."""
    ts, names = marks
    j = bisect.bisect_left(ts, hi) - 1
    if j < 0 or not ts[j] > lo:
        return None
    t = ts[j]
    while j > 0 and ts[j - 1] == t:
        j -= 1
    return names[j]


def chain(an: dict, k: int) -> Optional[dict]:
    """The critical chain of iteration ``k``, or None when no consumer firing has its inputs
    ready -> ``{iter, start, end, cycles, first_mark, first_warp, segments}``, each segment
    ``{kind, edge, from, to, warp, t0, t1, cycles, share, busy?}`` in time order."""
    nodes = [c for c in an["consumers"] if c["iter"] == k and c["inputs_ready"] is not None]
    if not nodes:
        return None

    def go(c):
        return max(c["entered"], c["inputs_ready"])
    by_warp: Dict[Any, List[dict]] = {}
    for c in nodes:
        by_warp.setdefault(c["warp"], []).append(c)
    node = min(nodes, key=lambda c: (-go(c), _wkey(c["warp"]), c["consumer"]))
    end = go(node)
    start, s_warp, s_mark = an["first"][k]
    seen = set()
    segs: List[dict] = []
    while True:
        seen.add(id(node))
        if node["entered"] > node["inputs_ready"]:
            segs.append({"kind": "delay", "edge": node["ready_edge"], "from": node["ready_mark"],
                         "to": node["consumer"], "warp": node["warp"],
                         "t0": node["inputs_ready"], "t1": node["entered"],
                         "busy": node["busy"]})
        lp = an["last"][(node["ready_edge"], k)]
        pt, pw = lp["last_t"], lp["last_warp"]
        cands = [c for c in by_warp.get(pw) or [] if id(c) not in seen and go(c) <= pt]
        if not cands:
            segs.append({"kind": "head", "edge": node["ready_edge"], "from": s_mark,
                         "to": lp["last_mark"], "warp": pw, "t0": start, "t1": pt,
                         "from_warp": s_warp})
            break
        prev = min(cands, key=lambda c: (-go(c), -c["entered"], c["consumer"]))
        segs.append({"kind": "stage", "edge": node["ready_edge"], "from": prev["consumer"],
                     "to": lp["last_mark"], "warp": pw, "t0": go(prev), "t1": pt})
        node = prev
    segs.reverse()
    span = end - start
    for s in segs:
        s["cycles"] = s["t1"] - s["t0"]
        s["share"] = round(s["cycles"] / span, 4) if span > 0 else None
    return {"iter": k, "start": start, "end": end, "cycles": span, "first_mark": s_mark,
            "first_warp": s_warp, "segments": segs}
