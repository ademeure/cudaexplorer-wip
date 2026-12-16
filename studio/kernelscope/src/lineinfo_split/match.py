"""Cross-version SASS matching: block- and instruction-level alignment of two
``lineinfo-split/artifact@1`` dicts of one kernel, robust to reordering, register renaming and
unrolling (docs/MATCHING.md).

Two anchors a binary diff lacks: source parts (instructions match by what source they compute)
and traced values (bitwise traces confirm or refute pairs). Every pair carries a tier naming
its evidence; order-based ties are ``occurrence``; an ambiguous match is promoted (tier
``value``) only when the values admit exactly one consistent bijection; ``unmatched`` is a
first-class outcome.
"""
from __future__ import annotations

import bisect
import difflib
import itertools
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

SCHEMA = "lineinfo-split/match@1"

_REUSE_RE = re.compile(r"\.reuse\b")
_PRED_RE = re.compile(r"^@(!?)(?:UP\d+|P\d+|PT)\s+")
_LABEL_RE = re.compile(r"`\([^)]*\)")
# Allocation-sensitive register numbers; RZ/URZ/PT/SR_*, immediates and c[][] stay verbatim.
_REG_RE = re.compile(r"\b(UR|UP|R|P|B)(\d+)\b")


def norm_sass(sass: str) -> Tuple[str, str, str]:
    """``(pred_shape, opcode, normalized_text)``: register and predicate numbers, ``.reuse``
    and label names dropped; opcode, modifiers, immediates and constant operands kept."""
    s = _REUSE_RE.sub("", sass.strip())
    pred = ""
    m = _PRED_RE.match(s)
    if m:
        pred = "@!" if m.group(1) else "@"
        s = s[m.end():]
    s = _LABEL_RE.sub("`(.L)", s)
    opcode = s.split(None, 1)[0] if s else ""
    body = _REG_RE.sub(lambda mo: mo.group(1), s)
    return pred, opcode, (pred + " " + body) if pred else body


# Basic blocks from split_insns rows (docs/MATCHING.md names the seam to the `flow` layer).

_TERM = {"BRA", "BRX", "JMP", "JMX", "EXIT", "RET", "KILL", "BREAK",
         "CALL", "CAL", "JCAL", "RTT"}
# of those, the ones that never fall through unguarded
_NOFALL = {"BRA", "BRX", "JMP", "JMX", "EXIT", "RET", "KILL", "BREAK", "RTT"}
_TGT_RE = re.compile(r"`\(([^)]+)\)")

CFG_METHOD = ("match-local CFG: leaders = entry, labeled insns, insns after "
              "{%s}; edges = taken branch targets (label-resolved) + guarded/"
              "non-transfer fall-throughs; BRX/JMX -> term_indirect, no "
              "fabricated edges; back = target at or before the branch"
              % ",".join(sorted(_TERM)))


class _Insn:
    __slots__ = ("idx", "sass", "part", "file", "line", "pred", "opcode",
                 "norm", "base", "cpart", "pos")

    def __init__(self, row: dict, pos: int):
        self.idx = row["idx"]
        self.sass = row.get("sass", "")
        self.part = row.get("part")
        self.file = row.get("file")
        self.line = row.get("line")
        self.pos = pos
        self.pred, self.opcode, self.norm = norm_sass(self.sass)
        self.base = self.opcode.split(".")[0] if self.opcode else ""
        self.cpart: Any = None  # common part id, filled per matching side


def _build_cfg(rows: List[dict]) -> dict:
    """Basic blocks and edges from rows (labels included); each block's "_insns" is stripped
    before JSON emission."""
    insns: List[_Insn] = []
    labels_before: Dict[int, List[str]] = {}
    for r in rows:
        if "label" in r:
            labels_before.setdefault(len(insns), []).append(r["label"])
        else:
            insns.append(_Insn(r, len(insns)))
    n = len(insns)
    leaders = set([0] if n else [])
    for p in labels_before:
        if p < n:
            leaders.add(p)
    for i, ins in enumerate(insns):
        if ins.base in _TERM and i + 1 < n:
            leaders.add(i + 1)
    order = sorted(leaders)
    blocks: List[dict] = []
    label2block: Dict[str, int] = {}
    for bi, first in enumerate(order):
        last = (order[bi + 1] - 1) if bi + 1 < len(order) else n - 1
        labs = labels_before.get(first, [])
        blocks.append({"id": bi, "first": insns[first].idx,
                       "last": insns[last].idx,
                       "label": labs[0] if labs else None,
                       "n": last - first + 1,
                       "_insns": insns[first:last + 1]})
        for lab in labs:
            label2block[lab] = bi
    edges: List[List[Any]] = []
    for b in blocks:
        t: _Insn = b["_insns"][-1]
        if t.base in {"BRX", "JMX"}:
            b["term_indirect"] = True
        else:
            for lab in _TGT_RE.findall(t.sass):
                if t.base in _TERM and lab in label2block:
                    to = label2block[lab]
                    kind = "back" if blocks[to]["_insns"][0].pos <= t.pos else "br"
                    edges.append([b["id"], to, kind])
        falls = (t.base not in _TERM) or (t.base not in _NOFALL) or bool(t.pred)
        if falls and b["id"] + 1 < len(blocks):
            edges.append([b["id"], b["id"] + 1,
                          "call" if t.base in {"CALL", "CAL", "JCAL"} else "ft"])
    return {"blocks": blocks, "edges": edges, "method": CFG_METHOD}


# Part identity across versions: each tier accepts keys unique on both sides, leftovers fall
# through. Tier labels are wire.
def _proles(p: dict) -> tuple:
    """Role bits: a condition, an assignment and a declaration are different slots."""
    return (bool(p.get("cond")), bool(p.get("assign")), bool(p.get("decl")))


_PART_TIERS = [
    ("content",       lambda p: (p.get("file"), p.get("op"), _proles(p),
                                 p.get("text"), _pline(p), p.get("temp"))),
    ("content-line",  lambda p: (p.get("file"), p.get("op"), _proles(p),
                                 p.get("text"), _pline(p))),      # temp renumbered
    ("content-text",  lambda p: (p.get("file"), p.get("op"), _proles(p),
                                 p.get("text"))),                 # moved lines
    ("edited-slot",   lambda p: (p.get("file"), p.get("temp"),
                                 _pline(p)) if p.get("temp") else None),
]


def _pline(p: dict):
    return p.get("logical_line") or p.get("out_line")


def _file_correspondence(a: dict, b: dict, notes: List[str]):
    """Cross-version identity of part.file: identical path lists keep paths, equal-length lists
    correspond by order (a renamed kernel file), otherwise identical paths only. Always noted."""
    fa = [f.get("path") for f in (a.get("files") or [])]
    fb = [f.get("path") for f in (b.get("files") or [])]
    if fa == fb or not fa or not fb:
        return (lambda f: f), (lambda f: f)
    if len(fa) == len(fb):
        if fa != fb:
            notes.append("part files corresponded by files[] order: %s <-> %s"
                         % (fa, fb))
        ma = {p: i for i, p in enumerate(fa)}
        mb = {p: i for i, p in enumerate(fb)}
        return (lambda f, m=ma, d=fa: m.get(f if f is not None else d[0], f)), \
               (lambda f, m=mb, d=fb: m.get(f if f is not None else d[0], f))
    notes.append("file lists differ in length (%d vs %d): parts match only "
                 "on identical paths" % (len(fa), len(fb)))
    return (lambda f: f), (lambda f: f)


def align_parts(a: dict, b: dict, notes: Optional[List[str]] = None) -> dict:
    """Part A -> part B by content -> ``{pairs, a2b, b2a, unmatched_a, unmatched_b, ambiguous}``;
    ``edited-slot`` pairs (same slot, new text) are the edit candidates."""
    if notes is None:
        notes = []
    nfa, nfb = _file_correspondence(a, b, notes)
    parts_a = [dict(p, file=nfa(p.get("file"))) for p in (a.get("parts") or [])]
    parts_b = [dict(p, file=nfb(p.get("file"))) for p in (b.get("parts") or [])]
    pairs: List[dict] = []
    a2b: Dict[int, int] = {}
    b2a: Dict[int, int] = {}
    rest_a = list(range(len(parts_a)))
    rest_b = list(range(len(parts_b)))
    for tier, keyfn in _PART_TIERS:
        ka: Dict[Any, List[int]] = defaultdict(list)
        kb: Dict[Any, List[int]] = defaultdict(list)
        for i in rest_a:
            k = keyfn(parts_a[i])
            if k is not None:
                ka[k].append(i)
        for j in rest_b:
            k = keyfn(parts_b[j])
            if k is not None:
                kb[k].append(j)
        for k, la in ka.items():
            lb = kb.get(k, [])
            if len(la) == 1 and len(lb) == 1:
                i, j = la[0], lb[0]
                pairs.append({"a": i, "b": j, "tier": tier})
                a2b[i] = j
                b2a[j] = i
        rest_a = [i for i in rest_a if i not in a2b]
        rest_b = [j for j in rest_b if j not in b2a]
    # Occurrence tier: a key repeated equally on both sides pairs in program order, labelled.
    ambiguous: List[dict] = []
    keyfn = _PART_TIERS[2][1]  # content-text
    ka = defaultdict(list)
    kb = defaultdict(list)
    for i in rest_a:
        ka[keyfn(parts_a[i])].append(i)
    for j in rest_b:
        kb[keyfn(parts_b[j])].append(j)
    for k, la in ka.items():
        lb = kb.get(k, [])
        if lb and len(la) == len(lb):
            grp = {"key": list(k), "a": list(la), "b": list(lb),
                   "paired": "occurrence"}
            ambiguous.append(grp)
            for i, j in zip(la, lb):
                pairs.append({"a": i, "b": j, "tier": "occurrence"})
                a2b[i] = j
                b2a[j] = i
    rest_a = [i for i in rest_a if i not in a2b]
    rest_b = [j for j in rest_b if j not in b2a]
    return {"pairs": pairs, "a2b": a2b, "b2a": b2a,
            "unmatched_a": rest_a, "unmatched_b": rest_b,
            "ambiguous": ambiguous}


def _common_part(ins: _Insn, side: str, a2b: Dict[int, int],
                 b2a: Dict[int, int]):
    """Common provenance id in A part space; unmapped parts get side-tagged sentinels."""
    p = ins.part
    if p is None:
        return None
    if side == "a":
        return p if p in a2b else ("ua", p)
    return b2a[p] if p in b2a else ("ub", p)


def _sig(block: dict) -> tuple:
    return tuple((i.norm, i.cpart) for i in block["_insns"])


def _block_score(A: dict, B: dict, na: int, nb: int) -> float:
    ia, ib = A["_insns"], B["_insns"]
    ratio = difflib.SequenceMatcher(None, [i.opcode for i in ia],
                                    [i.opcode for i in ib]).ratio()
    pa = {i.cpart for i in ia if i.cpart is not None}
    pb = {i.cpart for i in ib if i.cpart is not None}
    if pa or pb:
        pj = len(pa & pb) / len(pa | pb)
        wp, wo = 0.45, 0.35
    else:
        pj, wp, wo = 0.0, 0.0, 0.8
    term = 1.0 if (ia[-1].base, ia[-1].pred) == (ib[-1].base, ib[-1].pred) else 0.0
    pos = 1.0 - abs(A["id"] / max(na, 1) - B["id"] / max(nb, 1))
    return wp * pj + wo * ratio + 0.1 * term + 0.1 * pos


BLOCK_THRESHOLD = 0.5


def _match_blocks(cfa: dict, cfb: dict) -> Tuple[List[dict], List[int], List[int]]:
    """Exact signatures, then greedy 1-1 by similarity, then 1-N / N-1 attachment of leftovers
    (unrolled loops span blocks). Groups are ``{"a", "b", "kind", "confidence", "score"}``."""
    A, B = cfa["blocks"], cfb["blocks"]
    na, nb = len(A), len(B)
    pair_of_a: Dict[int, dict] = {}
    pair_of_b: Dict[int, dict] = {}
    groups: List[dict] = []

    def add(aids, bids, conf, score):
        g = {"a": list(aids), "b": list(bids), "kind": "1-1",
             "confidence": conf, "score": round(score, 4)}
        groups.append(g)
        for x in aids:
            pair_of_a[x] = g
        for y in bids:
            pair_of_b[y] = g
        return g

    sa: Dict[tuple, List[int]] = defaultdict(list)
    sb: Dict[tuple, List[int]] = defaultdict(list)
    for b in A:
        sa[_sig(b)].append(b["id"])
    for b in B:
        sb[_sig(b)].append(b["id"])
    for k, la in sa.items():
        lb = sb.get(k, [])
        if len(la) == 1 and len(lb) == 1:
            add([la[0]], [lb[0]], "exact", 1.0)
        elif la and lb and len(la) == len(lb):
            for x, y in zip(la, lb):    # identical repeated blocks, in order
                add([x], [y], "exact-occurrence", 1.0)
    cand = []
    for a in A:
        if a["id"] in pair_of_a:
            continue
        for b in B:
            if b["id"] in pair_of_b:
                continue
            s = _block_score(a, b, na, nb)
            if s >= BLOCK_THRESHOLD:
                cand.append((s, a["id"], b["id"]))
    for s, x, y in sorted(cand, key=lambda t: (-t[0], t[1], t[2])):
        if x in pair_of_a or y in pair_of_b:
            continue
        add([x], [y], "strong" if s >= 0.75 else "weak", s)
    for b in B:
        if b["id"] in pair_of_b:
            continue
        best, bs = None, BLOCK_THRESHOLD
        for a in A:
            s = _block_score(a, b, na, nb)
            if s > bs:
                best, bs = a["id"], s
        if best is not None:
            g = pair_of_a.get(best)
            if g is None:
                g = add([best], [], "weak", bs)
            g["b"].append(b["id"])
            g["kind"] = "1-N" if len(g["a"]) == 1 else "N-M"
            pair_of_b[b["id"]] = g
    for a in A:
        if a["id"] in pair_of_a:
            continue
        best, bs = None, BLOCK_THRESHOLD
        for b in B:
            s = _block_score(a, b, na, nb)
            if s > bs:
                best, bs = b["id"], s
        if best is not None:
            g = pair_of_b.get(best)
            if g is None:
                g = add([], [best], "weak", bs)
            g["a"].append(a["id"])
            g["kind"] = "N-1" if len(g["b"]) == 1 else "N-M"
            pair_of_a[a["id"]] = g
    for g in groups:
        g["a"].sort()
        g["b"].sort()
        la, lb = len(g["a"]), len(g["b"])
        g["kind"] = ("1-1" if la == 1 and lb == 1 else
                     "1-N" if la == 1 else
                     "N-1" if lb == 1 else "N-M")
    un_a = [b["id"] for b in A if b["id"] not in pair_of_a]
    un_b = [b["id"] for b in B if b["id"] not in pair_of_b]
    return groups, un_a, un_b


def _compatible(a: _Insn, b: _Insn) -> bool:
    """Part evidence must not contradict: two different mapped common parts do."""
    ca, cb = a.cpart, b.cpart
    if ca is None or cb is None:
        return True
    if isinstance(ca, tuple) or isinstance(cb, tuple):
        return True
    return ca == cb


def _pair_key(a_items: List[_Insn], b_items: List[_Insn], keyfn, tier: str,
              out: List[dict], expand: bool, compat=None) -> Tuple[List[_Insn], List[_Insn]]:
    """Group both sides by ``keyfn``; equal counts pair in address order (``occ`` when
    repeated); with ``expand`` 1-vs-k becomes 1-to-N with ``iter`` tags."""
    ka: Dict[Any, List[_Insn]] = defaultdict(list)
    kb: Dict[Any, List[_Insn]] = defaultdict(list)
    for i in a_items:
        k = keyfn(i)
        if k is not None:
            ka[k].append(i)
    for j in b_items:
        k = keyfn(j)
        if k is not None:
            kb[k].append(j)
    used_a: set = set()
    used_b: set = set()
    for k, la in ka.items():
        lb = kb.get(k)
        if not lb:
            continue
        if compat is not None:
            # Order-greedy with a compatibility predicate; repeats are occ-tagged and a count
            # difference surfaces as count_mismatch, so identical IADD3s never pair silently.
            multi = len(la) > 1 or len(lb) > 1
            mism = [len(la), len(lb)] if len(la) != len(lb) else None
            taken_b: set = set()
            oc = 0
            for a in la:
                for b in lb:
                    if id(b) in taken_b or not compat(a, b):
                        continue
                    rec = {"a": a.idx, "b": b.idx, "tier": tier}
                    if multi:
                        rec["occ"] = oc
                        if mism is not None:
                            rec["count_mismatch"] = list(mism)
                    out.append(rec)
                    used_a.add(id(a))
                    used_b.add(id(b))
                    taken_b.add(id(b))
                    oc += 1
                    break
            continue
        if len(la) == len(lb):
            for oc, (a, b) in enumerate(zip(la, lb)):
                rec = {"a": a.idx, "b": b.idx, "tier": tier}
                if len(la) > 1:
                    rec["occ"] = oc
                out.append(rec)
                used_a.add(id(a))
                used_b.add(id(b))
        elif expand and len(la) == 1 and len(lb) > 1:
            for it, b in enumerate(lb):
                out.append({"a": la[0].idx, "b": b.idx, "tier": tier,
                            "kind": "1-N", "iter": it})
                used_b.add(id(b))
            used_a.add(id(la[0]))
        elif expand and len(lb) == 1 and len(la) > 1:
            for it, a in enumerate(la):
                out.append({"a": a.idx, "b": lb[0].idx, "tier": tier,
                            "kind": "N-1", "iter": it})
                used_a.add(id(a))
            used_b.add(id(lb[0]))
        else:
            for oc, (a, b) in enumerate(zip(la, lb)):
                out.append({"a": a.idx, "b": b.idx, "tier": tier, "occ": oc,
                            "count_mismatch": [len(la), len(lb)]})
                used_a.add(id(a))
                used_b.add(id(b))
    return ([i for i in a_items if id(i) not in used_a],
            [j for j in b_items if id(j) not in used_b])


def _mapped(i: _Insn) -> bool:
    return i.cpart is not None and not isinstance(i.cpart, tuple)


def _match_insns_in_group(ia: List[_Insn], ib: List[_Insn]) -> Tuple[List[dict], List[_Insn], List[_Insn]]:
    full_a, full_b = list(ia), list(ib)
    out: List[dict] = []
    # exact: normalized SASS and common part (expand covers identical unroll copies)
    ia, ib = _pair_key(ia, ib, lambda i: (i.norm, i.cpart), "exact", out, True)
    # sass: equal text, part evidence absent or one-sided (attribution drift in epilogues)
    ia, ib = _pair_key(ia, ib, lambda i: i.norm, "sass", out, False,
                       compat=_compatible)
    # anchored: same part and opcode, operands drifted
    ia, ib = _pair_key(
        ia, ib,
        lambda i: (i.opcode, i.cpart) if _mapped(i) else None,
        "anchored", out, True)
    # part: the sole leftover carriers of one part on both sides (LEA vs IMAD)
    ca = Counter(i.cpart for i in ia if _mapped(i))
    cb = Counter(j.cpart for j in ib if _mapped(j))
    sole = {p for p in ca if ca[p] == 1 and cb.get(p) == 1}
    if sole:
        ia, ib = _pair_key(ia, ib,
                           lambda i: i.cpart if (_mapped(i) and i.cpart in sole)
                           else None, "part", out, False)
    # opcode: weakest, order-greedy, labelled so a consumer can filter it
    ia, ib = _pair_key(ia, ib, lambda i: i.opcode, "opcode", out, False,
                       compat=_compatible)
    # A leftover whose (opcode, part) names exactly one insn on the other side is an unroll copy.
    key_a: Dict[Any, List[_Insn]] = defaultdict(list)
    key_b: Dict[Any, List[_Insn]] = defaultdict(list)
    for i in full_a:
        if _mapped(i):
            key_a[(i.opcode, i.cpart)].append(i)
    for j in full_b:
        if _mapped(j):
            key_b[(j.opcode, j.cpart)].append(j)
    still_a, still_b = [], []
    for j in ib:
        hosts = key_a.get((j.opcode, j.cpart), []) if _mapped(j) else []
        if len(hosts) == 1:
            out.append({"a": hosts[0].idx, "b": j.idx, "tier": "anchored"})
        else:
            still_b.append(j)
    for i in ia:
        hosts = key_b.get((i.opcode, i.cpart), []) if _mapped(i) else []
        if len(hosts) == 1:
            out.append({"a": i.idx, "b": hosts[0].idx, "tier": "anchored"})
        else:
            still_a.append(i)
    return out, still_a, still_b


def _retag_iters(pairs: List[dict]) -> None:
    """Make 1-N / N-1 structure and occurrence-order iter tags consistent after every pass."""
    bya: Dict[Any, List[dict]] = defaultdict(list)
    byb: Dict[Any, List[dict]] = defaultdict(list)
    for p in pairs:
        bya[p["a"]].append(p)
        byb[p["b"]].append(p)
    for ps in bya.values():
        if len(ps) > 1:
            ps.sort(key=lambda p: p["b"])
            for it, p in enumerate(ps):
                p["kind"] = "1-N"
                p["iter"] = it
                p.pop("occ", None)
    for ps in byb.values():
        if len(ps) > 1 and not any(p.get("kind") == "1-N" for p in ps):
            ps.sort(key=lambda p: p["a"])
            for it, p in enumerate(ps):
                p["kind"] = "N-1"
                p["iter"] = it
                p.pop("occ", None)


def _val_bits(value):
    """trace.py's bit identity: strings are serialized non-finites, floats compare by bits."""
    from .trace import _val_bits as tb
    return tb(value)


#: why a trace of one build mode never joins the parts of the other (verify "off" against a split)
MODE_SWITCH_TRACE_VERBATIM = (
    "this trace ran on a verbatim build (verify \"off\", every statement whole), and these parts are "
    "a line-split build's: a trace of one mode never joins a build of the other, so trace this build")
MODE_SWITCH_ART_VERBATIM = (
    "these parts are a verbatim build's statements (verify \"off\"), and this trace ran on a "
    "line-split build: a trace of one mode never joins a build of the other, so trace this build")
MODE_SWITCH_UNSAID = (
    "these parts are a verbatim build's statements (verify \"off\"), and this trace, from before "
    "traces said their build mode, did not keep them whole: it ran on a line-split build, and a "
    "trace of one mode never joins a build of the other, so trace this build")


def verbatim_build(artifact) -> bool:
    """Is ``artifact`` a verbatim build (verify "off", every statement whole)? It says ``verbatim``,
    and one built before that field says it in its equivalence note: every trace join reads
    the mode here, through versions.is_verbatim, which reads both, as the trace it gets is stamped
    (serve/run/trace.py)."""
    from .versions import is_verbatim
    return is_verbatim(artifact)


def _split_part_count(parts: List[dict]) -> int:
    """How many of ``parts`` the split made. A restored inline-SASS build appends one owner Part
    per binder after them (op "binder", serve/inline_sass_build.OWNER_OP): the binder's text in
    the block's header, which no compiled text holds, so no trace describes it."""
    n = len(parts)
    while n and isinstance(parts[n - 1], dict) and parts[n - 1].get("op") == "binder":
        n -= 1
    return n


def exact_join(parts: List[dict], trace: dict) -> Optional[Dict[int, int]]:
    """Part -> trace sub_id when the trace's sub-expressions, instrument-only probes skipped, are
    ``parts`` field by field (temp, text, line, role): the trace instrumented these very parts.
    None otherwise. A ``synthetic`` part's line is the glue's own block line in the authored text,
    never the line the trace's marked text gives it, so its line is not compared. A restored
    inline-SASS build's trailing owner Parts (:func:`_split_part_count`) are left out of the count
    and map to no sub-expression. The page's twin is waveform.js traceJoin."""
    core = [s for s in (trace.get("subexprs") or []) if not s.get("probe")]
    if not core or len(core) != _split_part_count(parts) or not all(
            isinstance(p, dict)
            and p.get("temp") == s.get("temp") and p.get("text") == s.get("text")
            and (p.get("start_line") == s.get("line") or p.get("synthetic") is True)
            and bool(p.get("cond")) == bool(s.get("cond"))
            and bool(p.get("assign")) == bool(s.get("assign"))
            for p, s in zip(parts, core)):
        return None
    return {i: s["id"] for i, s in enumerate(core)}


def mode_switch(artifact: dict, trace: dict) -> Optional[str]:
    """Why ``trace`` and ``artifact`` are of two build modes, or None: the one rule every trace
    join follows (join_trace_parts, pipeline_rows._trace_part_map, explain._sid_to_art_part; the
    page's twin is waveform.js traceModeSwitch). A trace says ``verbatim``, true or false, for the
    build it ran on (serve/run/trace.py:with_split_replay), and joins only a build of that mode. A
    trace that says neither ran before traces said their mode: on a line-split build, or on a
    verbatim build, whose every statement it kept whole, so it joins a verbatim build only when its
    sub-expressions are that build's statements exactly (:func:`exact_join`)."""
    said = trace.get("verbatim")
    verbatim = verbatim_build(artifact)
    if said is None:
        if not verbatim or exact_join(artifact.get("parts") or [], trace) is not None:
            return None
        return MODE_SWITCH_UNSAID
    if bool(said) == verbatim:
        return None
    return MODE_SWITCH_TRACE_VERBATIM if said else MODE_SWITCH_ART_VERBATIM


def _span(x: dict, part: bool) -> tuple:
    """A part's or a trace sub-expression's source range, ((line, col), (line, col)); a
    sub-expression that records no end (a trace before end_line) is its start point."""
    start = (x.get("start_line") if part else x.get("line"), x.get("start_col") if part else x.get("col"))
    end = (x.get("end_line"), x.get("end_col"))
    return start, (end if None not in end else start)


def _holds(outer: tuple, inner: tuple) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def statement_join(artifact: dict, trace: dict) -> Tuple[Dict[int, int], Dict[int, List[int]]]:
    """A verbatim artifact (verify "off") keeps every statement whole, one part each, and a trace
    of it records the plain split's sub-expressions: each clean one joins the statement part of
    the traced file whose source range holds it, the innermost when ranges nest ->
    ``(part -> its own sub_id, part -> every sub_id it holds, in id order)``. A statement's own
    value is its outermost recorded sub-expression, the last of several, so ``float a = x * y;``
    shows ``a``; with nothing recorded, its outermost one."""
    files = artifact.get("files") or []
    want = trace.get("source_file") or ((files[0] or {}).get("path") if files else None)
    spans = {i: _span(p, True) for i, p in enumerate(artifact.get("parts") or [])
             if isinstance(p, dict) and None not in _span(p, True)[0]
             and (not want or not p.get("file") or p.get("file") == want)}
    # by start, the widest first at one start, so a scan back from a sub-expression's start meets
    # the innermost statement holding it first; `reach` (the furthest end so far) ends the scan
    order = sorted(spans, key=lambda i: (spans[i][0], tuple(-v for v in spans[i][1])))
    starts = [spans[i][0] for i in order]
    reach = list(itertools.accumulate((spans[i][1] for i in order), max))
    held: Dict[int, List[int]] = defaultdict(list)
    sub_span = {}
    for s in trace.get("subexprs") or []:
        if s.get("probe") or s.get("id") is None or None in _span(s, False)[0]:
            continue
        sp = _span(s, False)
        k = bisect.bisect_right(starts, sp[0]) - 1
        while k >= 0 and reach[k] >= sp[1]:
            if _holds(spans[order[k]], sp):
                held[order[k]].append(s["id"])
                sub_span[s["id"]] = sp
                break
            k -= 1
    recorded = {r.get("sub_id") for r in trace.get("records") or []}
    own: Dict[int, int] = {}
    for i, sids in held.items():
        pool = [s for s in sids if s in recorded] or sids
        outermost = [s for s in pool if not any(
            o != s and sub_span[o] != sub_span[s] and _holds(sub_span[o], sub_span[s]) for o in pool)]
        own[i] = max(outermost)
    return own, dict(held)


def join_trace_parts(artifact: dict, trace: dict) -> Tuple[Dict[int, int], List[str]]:
    """Artifact part -> trace sub_id by content (op, text, line), unique-only; equal-count
    collision groups join in program order, labelled ``occurrence``. Instrument-only ``probe``
    subexprs are excluded first, or they would skew that pairing. A trace of the other build
    mode joins nothing (:func:`mode_switch`). A verbatim artifact joins a trace of it by
    statement (:func:`statement_join`), and a trace from before traces said their mode, which
    kept its statements whole, exactly (:func:`exact_join`)."""
    notes: List[str] = []
    why = mode_switch(artifact, trace)
    if why:
        return {}, [why]
    parts = artifact.get("parts") or []
    if verbatim_build(artifact):
        if not trace.get("verbatim"):
            return exact_join(parts, trace), ["exact join: a trace from before traces said their "
                                              "build mode, which kept every statement whole"]
        own, held = statement_join(artifact, trace)
        n = sum(len(v) for v in held.values())
        return own, (["statement join: %d sub-expression(s) inside %d statement(s) of a verbatim "
                      "build" % (n, len(held))] if own else [])
    subs = [s for s in (trace.get("subexprs") or []) if not s.get("probe")]
    if len(artifact.get("files") or []) > 1:
        notes.append("multi-file artifact: trace join ignores part.file "
                     "(traces are single-file)")

    def pkey(p):
        # original-source line, operator token and role bits separate same-text parts on one
        # line (a ?: guard from its moves, a declaration from an assignment)
        return (p.get("op") or "", _proles(p), p.get("text"),
                p.get("start_line") if p.get("start_line") is not None
                else _pline(p))

    def skey(s):
        return (s.get("op") or "", _proles(s), s.get("text"), s.get("line"))

    ki: Dict[Any, List[int]] = defaultdict(list)
    kj: Dict[Any, List[int]] = defaultdict(list)
    for i, p in enumerate(parts):
        ki[pkey(p)].append(i)
    for s in subs:
        kj[skey(s)].append(s["id"])
    p2s: Dict[int, int] = {}
    for k, li in ki.items():
        lj = kj.get(k, [])
        if len(li) == 1 and len(lj) == 1:
            p2s[li[0]] = lj[0]
        elif li and lj and len(li) == len(lj):
            for i, j in zip(li, lj):
                p2s[i] = j
            notes.append("occurrence-order trace join for %d parts with key %r"
                         % (len(li), k))
    return p2s, notes


def _part_value_table(trace: dict, sub_id: int) -> Dict[tuple, Any]:
    """(tid, iter, occurrence) -> (value, recorded type) for one sub-expression. The occurrence
    (trace._occ_index's cumcount) keeps a second firing from overwriting the first, so a
    multiplicity difference is a domain-mismatch, not `confirmed`."""
    tab: Dict[tuple, Any] = {}
    occ: Dict[tuple, int] = {}
    for r in trace.get("records") or []:
        if r.get("sub_id") == sub_id:
            key = (r.get("tid"), r.get("iter", 0))
            o = occ.get(key, 0)
            occ[key] = o + 1
            tab[(key[0], key[1], o)] = (r.get("value"), r.get("type"))
    return tab


def _same_cell(x: tuple, y: tuple, encodings: Optional[Tuple[int, int]] = None) -> bool:
    """One value by trace.same_value: equal bits and kind and one type where both record one, so an i32 1 never
    confirms a u32 1, and a pointer by its space's rule (``encodings``: the two captures' value encodings, the
    current one when unnamed)."""
    from .trace import VALUE_ENCODING, same_value
    return same_value({"value": x[0], "type": x[1]}, {"value": y[0], "type": y[1]},
                      encodings or (VALUE_ENCODING, VALUE_ENCODING))


def _value_verdict(ta: Dict[tuple, Any], tb: Dict[tuple, Any],
                   a_complete: bool = True, b_complete: bool = True,
                   same_inputs: bool = True, encodings: Optional[Tuple[int, int]] = None
                   ) -> Tuple[Optional[str], int, int, int]:
    """Bitwise verdict -> ``(verdict, compared, a_only, b_only)``, in priority order:

    * ``inputs-differ``: different inputs, values say nothing;
    * ``diverged``: a shared cell differs;
    * ``domain-mismatch``: shared cells agree but domains differ (equality over a subset is not
      confirmation); a one-sided cell counts only when the other capture kept every firing;
    * ``partial``: agreement, but a capture dropped firings;
    * ``confirmed``: identical domains, bitwise equal, both complete;
    * None: a side has no data, or every shared cell was set aside (an older capture's raw word, trace.comparable)."""
    if not ta or not tb:
        return None, 0, len(set(ta) - set(tb)), len(set(tb) - set(ta))
    from .trace import VALUE_ENCODING, comparable
    sa, sb = set(ta), set(tb)
    a_only = len(sa - sb)
    b_only = len(sb - sa)
    # a cell an older capture held as one raw word is set aside, as the diff does
    encodings = encodings or (VALUE_ENCODING, VALUE_ENCODING)
    common = [k for k in sa & sb if comparable({"type": ta[k][1]}, {"type": tb[k][1]}, encodings)]
    compared = len(common)
    if sa & sb and not common:
        return None, 0, a_only, b_only
    if not same_inputs:
        return "inputs-differ", compared, a_only, b_only
    if any(not _same_cell(ta[k], tb[k], encodings) for k in common):
        return "diverged", compared, a_only, b_only
    if (a_only and b_complete) or (b_only and a_complete):
        return "domain-mismatch", compared, a_only, b_only
    if not (a_complete and b_complete):
        return "partial", compared, a_only, b_only
    return "confirmed", compared, a_only, b_only


def _value_join_view(art: dict) -> dict:
    """What the value layer's trace join reads of ``art``: its parts and build mode, and a
    verbatim build's files, whose main file its statement join keeps to. A line-split build's
    files stay out, as they always did here, so its content join adds no multi-file note."""
    return {"parts": art.get("parts") or [],
            **({"verbatim": True, "files": art.get("files") or []} if verbatim_build(art) else {})}


def _apply_value_layer(pm: dict, art_a: dict, art_b: dict, trace_a, trace_b,
                       notes: List[str]
                       ) -> Tuple[Dict[Tuple[int, int], str], dict]:
    """Annotate part pairs with value verdicts and promote an ambiguous occurrence group to tier
    ``value`` when exactly one bijection is bit-consistent. Partial captures confirm and promote
    nothing; different inputs compare nothing. Returns (verdicts, {"same", "note"})."""
    from .trace import input_identity, partial_reasons, value_encoding
    p2s_a, na = join_trace_parts(_value_join_view(art_a), trace_a)
    p2s_b, nb = join_trace_parts(_value_join_view(art_b), trace_b)
    notes.extend("A-trace: " + s for s in na)
    notes.extend("B-trace: " + s for s in nb)
    same_in, in_note = input_identity(trace_a, trace_b)
    if not same_in:
        notes.append("the traces ran on different inputs (%s): no value is "
                     "compared, so no pair is confirmed from them" % in_note)
    elif (trace_a.get("input_model") is None
          and trace_b.get("input_model") is None):
        notes.append("value layer: neither trace records an input "
                     "fingerprint (%s)" % in_note)
    elif (trace_a["input_model"] or {}).get("sha256") != \
            (trace_b["input_model"] or {}).get("sha256"):
        notes.append("value layer: %s" % in_note)
    # a pointer against a raw word reads by the two captures' value encodings (trace.same_value)
    encodings = (value_encoding(trace_a), value_encoding(trace_b))
    lost_a, lost_b = partial_reasons(trace_a), partial_reasons(trace_b)
    for side, lost in (("A", lost_a), ("B", lost_b)):
        if lost:
            notes.append("%s-trace is partial (%s): its values cover the "
                         "kept records only, so no pair is confirmed from it"
                         % (side, "; ".join(lost)))
    vt_a: Dict[int, Dict[tuple, Any]] = {}
    vt_b: Dict[int, Dict[tuple, Any]] = {}

    def va(i):
        if i not in vt_a:
            vt_a[i] = _part_value_table(trace_a, p2s_a[i]) if i in p2s_a else {}
        return vt_a[i]

    def vb(j):
        if j not in vt_b:
            vt_b[j] = _part_value_table(trace_b, p2s_b[j]) if j in p2s_b else {}
        return vt_b[j]

    verdicts: Dict[Tuple[int, int], str] = {}
    for pr in pm["pairs"]:
        v, ncmp, a_only, b_only = _value_verdict(va(pr["a"]), vb(pr["b"]),
                                                 not lost_a, not lost_b,
                                                 same_in, encodings)
        if v is not None:
            pr["value"] = v
            pr["value_compared"] = ncmp
            if a_only or b_only:
                pr["value_domain"] = {"a_only": a_only, "b_only": b_only}
            verdicts[(pr["a"], pr["b"])] = v
    for grp in pm["ambiguous"]:
        la, lb = grp["a"], grp["b"]
        if not (2 <= len(la) <= 4 and len(la) == len(lb)):
            continue
        tabs_a = [va(i) for i in la]
        tabs_b = [vb(j) for j in lb]
        if any(not t for t in tabs_a + tabs_b):
            grp["value_check"] = "no_data"
            continue
        if not same_in:
            grp["value_check"] = "inputs-differ"
            continue
        if lost_a or lost_b:
            grp["value_check"] = "partial"
            continue
        valid = []
        for perm in itertools.permutations(range(len(lb))):
            ok = True
            for x, y in enumerate(perm):
                v, ncmp, _ao, _bo = _value_verdict(tabs_a[x], tabs_b[y], encodings=encodings)
                if v != "confirmed" or ncmp == 0:
                    ok = False
                    break
            if ok:
                valid.append(perm)
        grp["value_check"] = {"bijections_valid": len(valid)}
        if len(valid) == 1:
            perm = valid[0]
            for pr in pm["pairs"]:
                if pr["tier"] == "occurrence" and pr["a"] in la:
                    x = la.index(pr["a"])
                    newb = lb[perm[x]]
                    pr["b"] = newb           # re-point to the verified partner
                    pm["a2b"][pr["a"]] = newb
                    pr["tier"] = "value"
                    pr["value"] = "confirmed"
                    _, pr["value_compared"], _, _ = _value_verdict(
                        tabs_a[x], tabs_b[perm[x]], encodings=encodings)
                    verdicts[(pr["a"], newb)] = "confirmed"
            pm["b2a"] = {v: k for k, v in pm["a2b"].items()}
            grp["paired"] = "value"
    return verdicts, {"same": same_in, "note": in_note}


def _pair_functions(fa: Dict[str, dict], fb: Dict[str, dict],
                    notes: List[str]) -> List[Tuple[str, str]]:
    pairs = [(n, n) for n in fa if n in fb]
    ra = [n for n in fa if n not in fb]
    rb = [n for n in fb if n not in fa]
    if len(ra) == 1 and len(rb) == 1:
        pairs.append((ra[0], rb[0]))
        notes.append("function pair by sole-remainder: %s <-> %s" % (ra[0], rb[0]))
    else:
        for n in ra:
            notes.append("function unmatched in A: %s" % n)
        for n in rb:
            notes.append("function unmatched in B: %s" % n)
    return pairs


def _strip_blocks(cfg: dict) -> dict:
    return {"blocks": [{k: v for k, v in b.items() if not k.startswith("_")}
                       for b in cfg["blocks"]],
            "edges": cfg["edges"], "method": cfg["method"]}


METHOD = {
    "parts": "content-identity cascade: " +
             " -> ".join(t for t, _ in _PART_TIERS) +
             " -> occurrence (order-paired, value-verifiable)",
    "blocks": "exact normalized signature -> similarity (0.45*part-set "
              "Jaccard + 0.35*opcode-sequence ratio + 0.1*terminator + "
              "0.1*position; parts-free blocks: 0.8*opcode ratio) greedy "
              ">= %.2f -> leftover attachment as 1-N/N-1 (unrolling)"
              % BLOCK_THRESHOLD,
    "insns": "within matched block groups: exact (norm+part) -> sass "
             "(norm, part evidence one-sided) -> anchored (opcode+part, "
             "operand drift; 1-vs-k expands to 1-N with occurrence-order "
             "iter tags) -> opcode (weak, labeled); then a global 'moved' "
             "pass on (norm+part) keys unique on both sides",
    "iter_tags": "iteration tags are OCCURRENCE (address) order within the "
                 "matched group; the scheduler may interleave unrolled "
                 "iterations",
    "values": "optional traces join parts by content (op,text,line); "
              "verdicts compare values (bits and recorded type, as "
              "trace.same_value) per (tid,iter,occurrence) — the "
              "occurrence ordinal (cumcount within tid,sub,iter, as diff_traces) "
              "so a repeated firing is a distinct cell, not a last-write overwrite: "
              "'confirmed' requires identical record domains AND equal values "
              "of two complete captures, "
              "asymmetric domains (a silenced-lane control-flow change OR a "
              "firing-count difference) yield 'domain-mismatch' (counts in "
              "value_domain), and 'diverged' wins on any shared-cell mismatch; "
              "agreement where a capture dropped firings is 'partial', and a "
              "cell a complete capture never made is still a domain-mismatch; "
              "two traces of different inputs (trace.input_identity, the "
              "value wave's rule) compare nothing: every pair with data is "
              "'inputs-differ'; "
              "ambiguous occurrence groups promote to tier 'value' only when "
              "exactly one bijection is bit-consistent over complete captures "
              "of one input",
}


def match_artifacts(a: dict, b: dict, trace_a: Optional[dict] = None,
                    trace_b: Optional[dict] = None, rows: str = "split") -> dict:
    """Align two artifacts -> per-function ``block_pairs``, ``insn_pairs``, ``unmatched`` and a
    top-level aggregate tagged ``fn``. ``rows``: ``split`` or ``orig``. ``inputs`` says whether
    the traces ran on one input (None without a value layer)."""
    notes: List[str] = []
    pm = align_parts(a, b, notes)
    verdicts: Dict[Tuple[int, int], str] = {}
    inputs: Optional[dict] = None
    if trace_a is not None and trace_b is not None:
        verdicts, inputs = _apply_value_layer(pm, a, b, trace_a,
                                              trace_b, notes)
    elif (trace_a is None) != (trace_b is None):
        notes.append("value layer skipped: need BOTH traces")

    key = "%s_insns" % rows
    fa = a.get("functions") or {}
    fb = b.get("functions") or {}
    fn_pairs = _pair_functions(fa, fb, notes)
    a2b, b2a = pm["a2b"], pm["b2a"]

    functions: List[dict] = []
    agg_blocks: List[dict] = []
    agg_insns: List[dict] = []
    agg_un = {"a": [], "b": []}
    for fna, fnb in fn_pairs:
        cfa = _build_cfg(fa[fna].get(key) or [])
        cfb = _build_cfg(fb[fnb].get(key) or [])
        for blk in cfa["blocks"]:
            for i in blk["_insns"]:
                i.cpart = _common_part(i, "a", a2b, b2a)
        for blk in cfb["blocks"]:
            for i in blk["_insns"]:
                i.cpart = _common_part(i, "b", a2b, b2a)
        groups, un_ba, un_bb = _match_blocks(cfa, cfb)
        insn_pairs: List[dict] = []
        rest_a: List[_Insn] = []
        rest_b: List[_Insn] = []
        for g in groups:
            ia = [i for x in g["a"] for i in cfa["blocks"][x]["_insns"]]
            ib = [j for y in g["b"] for j in cfb["blocks"][y]["_insns"]]
            got, la, lb = _match_insns_in_group(ia, ib)
            insn_pairs.extend(got)
            rest_a.extend(la)
            rest_b.extend(lb)
        for x in un_ba:
            rest_a.extend(cfa["blocks"][x]["_insns"])
        for y in un_bb:
            rest_b.extend(cfb["blocks"][y]["_insns"])
        # (norm, cpart) unique across all leftovers: hoisted or sunk across blocks
        moved: List[dict] = []
        rest_a, rest_b = _pair_key(rest_a, rest_b,
                                   lambda i: (i.norm, i.cpart), "moved",
                                   moved, False)
        moved = [m for m in moved if "occ" not in m]  # unique-only claim
        insn_pairs.extend(moved)
        _retag_iters(insn_pairs)
        matched_a = {p["a"] for p in insn_pairs}
        matched_b = {p["b"] for p in insn_pairs}
        by_idx_a = {i.idx: i for blk in cfa["blocks"] for i in blk["_insns"]}
        by_idx_b = {j.idx: j for blk in cfb["blocks"] for j in blk["_insns"]}
        edited_slots = {(p["a"], p["b"]) for p in pm["pairs"]
                        if p["tier"] == "edited-slot"}
        for p in insn_pairs:
            pa = by_idx_a[p["a"]].part
            pb_ = by_idx_b[p["b"]].part
            if pa is not None and a2b.get(pa) == pb_:
                if (pa, pb_) in edited_slots:
                    p["part_edited"] = True
                v = verdicts.get((pa, pb_))
                if v:
                    p["value"] = v
        un_a = sorted(i.idx for blk in cfa["blocks"] for i in blk["_insns"]
                      if i.idx not in matched_a)
        un_b = sorted(j.idx for blk in cfb["blocks"] for j in blk["_insns"]
                      if j.idx not in matched_b)
        insn_pairs.sort(key=lambda p: (p["a"], p["b"]))
        tiers = Counter(p["tier"] for p in insn_pairs)
        na = len(by_idx_a)
        nb = len(by_idx_b)
        stats = {"a_insns": na, "b_insns": nb,
                 "matched_a": len(matched_a), "matched_b": len(matched_b),
                 "pct_a": round(100.0 * len(matched_a) / na, 2) if na else None,
                 "pct_b": round(100.0 * len(matched_b) / nb, 2) if nb else None,
                 "tiers": dict(tiers),
                 "unmatched_a": len(un_a), "unmatched_b": len(un_b)}
        fun = {"a": fna, "b": fnb,
               "cfg_a": _strip_blocks(cfa), "cfg_b": _strip_blocks(cfb),
               "block_pairs": [{k: v for k, v in g.items()} for g in groups],
               "unmatched_blocks": {"a": un_ba, "b": un_bb},
               "insn_pairs": insn_pairs,
               "unmatched": {"a": un_a, "b": un_b},
               "stats": stats}
        functions.append(fun)
        for g in groups:
            agg_blocks.append(dict(g, fn=(fna, fnb)))
        for p in insn_pairs:
            agg_insns.append(dict(p, fn=(fna, fnb)))
        agg_un["a"].extend((fna, i) for i in un_a)
        agg_un["b"].extend((fnb, j) for j in un_b)

    return {
        "schema": SCHEMA,
        "a": {"kernel": a.get("kernel"), "arch": a.get("arch"),
              "ptxas_opt": a.get("ptxas_opt")},
        "b": {"kernel": b.get("kernel"), "arch": b.get("arch"),
              "ptxas_opt": b.get("ptxas_opt")},
        "method": METHOD,
        "part_map": {"pairs": pm["pairs"],
                     "unmatched_a": pm["unmatched_a"],
                     "unmatched_b": pm["unmatched_b"],
                     "ambiguous": pm["ambiguous"]},
        "functions": functions,
        "block_pairs": agg_blocks,
        "insn_pairs": agg_insns,
        "unmatched": agg_un,
        "inputs": inputs,
        "notes": notes,
    }
