"""A scheduler refusal mapped onto the author's ``__sass__`` blocks.

KernelBox records the scheduler's refusal (``facts["sched_refusal"]``) in 0-based rows of the edited
kernel. The inserted rows are each instance's bind rows in region order, carrying the author's line and
span; a compiler row is named by its pre-patch listing row and its side of the blocks. Records merge into
one entry per dependency: the engine repeats a pair per tier and as unnamed twins (``raw_or_dep``, loop
forms, ``repair_budget``, and guard/contract beside a named RAW). Only ``span`` rows are called
"your span": ``explicit`` also holds pins the author never wrote. Any disagreement between the fact and the
snapshot maps nothing, and the refusal keeps its words.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from rsi_core.sched_records import dependency_rows

from . import arrays as _arrays

# the engine's fixed-latency spacing floors (sched_explain reads this tuple too)
FLOOR_RULES = ("raw", "war", "waw", "raw_or_dep", "raw-loop", "war-loop",
               "waw-loop", "loop_carried", "repair_budget")
# floor rules that name no register: twins of a named one
_UNNAMED = ("raw_or_dep", "loop_carried", "repair_budget")
# RAW laws that name their register (the guard law D166, NVIDIA's contract guard): beside a named RAW floor
# on the same pair and register they are a second reading of it
_REG_TWINS = ("guard", "contract")
# every record that only says two rows issue too close together: what a forced build ships past with the
# author's spans as written (docs/INLINE_SASS.md §20)
SPACING_RULES = FLOOR_RULES + _REG_TWINS
# the most rows a dependency's ``window`` lists. A pair further apart lists none and gives their count,
# because the list is for reference only (no product code reads it) and 64 rows show most floors' whole
# spacing (6,220 records on a 12,776-row kernel made a 392 MB refusal, nearly all of it these lists)
WINDOW_ROWS = 64

_GUARD_RE = re.compile(r"^@!?U?P\w+\s+")
# bind.py's glue-row notes that name a binder, an inout entry copy's (``prefix copy (w)``) and a replayed
# input load's (``input constant load (y)``): contract §13 attributes the row to that binder's line
# (_line_of here, patch._rows_of)
GLUE_NOTE_RE = re.compile(r"^(?:prefix copy|input constant load) \((?P<binder>.+)\)$")


def is_vreg(name: str) -> bool:
    """Is ``name`` a V register of any class vsass declares (the classes syntax.py tokenizes), or a named predicate,
    as the author spells it (``V1``, ``Q1.y``, ``D_address``, ``VPdone``), not a binder? A numbered predicate reads
    as it did before names."""
    from .. import vsass
    name = str(name)
    return (vsass.USER_VREG_RE.fullmatch(name)
            or re.fullmatch(r"(?:%s)%s" % (vsass.VPRED_ALT, vsass.REG_NAME), name)) is not None


def _clean(text: Any) -> str:
    return str(text or "").strip().rstrip(";").strip()


def _root(text: Any) -> str:
    t = _GUARD_RE.sub("", _clean(text))
    head = t.split(None, 1)[0] if t else ""
    return head.split(".", 1)[0]


def _row_attr(row: Any, name: str) -> Any:
    return getattr(row, name, None) if hasattr(row, "text") else row.get(name)


def block_anchor_line(tags: Dict[str, Any]) -> Optional[int]:
    """The marked line a bind row that is no binder's takes: the brace line, or the block's first line
    when a multi-line header writes a binder on the brace line, since that binder's glue then fills the
    brace line's split images (the first line's first image holds the block's '{' alone)."""
    brace = tags.get("brace_line") or tags.get("line")
    if tags.get("line") and brace != tags["line"] and brace in (tags.get("binders") or {}).values():
        return tags["line"]
    return brace


def _line_of(row: Any, tags: Optional[Dict[str, Any]]) -> Optional[int]:
    """The author's line of one bind row: its own ``source_line``, else (a glue row) its binder's line,
    else the block's anchor (block_anchor_line): the marked line ``patch._rows_of`` starts from, before it
    sends a binder row with no image of its own on a shared line to the anchor."""
    line = _row_attr(row, "source_line")
    if line is None and tags:
        m = GLUE_NOTE_RE.match(str(_row_attr(row, "note") or ""))
        if m:
            line = (tags.get("binders") or {}).get(_arrays.array_of(m.group("binder")))
        if line is None:
            line = block_anchor_line(tags)
    return None if line is None else int(line)


def block_rows(fn: str, instances: List[Any], binds: Dict[Tuple[str, int, int], Any],
               origins: List[str], texts: List[str],
               tags: Optional[Dict[int, Dict[str, Any]]] = None,
               moved: Optional[Dict[Tuple[str, int, int], List[str]]] = None
               ) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    """``(rows, blocks)`` for one edited kernel. ``rows`` maps each inserted row to its block, instance,
    line, file, span and glue flags; the zip with the bind rows is checked on the opcode root, and any
    disagreement maps nothing (a wrong line is worse than none). ``blocks`` gives each instance's row range
    and bind mapping. ``moved``: (function, block, instance) -> the texts of ptxas rows the patch moved to the
    front of that instance's rows (bracket.hoist_plan): new rows too, which are stepped over and map to no
    block."""
    from .. import vsass
    tags = tags or {}
    new_rows = [i for i, o in enumerate(origins) if o == "new"]
    seq: List[Tuple[Any, int, Any]] = []
    for inst in sorted(instances, key=lambda x: x.region[0]):
        b = binds.get((fn, inst.block_id, inst.index))
        if b is None:
            return {}, []
        rows = b.rows if hasattr(b, "rows") else b.get("rows", [])
        seq.extend((inst, None, t) for t in (moved or {}).get((fn, inst.block_id, inst.index), ()))
        seq.extend((inst, k, r) for k, r in enumerate(rows))
    if not seq or len(seq) != len(new_rows) or len(texts) != len(origins):
        return {}, []
    out: Dict[int, Dict[str, Any]] = {}
    spans: Dict[Tuple[int, int], List[int]] = {}
    for i, (inst, k, r) in zip(new_rows, seq):
        if k is None:
            if _root(r) != _root(texts[i]):
                return {}, []
            continue
        if _root(_row_attr(r, "text")) != _root(texts[i]):
            return {}, []
        t = tags.get(inst.block_id) or {}
        out[i] = {"block": inst.block_id, "instance": inst.index, "k": k,
                  "line": _line_of(r, t), "file": t.get("file"),
                  # an S- span pins the scoreboards only: the row's stall, so any spacing it times, is the scheduler's
                  "span": _row_attr(r, "control") is not None and not _row_attr(r, "sb_only"),
                  "glue": _row_attr(r, "source_line") is None,
                  "note": _row_attr(r, "note")}
        spans.setdefault((inst.block_id, inst.index), []).append(i)
    blocks = []
    for inst in sorted(instances, key=lambda x: x.region[0]):
        rows_i = spans.get((inst.block_id, inst.index)) or []
        b = binds[(fn, inst.block_id, inst.index)]
        # a BindResult's keys are flat tokens, spelled here as the author writes them; a report's are spelled already
        mapping = ({vsass.show(str(n)): v for n, v in (b.mapping or {}).items()} if hasattr(b, "mapping")
                   else b.get("mapping", {}))
        blocks.append({"block": inst.block_id, "instance": inst.index,
                       "function": fn,
                       "file": (tags.get(inst.block_id) or {}).get("file"),
                       "rows": [rows_i[0], rows_i[-1]] if rows_i else None,
                       "mapping": {str(n): str(v) for n, v in (mapping or {}).items()}})
    return out, blocks


def reg_names(reg: Optional[str], blocks: List[Dict[str, Any]],
              block_ids: List[Tuple[int, int]]) -> List[str]:
    """V registers then binders bound to physical ``reg`` in the named instances, each once (several when
    a unit was released and reused)."""
    if not reg:
        return []
    names: List[str] = []
    for b in blocks:
        if (b["block"], b["instance"]) not in block_ids:
            continue
        for n, regs in (b.get("mapping") or {}).items():
            if reg in [x.strip() for x in str(regs).split(",")] and n not in names:
                names.append(n)
    vregs = [n for n in names if is_vreg(n)]
    return vregs + [n for n in names if n not in vregs]


def _origin_row(origin: Any) -> Optional[int]:
    try:
        return int(str(origin), 16) // 16
    except (TypeError, ValueError):
        return None


def _endpoint(row: int, texts: List[str], stalls: List[int], origins: List[str],
              rows: Dict[int, Dict[str, Any]],
              blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
    ep: Dict[str, Any] = {"row": int(row)}
    if 0 <= row < len(texts):
        ep["sass"] = _clean(texts[row])
        ep["stall"] = int(stalls[row])
    info = rows.get(row)
    if info is not None:
        ep.update({"in_block": True, "block": info["block"],
                   "instance": info["instance"], "line": info["line"],
                   "file": info["file"], "span": info["span"],
                   "glue": info["glue"]})
        if info.get("note"):
            ep["note"] = info["note"]
        return ep
    ep.update({"in_block": False, "span": False})
    # a compiler row: its pre-patch listing row and its side of the author's blocks
    if 0 <= row < len(origins):
        base = _origin_row(origins[row])
        if base is not None:
            ep["base_row"] = base
    firsts = [b["rows"][0] for b in blocks if b.get("rows")]
    lasts = [b["rows"][1] for b in blocks if b.get("rows")]
    # a record that names no row stores -1, which sits on no side of a block
    if firsts and row >= 0:
        if row < min(firsts):
            ep["side"] = "before"
        elif row > max(lasts):
            ep["side"] = "after"
        else:
            ep["side"] = "between"
    return ep


# the floor rules whose finding rests on the pair's rows alone: a straight-line spacing below a fixed latency.
# Loop forms and repair_budget read rows around the loop or the repair's ladder, and the guard and contract
# laws an issue gap that a yield before the pair can change, so a pair with any of them is never proven.
_OWN_RULES = {"raw", "war", "waw", "raw_or_dep"}
# rows that leave the straight line between a producer and its consumer (verify_schedule.ISSUE_FLOOR_BREAKS and RTT)
_TRANSFER_RE = re.compile(r"^(?:BRA|BRXU?|JMP|JMXU?|CALL|RET|RTT|EXIT|BPT|BREAK|BSYNC|WARPSYNC|KILL|ENDCOLLECTIVE|"
                          r"NANOSLEEP)\b")


def _guard(text: Any) -> Optional[str]:
    """A row's guard predicate (``P0``, ``!UP5``), or None for none or an always-true ``@PT`` / ``@UPT``."""
    m = _GUARD_RE.match(_clean(text))
    g = m.group(0).strip()[1:] if m else None
    return None if g in (None, "PT", "UPT") else g


def own_pairs(fn: str, origins: List[str], texts: List[str], rows: Dict[int, Dict[str, Any]],
              shipped_of: Callable[[], Optional[Tuple[List[int], List[str], List[int]]]],
              control_of: Callable[[int], Dict[str, int]]) -> Callable[[Dict[str, Any], int, int], Optional[str]]:
    """The test that a floor pair of an exact build's audit is the compiled kernel's own, as a function
    of a dependency entry and its two rows that gives the pair's key (``"<function>:<p>:<c>"``) or None.

    The pair is the compiled kernel's own when its two rows and every row between them ship in no block, at
    consecutive pre-patch rows, as the base kernel's own 128-bit words (text, stall, yield, barriers and waits
    alike), with no control transfer between producer and consumer, and the finding's spacing is the sum of their
    stalls. No row of it may be guarded, except a consumer guarded by the register its raw producer writes:
    whether two guarded rows run together rests on predicates set before the producer, which an edit there can
    change (sass_sched/vouch.py's prefix evidence). The audit's floor for such a pair reads only those rows, so the
    base kernel holds the same pair at the same words and spacing: neither the edit nor our scheduler made it.
    ``shipped_of``: read once, on the first pair that passes the cheap checks, ``(applied words, applied origins,
    base words by pre-patch row)``, or None; the applied origins must number rows as the pre-fill snapshot does.
    Anything that fails marks nothing."""
    got: List[Any] = []

    def shipped():
        if not got:
            try:
                got.append(shipped_of())
            except Exception:
                got.append(None)
        return got[0]

    def proven(e: Dict[str, Any], p: int, c: int) -> bool:
        if not e["rules"] or not set(e["rules"]) <= _OWN_RULES or e["pinned"] is None:
            return False
        if not 0 <= p < c < len(origins):
            return False
        first = _origin_row(origins[p])
        if first is None or any(k in rows or _origin_row(origins[k]) != first + (k - p) for k in range(p, c + 1)):
            return False
        if any(_TRANSFER_RE.match(_GUARD_RE.sub("", _clean(texts[k]))) for k in range(p, c)):
            return False
        if any(_guard(texts[k]) for k in range(p, c)):
            return False
        g = _guard(texts[c])
        if g is not None and not (e["rule"] == "raw" and g.lstrip("!") == e["reg"]):
            return False
        s = shipped()
        if s is None:
            return False
        words, shipped_origins, base = s
        if not (len(origins) == len(shipped_origins) == len(words) and first + (c - p) < len(base)):
            return False
        if any(shipped_origins[k] != origins[k] or words[k] != base[first + (k - p)] for k in range(p, c + 1)):
            return False
        return sum(int(control_of(words[k]).get("stall", 0)) for k in range(p, c)) == int(e["pinned"])

    def key(e: Dict[str, Any], p: int, c: int) -> Optional[str]:
        try:
            return f"{fn}:{p}:{c}" if proven(e, p, c) else None
        except Exception:
            return None
    return key


def _base(rule: str) -> str:
    return rule[:-len("-loop")] if rule.endswith("-loop") else rule


def _short(e: Dict[str, Any]) -> int:
    f, a = e.get("need"), e.get("pinned")
    return (f - a) if f is not None and a is not None else -1


def dependencies(fact: Dict[str, Any], texts: List[str], stalls: List[int],
                 rows: Dict[int, Dict[str, Any]], blocks: List[Dict[str, Any]],
                 origins: Optional[List[str]] = None,
                 own: Optional[Callable[[Dict[str, Any], int, int], Optional[str]]] = None
                 ) -> List[Dict[str, Any]]:
    """One entry per dependency from the KernelBox ``sched_refusal`` fact. ``own``: an exact build's audit
    only, own_pairs' test, whose key an entry carries as ``compiled_own``.

    Floor records key on ``(base rule, producer, consumer, register)``; a record naming no register merges
    into a named one on its pair (same floor first), and a guard or contract record into the named ``raw``
    entry of its pair and register; alone, either is its own entry. Entries keep the largest shortfall and
    the union of tiers. A ``scoreboard`` record stores (consumer, producer) and is put in execution order.
    ``window`` lists the rows whose stalls set a floor pair's linear spacing (the producer's row up to the
    consumer's), for reference only; past WINDOW_ROWS rows it is empty and ``window_rows`` gives c - p,
    the number of rows it would have listed."""
    origins = origins or []
    recs = []
    for rec in fact.get("infeasibilities") or []:
        rule = str(rec.get("rule") or "")
        i, j = int(rec.get("i", -1)), int(rec.get("j", -1))
        prod, cons = dependency_rows(rule, i, j, rec.get("walk_rule"), rec.get("note"))
        recs.append((rule, prod, cons, rec))
    entries: List[Dict[str, Any]] = []
    by_key: Dict[Tuple, Dict[str, Any]] = {}

    def _new(rule, p, c):
        e = {"rule": rule, "rules": [], "producer_row": p, "consumer_row": c,
             "reg": None, "need": None, "pinned": None, "note": "",
             "tiers": [], "texts": []}
        entries.append(e)
        return e

    def _absorb(e, rule, rec):
        if rule not in e["rules"]:
            e["rules"].append(rule)
        fl, ach = rec.get("floor"), rec.get("achieved")
        cand = {"need": fl, "pinned": ach}
        if fl is not None and (e["need"] is None or _short(cand) > _short(e)):
            e["need"] = int(fl)
            e["pinned"] = None if ach is None else int(ach)
        note = str(rec.get("note") or "")
        if note and (not e["note"] or rule not in _UNNAMED + _REG_TWINS):
            e["note"] = note
        for t in rec.get("tiers") or []:
            if t not in e["tiers"]:
                e["tiers"].append(t)
        if rec.get("text") and rec["text"] not in e["texts"]:
            e["texts"].append(rec["text"])
        e.setdefault("owners", set()).add(rec.get("owner"))

    def _unnamed(rule, rec):
        return rule in _UNNAMED or (rule in FLOOR_RULES and not rec.get("reg"))

    def _reg_twin_of(rule, p, c, rec):
        if rule not in _REG_TWINS or not rec.get("reg"):
            return None
        return next((e for e in entries if e["rule"] == "raw" and e["reg"] == rec["reg"]
                     and (e["producer_row"], e["consumer_row"]) == (p, c)), None)

    # named floor and non-floor records first, then guard/contract (which may twin a floor record)
    for rule, p, c, rec in recs:
        if _unnamed(rule, rec) or rule in _REG_TWINS:
            continue
        if rule in FLOOR_RULES:
            key = ("floor", _base(rule), p, c, rec.get("reg"))
        else:
            key = (rule, p, c, str(rec.get("note") or ""), rec.get("walk_rule"))
        e = by_key.get(key)
        if e is None:
            e = by_key[key] = _new(_base(rule) if rule in FLOOR_RULES else rule, p, c)
            e["reg"] = rec.get("reg") or None
            if rule == "scoreboard" and rec.get("walk_rule"):
                e["walk_rule"] = rec["walk_rule"]
        _absorb(e, rule, rec)
    for rule, p, c, rec in recs:
        if rule not in _REG_TWINS or _unnamed(rule, rec):
            continue
        e = _reg_twin_of(rule, p, c, rec)
        if e is None:
            key = (rule, p, c, str(rec.get("note") or ""))
            e = by_key.get(key)
            if e is None:
                e = by_key[key] = _new(rule, p, c)
                e["reg"] = rec.get("reg") or None
        _absorb(e, rule, rec)
    # then the unnamed twins join a named entry of their own pair: a floor first, else a guard or contract
    # record alone on that pair, which times the same two rows
    for rule, p, c, rec in recs:
        if not _unnamed(rule, rec):
            continue
        on_pair = [e for e in entries if e["reg"] and (e["producer_row"], e["consumer_row"]) == (p, c)]
        fl = rec.get("floor")
        # a guard or contract entry takes only a twin it covers, so its words never claim a larger floor
        named = ([e for e in on_pair if e["rule"] in FLOOR_RULES]
                 or [e for e in on_pair if e["rule"] in _REG_TWINS
                     and (fl is None or (e["need"] is not None and e["need"] >= fl))])
        same = [e for e in named if e["need"] == rec.get("floor")]
        target = (same or named or [None])[0]
        if target is None:
            key = ("floor-unnamed", p, c)
            target = by_key.get(key)
            if target is None:
                target = by_key[key] = _new(_base(rule), p, c)
        _absorb(target, rule, rec)
    out = []
    for e in entries:
        p, c = e.pop("producer_row"), e.pop("consumer_row")
        pe = _endpoint(p, texts, stalls, origins, rows, blocks)
        ce = _endpoint(c, texts, stalls, origins, rows, blocks)
        ids = [(x["block"], x["instance"]) for x in (pe, ce) if x.get("in_block")]
        window, cut = [], {}
        if e["rule"] in SPACING_RULES and 0 <= p < c <= len(texts) and c - p > WINDOW_ROWS:
            cut = {"window_rows": c - p}
        elif e["rule"] in SPACING_RULES and 0 <= p < c <= len(texts):
            for k in range(p, c):
                info = rows.get(k)
                window.append({"row": k, "stall": int(stalls[k]),
                               "span": bool(info and info["span"]),
                               "line": info["line"] if info else None,
                               "in_block": info is not None})
        # the mixed mode's label (kerneltools sched_audit; no other preset's record has one): a dependency
        # is "compiled" only when every record it merges is
        said = e.pop("owners", set())
        out.append({**e, "producer": pe, "consumer": ce,
                    **({"owner": "compiled" if said == {"compiled"} else "yours"} if said - {None} else {}),
                    "names": reg_names(e["reg"], blocks, ids),
                    "short": (e["need"] - e["pinned"]
                              if e["need"] is not None and e["pinned"] is not None
                              else None),
                    "window": window, **cut,
                    **({"compiled_own": k} if own is not None and (k := own(e, p, c)) else {})})
    return out


def _squash(text: Any) -> str:
    """A row's text without spacing or trailing ``;`` (the two decoders space rows differently)."""
    return re.sub(r"\s+", "", _clean(text))


def _consistent(fact: Dict[str, Any], texts: List[str]) -> bool:
    """The fact and the snapshot describe one program: same row count, and every record's quoted rows."""
    n = fact.get("n")
    if n is not None and int(n) != len(texts):
        return False
    for rec in fact.get("infeasibilities") or []:
        text = str(rec.get("text") or "")
        for m in re.finditer(r"(?:producer|consumer) \[(\d+)\]: ([^\n]*)", text):
            k = int(m.group(1))
            if not (0 <= k < len(texts)) or \
                    _squash(m.group(2)) != _squash(texts[k]):
                return False
    return True


def pick_function(fact: Dict[str, Any], workspace: Dict[str, Dict[str, Any]],
                  per_fn: Dict[str, List[Any]]) -> Optional[str]:
    """The edited kernel a fact is about: by workspace jsonl label, else by name, else the only one."""
    label = str(fact.get("label") or "")
    fn = next((f for f, ws in workspace.items() if ws.get("jsonl") and ws["jsonl"] == label), None)
    if fn is None and fact.get("kernel") in workspace:
        fn = fact["kernel"]
    if fn is None and len(per_fn) == 1:
        fn = next(iter(per_fn))
    return fn


def refusal_map(fact: Optional[Dict[str, Any]], workspace: Dict[str, Dict[str, Any]],
                per_fn: Dict[str, List[Any]], binds: Dict[Tuple[str, int, int], Any],
                line_tags: Optional[Dict[int, Dict[str, Any]]],
                prefill: Callable[[str, int], Dict[str, Any]],
                control_of: Callable[[int], Dict[str, int]],
                moved: Optional[Dict[Tuple[str, int, int], List[str]]] = None,
                proof: Optional[Callable[[Dict[str, Any]], Any]] = None) -> Optional[Dict[str, Any]]:
    """The ``detail["sched"]`` block of a scheduling refusal (or ``sched["audit"]`` of an exact build's
    floor audit), or None. Never raises: inconsistent input maps nothing. ``moved``: block_rows'.
    ``proof``: an exact build's audit only, a kernel's workspace entry -> ``(shipped words, shipped origins,
    base words)`` or None, which marks the compiled kernel's own pairs (own_pairs). It runs at most once, and
    only when a pair passes own_pairs' cheap checks; if it raises, nothing is marked and the map stands."""
    try:
        return _refusal_map(fact, workspace, per_fn, binds, line_tags, prefill, control_of, moved, proof)
    except Exception:
        return None


def _refusal_map(fact, workspace, per_fn, binds, line_tags, prefill, control_of, moved=None, proof=None):
    if not isinstance(fact, dict):
        return None
    fn = pick_function(fact, workspace, per_fn)
    ws = workspace.get(fn or "") or {}
    snap, sm = ws.get("prefill_jsonl"), ws.get("sm")
    if not snap or sm is None:
        return None
    pre = prefill(snap, int(sm))
    texts = list(pre["texts"])
    # records quote the scheduler's texts (absolute branch targets), not the display's displacements; matched
    # against the display, every branch row read as another program (D141)
    if not _consistent(fact, list(pre.get("sched_texts") or texts)):
        return None
    origins = list(pre["origins"])
    stalls = [int(control_of(h << 64).get("stall", 0)) for h in pre["his"]]
    rows, blocks = block_rows(fn, per_fn.get(fn) or [], binds, origins, texts, line_tags, moved=moved)
    own = (own_pairs(str(fn), origins, texts, rows, lambda: proof(ws), control_of)
           if proof is not None and rows else None)
    deps = dependencies(fact, texts, stalls, rows, blocks, origins, own=own)
    return {
        "function": fn, "mode": fact.get("mode"),
        "numbering": "kernel-row-0",
        "free_rows": list(fact.get("free") or []),
        "span_rows": sorted(r for r, v in rows.items() if v["span"]),
        "blocks": blocks, "deps": deps, "mapped": bool(rows),
        "tiers": list(fact.get("tiers") or []),
        # tiers that failed without a record: never clean, and they make a refusal unforceable
        "raised": list(fact.get("raised") or []),
        "unrecorded": list(fact.get("unrecorded") or []),
        "pin_violations": list(fact.get("pin_violations") or []),
    }


#: the words of KernelBox's shipped-words gate refusal (kerneltools.sassedit.plan._shipped_walk_gate), the one
#: refusal its ``sched_shipped_refusal`` fact describes
SHIPPED_REFUSAL_WORDS = "the words this apply would ship leave"


def shipped_map(fact: Optional[Dict[str, Any]], waived: Optional[List[Dict[str, Any]]],
                workspace: Dict[str, Dict[str, Any]], per_fn: Dict[str, List[Any]],
                binds: Dict[Tuple[str, int, int], Any], line_tags: Optional[Dict[int, Dict[str, Any]]],
                prefill: Callable[[str, int], Dict[str, Any]],
                moved: Optional[Dict[Tuple[str, int, int], List[str]]] = None) -> Optional[Dict[str, Any]]:
    """The ``detail["shipped"]`` block of a shipped-words gate refusal, from KernelBox's
    ``sched_shipped_refusal`` fact, or None. Each pair names its rule, register and rows; whether
    both rows are the input kernel's own and all the record stands for (``compiler_pair``, never for a record
    of one row, an overflow summary or the dual copy's twin: KernelBox's ``whole_pair``); and whether the
    pristine waiver (``waived``, the ``sched_waived`` facts, keyed by input pcs) had waived it as the
    compiler's. Its rows map to the author's blocks and lines only when the fact and the pre-fill snapshot
    describe one program (``mapped``); otherwise the pairs keep their rows alone. Never raises."""
    try:
        return _shipped_map(fact, waived, workspace, per_fn, binds, line_tags, prefill, moved)
    except Exception:
        return None


def _shipped_map(fact, waived, workspace, per_fn, binds, line_tags, prefill, moved=None):
    if not isinstance(fact, dict) or not fact.get("pairs"):
        return None
    fn = pick_function(fact, workspace, per_fn)
    taken = _waived_keys(waived, fact, fn)
    known = bool(fact.get("rows_known"))
    pairs = []
    for rec in fact["pairs"]:
        # a record that names no row is still a refused pair, as the gate keeps it (row -1)
        p, c = (rec.get(side) if isinstance(rec.get(side), int) else -1 for side in ("producer", "consumer"))
        pi, ci = rec.get("producer_input"), rec.get("consumer_input")
        # a record whose two rows are not all it stands for (KernelBox's whole_pair: one row given twice, an
        # overflow summary naming only its newest folded producer, or the dual copy's twin) is never the
        # compiler's pair, nor is one that does not say; the waiver keys a pair by its rows' pcs in the input
        # kernel (pristine_waiver's Program.pcs), not the shipped rows'
        own = known and rec.get("whole_pair") is True and pi is not None and ci is not None
        # the waiver spells a pair with no register "" (pristine_waiver.key_of)
        pairs.append({"rule": rec.get("rule"), "kind": rec.get("kind"), "reg": rec.get("reg"),
                      "line": rec.get("line"),
                      "producer": {"row": p, "input_row": pi}, "consumer": {"row": c, "input_row": ci},
                      "compiler_pair": own,
                      "waived": own and (rec.get("rule"), rec.get("reg") or "", 16 * pi, 16 * ci) in taken})
    out = {"function": fn, "numbering": "kernel-row-0", "rows_known": known, "pairs": pairs,
           "mapped": False}
    ws = workspace.get(fn or "") or {}
    snap, sm = ws.get("prefill_jsonl"), ws.get("sm")
    if not snap or sm is None:
        return out
    try:
        pre = prefill(snap, int(sm))
        texts, origins = list(pre["texts"]), list(pre["origins"])
        sched_texts = list(pre.get("sched_texts") or texts)
    except Exception:
        # a snapshot that cannot be read maps nothing, and the pairs stand
        return out
    # the gate walked the words that ship; their rows are the snapshot's only when nothing was added or
    # moved after it (a fill's NOP pads would be), which every quoted row's text must confirm
    if fact.get("n") != len(sched_texts) or not all(
            _squash(rec.get(side + "_text")) == _squash(sched_texts[pair[side]["row"]])
            for rec, pair in zip(fact["pairs"], pairs) for side in ("producer", "consumer")
            if 0 <= pair[side]["row"] < len(sched_texts)):
        return out
    try:
        rows, blocks = block_rows(fn, per_fn.get(fn) or [], binds, origins, texts, line_tags, moved=moved)
    except Exception:
        return out
    if not rows:
        # block_rows maps nothing when the binds and the snapshot disagree, so no row is known to be outside
        # every block
        return out
    for pair in pairs:
        for side in ("producer", "consumer"):
            end = pair[side]
            if 0 <= end["row"] < len(texts):
                end["sass"] = _clean(texts[end["row"]])
            info = rows.get(end["row"])
            end["in_block"] = info is not None
            if info is not None:
                end.update({"block": info["block"], "instance": info["instance"], "line": info["line"],
                            "file": info["file"], "span": info["span"]})
    out.update(mapped=True, blocks=blocks)
    return out


def _waived_keys(waived, fact, fn) -> set:
    """(rule, register, producer pc, consumer pc) of every pair the pristine waiver waived in the fact's
    kernel, which the waiver names by its jsonl label or its kernel; a waiver entry naming neither is no
    kernel's."""
    label = fact.get("label")
    out = set()
    for w in waived or ():
        if not ((label and w.get("label") == label) or (fn and w.get("kernel") == fn)):
            continue
        for q in w.get("pairs") or ():
            out.add((q.get("rule"), q.get("reg") or "", q.get("producer_pc"), q.get("consumer_pc")))
    return out


def shipped_hint(shipped: Optional[Dict[str, Any]]) -> Optional[str]:
    """The sentences a shipped-words refusal adds when both rows of some refused pair are the compiler's
   , or None. A row is the compiler's by its origin, a row of the input kernel, as in
    sched_diagnosis; that does not show the edit left the pair alone, since it may have changed the rows'
    waits or a row between them (a block there may still give the reader a wait), so the hint says so."""
    pairs = (shipped or {}).get("pairs") or []
    own = [q for q in pairs if q.get("compiler_pair")]
    if not own:
        return None
    n, k, waived = len(pairs), len(own), sum(1 for q in own if q.get("waived"))
    if n == 1:
        which = "the refused pair"
    elif k == n:
        which = "each of the %d refused pairs" % n
    elif k == 1:
        which = "1 of the %d refused pairs" % n
    else:
        which = "each of %d of the %d refused pairs" % (k, n)
    if not waived:
        by = ""
    elif k == 1:
        by = "; the pristine waiver had waived that pair as the compiler's"
    else:
        by = "; the pristine waiver had waived %d of them as the compiler's" % waived
    return ("Both rows of %s are the compiler's (rows of the input kernel), and %s a row of a __sass__ block%s. "
            "The edit may still have changed their waits or the rows between them."
            % (which, "neither is" if k == 1 else "none is", by))
