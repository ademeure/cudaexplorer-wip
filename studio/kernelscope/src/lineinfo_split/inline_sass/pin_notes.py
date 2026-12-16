"""Never override a pin silently (field note 2.1b). Where keeping an author's control span would be wrong,
the scheduler adds what the hardware needs and the build succeeds; this reads each pinned row's applied
word and names every field that changed, with the reason. The hazard model is not touched.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

MAX_NOTES = 8


def _bits(mask: int) -> str:
    return ",".join(f"B{i}" for i in range(6) if mask >> i & 1) or "-"


def _field(name: str, pinned: int, got: int) -> Optional[str]:
    if name == "wait_mask":
        added, dropped = got & ~pinned, pinned & ~got
        if not added and not dropped:
            return None
        parts = []
        if added:
            parts.append(f"{_bits(added)} added")
        if dropped:
            parts.append(f"{_bits(dropped)} dropped")
        return f"wait mask pinned {_bits(pinned)}: " + ", ".join(parts)
    if pinned == got:
        return None
    short = {"stall": "S", "wr_barrier": "W", "rd_barrier": "R", "yield": "Y"}[name]
    show = (lambda v: "-" if v == 7 else str(v)) if name.endswith("barrier") else (lambda v: str(v))
    return f"{short} pinned {show(pinned)}, now {show(got)}"


def diff_controls(pinned: Dict[str, int], got: Dict[str, int]) -> List[str]:
    out = []
    for name in ("stall", "yield", "wr_barrier", "rd_barrier", "wait_mask"):
        if name in pinned and name in got:
            d = _field(name, int(pinned[name]), int(got[name]))
            if d:
                out.append(d)
    return out


# DEPBAR.LE SB<n>, <count>, optionally followed by a list of extra boards
_DEPBAR_RE = re.compile(r"\bDEPBAR(?:\.LE)?\s+SB(\d+)\s*,\s*(0x[0-9a-fA-F]+|\d+)")


def _opcode(text: str) -> List[str]:
    return re.sub(r"^@!?U?P\w+\s+", "", text.strip()).split(None, 1)


def _added_boards(diff: str) -> List[int]:
    """The scoreboards a wait-mask diff says were added (``B0,B3 added``)."""
    m = re.search(r":\s*([B\d,]+) added", diff)
    return [int(b[1:]) for b in m.group(1).split(",") if b.startswith("B")] if m else []


def _counted_depbar(earlier: List[str], boards: List[int]) -> Optional[int]:
    """The row of the last DEPBAR before this one when it is a counted one (count > 0) on a board the
    scheduler added a wait on, else None. A count of 0 or a board list is a drain, and another board says
    nothing about this one. The rows cannot tell whether the board was set again after it, so the words
    stay conditional."""
    for k in range(len(earlier) - 1, -1, -1):
        t = earlier[k]
        op = _opcode(t)
        if not op or not op[0].startswith("DEPBAR"):
            continue
        m = _DEPBAR_RE.search(t)
        ok = bool(m) and "{" not in t and int(m.group(2), 0) > 0 and int(m.group(1)) in boards
        return k if ok else None
    return None


def _board_loads(earlier: List[str], ctls: List[Optional[Dict[str, int]]],
                 at: int, board: int) -> List[str]:
    """The opcodes of rows between the previous DEPBAR and the counted one at ``at`` that set write
    scoreboard ``board``, as shipped (``ctls``: each row's applied control, None when unknown)."""
    lo = 0
    for k in range(at - 1, -1, -1):
        op = _opcode(earlier[k])
        if op and op[0].startswith("DEPBAR"):
            lo = k + 1
            break
    out = []
    for t, c in zip(earlier[lo:at], ctls[lo:at]):
        if c is not None and int(c.get("wr_barrier", 7)) == board:
            op = _opcode(t)
            if op:
                out.append(op[0])
    return out


def _reason(diff: str, text: str, earlier: List[str],
            ctls: Optional[List[Optional[Dict[str, int]]]] = None) -> str:
    if diff.startswith("wait mask") and "added" in diff:
        why = ("a variable-latency result it reads (or a register it "
               "overwrites) is still outstanding")
        boards = _added_boards(diff)
        at = _counted_depbar(earlier, boards)
        if at is not None:
            # the words name exactly what sass_sched's barriers._depbar_credit credits, and blame LDG only
            # when an LDG sets the board here (or nothing here shows what does)
            m = _DEPBAR_RE.search(earlier[at])
            loads = _board_loads(earlier, ctls or [None] * len(earlier), at, int(m.group(1))) if m else []
            ldg = [o for o in loads if o.split(".")[0] == "LDG"]
            why += ("; if it reads a load the earlier DEPBAR.LE counts: a "
                    "count above 0 says how many results on that scoreboard may still be outstanding, "
                    "never which. The scheduler retires an older one by count only for the orders "
                    "silicon measured: plain 32-bit LDS results and LDGSTS groups (LDGDEPBAR), "
                    "unguarded, on sm_90a, sm_100a, sm_103a and sm_120a, when that many newer ones of "
                    "the same kind follow it (KNOWN_DEFECTS D42); the newest ones and every other "
                    "result (wider LDS, LDSM, LDG, an MMA, other arches) keep the full scoreboard wait")
            if ldg:
                why += ("; the %s here completes out of order (global "
                        "loads never retire by count)" % ldg[0])
            elif loads:
                why += "; that scoreboard's setters here: " + ", ".join(loads)
            else:
                why += ("; global loads (LDG) complete out of order and "
                        "never retire by count")
            if not loads or any(o.startswith("LD") for o in loads):
                why += (". For a deep pipeline give each in-flight load its "
                        "own scoreboard, or use LDGSTS (cp.async) groups")
        return why
    if diff.startswith("S "):
        return "a fixed-latency result it reads needs more cycles than the pin gives"
    return "the scheduler needed it for correctness"


def final_starts(ops: List[Dict[str, Any]]) -> Dict[Tuple[str, Any, Any], int]:
    """Where each replace_region's rows sit in its function's final program: ``at_index`` shifted by the
    net row change of every edit below it (regions apply last-first)."""
    by_fn: Dict[str, List[Dict[str, Any]]] = {}
    for o in ops:
        if "at_index" in o:
            by_fn.setdefault(str(o.get("function")), []).append(o)
    out = {}
    for fn, lst in by_fn.items():
        lst.sort(key=lambda o: o["at_index"])
        shift = 0
        for o in lst:
            if o.get("op") == "replace_region":
                out[(fn, o.get("block"), o.get("instance"))] = int(o["at_index"]) + shift
            if o.get("op") == "delete":      # the dead-producer sweep: one row
                shift -= 1
            else:
                shift += int(o.get("inserted", 0)) - int(o.get("removed", 0))
    return out


_CTL_KEYS = ("stall", "yield", "wr_barrier", "rd_barrier", "wait_mask")


def applied_rows(jsonl_path: str) -> Tuple[List[Tuple[str, Dict[str, int]]], List[Optional[int]]]:
    """``([(text, control)], origins)`` of an applied kernel from its workspace ``<kernel>.sass.jsonl``,
    which apply-project rewrites before a deferred verify's redump exists. ``origins``: each row's address
    in the compiled program (its ``old_pc``), None for a row the patch made."""
    import json
    out: List[Tuple[str, Dict[str, int]]] = []
    origins: List[Optional[int]] = []
    with open(jsonl_path) as f:
        for ln in f:
            d = json.loads(ln)
            if "s" not in d or "c" not in d:
                continue                    # the header
            out.append((str(d["s"]), dict(zip(_CTL_KEYS, map(int, d["c"])))))
            o = d.get("old_pc")
            origins.append(None if o is None or o == "new" else int(str(o), 0))
    return out, origins


def without_added_marks(rows: List[Tuple[str, Dict[str, int]]], fn: str,
                        notes: Optional[List[Dict[str, Any]]]) -> List[Tuple[str, Dict[str, int]]]:
    """``rows`` (``applied_rows``' of function ``fn``) with the ``.reuse`` marks the build's ``auto_reuse`` set
    taken off again, so that each row reads as its block wrote it and ``align`` finds it by its text. ``notes`` is
    the apply's own list of those flags (``sched.reuse_added``), which names each one's kernel and row. The mode
    flags only rows that held no mark, so every mark of a named row is the mode's."""
    added = {int(f["row"]) for n in notes or () if n.get("kernel") == fn for f in n.get("flags") or ()}
    return [(t.replace(".reuse", ""), c) if i in added else (t, c) for i, (t, c) in enumerate(rows)]


#: a descriptor operand: on sm_80/sm_89 a block row names its descriptor
#: (``desc[UR4]``) while the shipped text never prints it (docs/INLINE_SASS.md
#: §22), so rows are aligned without it
_DESC_OPERAND_RE = re.compile(r"\bdesc\[[^\]]*\]")
#: a hex literal, which the disassembler prints in lower case without leading zeros (an author's
#: ``0x0f0fffff`` ships as ``0xf0fffff``)
_HEX_RE = re.compile(r"\b0[xX]0*([0-9a-fA-F]+)\b")
#: an operand that is a whole integer, which an author may write ``1``, ``0x1`` or ``0x0001``
_INT_RE = re.compile(r"-?(?:0[xX][0-9a-fA-F]+|\d+)")


def _norm(text: str) -> str:
    text = _HEX_RE.sub(lambda m: "0x" + m.group(1).lower(), _DESC_OPERAND_RE.sub("", str(text)))
    return " ".join(text.replace(";", " ").split())


_GUARD_RE = re.compile(r"^@!?U?P\w+\s+")


def _key(text: str) -> Tuple[str, str, Tuple[str, ...]]:
    """``(guard, opcode, operands)`` of a row, normalized so a bind row and the row it shipped as compare
    equal: an integer operand by its value, without the descriptor (sm_80/sm_89) or the bare ``PT``
    operands the assembler adds (``IADD3 R5, R0, 1, RZ`` ships as ``IADD3 R5, PT, PT, R0, 0x1, RZ``), and
    without an always-true ``@PT`` guard, which it drops.
    Registers, predicates, labels and modifiers compare as written."""
    t = _norm(text)
    m = _GUARD_RE.match(t)
    guard = m.group(0).strip() if m else ""
    guard = "" if guard == "@PT" else guard
    head, _sp, args = t[m.end() if m else 0:].partition(" ")
    ops: List[str] = []
    for a in (x.strip() for x in args.split(",")):
        if not a or a == "PT":
            continue
        if _INT_RE.fullmatch(a):
            neg, digits = a.startswith("-"), a.lstrip("-")
            v = int(digits, 16) if digits[:2] in ("0x", "0X") else int(digits)
            a = ("-" if neg and v else "") + hex(v)
        ops.append(a)
    return guard, head, tuple(ops)


def align(applied: List[Tuple[str, Dict[str, int]]], texts: List[str], lo: int = 0,
          hi: Optional[int] = None) -> Tuple[List[Optional[int]], bool]:
    """``(where, ambiguous)``: where each bind row sits among ``applied[lo:hi]``, by position. The bind rows
    map in order onto the applied rows, past the NOP pads the fill adds. A pair whose normalized operands
    match (``_key``) counts above one that shares only its opcode root, and a row whose root differs from
    the applied row in its place is None, never borrowed from further down. The start is the one whose walk
    matches the most operands, then the most roots, and the earliest of equals, since ``place`` gives each
    block only the rows past the block before it. When only roots match and two starts fit equally, no row
    is placed and ``ambiguous`` is True: a guess could check another block's row."""
    hi = len(applied) if hi is None else min(hi, len(applied))
    n = len(texts)
    if not n:
        return [], False
    want, have = [_key(t) for t in texts], [_key(t) for t, _c in applied]
    # the opcode roots, which a bind row and its applied row always share where the operands may not (a
    # label and its displacement, a float written as its bits)
    wr, hr = [k[1].split(".", 1)[0] for k in want], [k[1].split(".", 1)[0] for k in have]

    def walk(p: int) -> Tuple[Tuple[int, int], List[Optional[int]]]:
        out: List[Optional[int]] = [None] * n
        i, k, same, roots = p, 0, 0, 0
        while k < n and i < hi:
            if hr[i] == "NOP" and wr[k] != "NOP":
                i += 1                                    # a pad the fill added
                continue
            if have[i] == want[k]:
                out[k], same = i, same + 1
            elif hr[i] == wr[k]:
                out[k], roots = i, roots + 1
            i, k = i + 1, k + 1                           # a row rewritten in place to another root: None
        return (same, roots), out
    # a start on the first row's root, or (a first row rewritten in place) on a later row's operands
    cands = {p for p in range(lo, hi) if hr[p] == wr[0]}
    cands |= {i - k for k in range(1, min(n, 4)) for i in range(lo + k, hi) if have[i] == want[k]}
    best: Optional[Tuple[int, int]] = None
    picks: List[List[Optional[int]]] = []
    for p in sorted(cands):
        score, out = walk(p)
        if best is None or score > best:
            best, picks = score, [out]
        elif score == best and out not in picks:
            picks.append(out)
    if best is None or best == (0, 0):
        return [None] * n, False
    if len(picks) > 1 and best[0] == 0:
        return [None] * n, True
    return picks[0], False


def _bounds(origins: Optional[List[Optional[int]]], op: Optional[Dict[str, Any]], n: int) -> Tuple[int, int]:
    """The applied rows ``[lo, hi)`` that can hold a region: past the last compiler row from before its first
    origin, up to the first one from after its last. Two regions with no compiler row between them share
    these bounds, and ``place`` splits them by program order."""
    if not origins or op is None or len(origins) != n:
        return 0, n
    try:
        first, last = int(str(op["origin_first"]), 0), int(str(op["origin_last"]), 0)
    except (KeyError, TypeError, ValueError):
        return 0, n
    lo = max((i + 1 for i, o in enumerate(origins) if o is not None and o < first), default=0)
    hi = next((i for i in range(lo, n) if origins[i] is not None and origins[i] > last), n)
    return lo, hi


def _texts(bind: Any) -> List[str]:
    rows = bind.rows if hasattr(bind, "rows") else bind["rows"]
    return [str(r.text if hasattr(r, "text") else r["text"]) for r in rows]


def place(ops: List[Dict[str, Any]], binds: Dict[Any, Any],
          applied_by_fn: Dict[str, List[Tuple[str, Dict[str, int]]]],
          origins_by_fn: Optional[Dict[str, List[Optional[int]]]] = None
          ) -> Dict[Any, Tuple[List[Optional[int]], bool]]:
    """``{(function, block, instance): (where, ambiguous)}``, ``align`` for every block instance. Each
    function's blocks are placed one at a time in program order, each only inside its own region (the
    applied rows between the compiler rows around its region origins, from ``origins_by_fn``) and past the
    rows the block before it took, so a row never pairs with another block's row. An instance with no
    applied program or no region op places no row, so none passes unchecked."""
    starts = final_starts(ops)
    regions = {(str(o.get("function")), o.get("block"), o.get("instance")): o
               for o in ops if o.get("op") == "replace_region"}
    out: Dict[Any, Tuple[List[Optional[int]], bool]] = {}
    floor: Dict[str, int] = {}
    # program order within each function: the region start estimates keep it even where pads make them stale
    for key in sorted(binds, key=lambda k: (str(k[0]), starts.get(k) is None, starts.get(k) or 0, str(k))):
        fn, texts = key[0], _texts(binds[key])
        applied = applied_by_fn.get(fn) or []
        if not applied or starts.get(key) is None:
            out[key] = ([None] * len(texts), False)
            continue
        lo, hi = _bounds((origins_by_fn or {}).get(fn), regions.get(key), len(applied))
        where, ambiguous = align(applied, texts, max(lo, floor.get(fn, 0)), hi)
        out[key] = (where, ambiguous)
        taken = [w for w in where if w is not None]
        if taken:
            floor[fn] = max(floor.get(fn, 0), max(taken) + 1)
    return out


def pin_overrides(ops: List[Dict[str, Any]], binds: Dict[Any, Any],
                  applied_by_fn: Dict[str, List[Tuple[str, Dict[str, int]]]],
                  origins_by_fn: Optional[Dict[str, List[Optional[int]]]] = None
                  ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """``(overrides, unaligned)``: each pinned field whose applied control differs from its pin, as
    ``{function, block, instance, row, text, line, authored, field, diff, reason}`` (``authored``: a span the
    author wrote, not a pin the build added such as the LDGSTS guard), and each pinned row ``place`` could not
    place, as ``{function, block, instance, row, text, line, authored, ambiguous}``."""
    from .ldgsts_guard import NOTE as _GUARD_NOTE
    placed = place(ops, binds, applied_by_fn, origins_by_fn)
    out: List[Dict[str, Any]] = []
    unaligned: List[Dict[str, Any]] = []
    for (fn, block, inst), bind in sorted(binds.items(), key=lambda kv: str(kv[0])):
        applied = applied_by_fn.get(fn) or []
        rows = bind.rows if hasattr(bind, "rows") else bind["rows"]
        texts = _texts(bind)
        where, ambiguous = placed[(fn, block, inst)]
        ctls = [applied[w][1] if w is not None else
                (r.control if hasattr(r, "control") else r.get("control"))
                for r, w in zip(rows, where)]
        for k, r in enumerate(rows):
            ctl = r.control if hasattr(r, "control") else r.get("control")
            word = getattr(r, "word", None) if hasattr(r, "text") else r.get("word")
            if ctl is None or word is not None:
                continue
            line = getattr(r, "source_line", None) if hasattr(r, "text") else r.get("source_line")
            note = getattr(r, "note", None) if hasattr(r, "text") else r.get("note")
            authored = line is not None and note != _GUARD_NOTE
            if where[k] is None:
                unaligned.append({"function": fn, "block": block, "instance": inst, "row": k, "text": texts[k],
                                  "line": line, "authored": authored, "ambiguous": ambiguous})
                continue
            got = applied[where[k]][1]
            get = (lambda name: getattr(r, name, False)) if hasattr(r, "text") else r.get
            fields = (("stall", "yield") if get("stall_only") else
                      ("wr_barrier", "rd_barrier", "wait_mask") if get("sb_only") else
                      ("stall", "yield", "wr_barrier", "rd_barrier", "wait_mask"))
            for name in fields:
                if name not in ctl or name not in got:
                    continue
                pinned, now = int(ctl[name]), int(got[name])
                d = _field(name, pinned, now)
                if d is None or (get("stall_only") and name == "stall" and (pinned, now) == (1, 2)
                                 and _next_waits_its_board(applied, where[k])):
                    # a stall-only S1 whose scoreboard the next row waits on ships S2 without a word (as
                    # sassedit/sched.py _stall_only_set_to_wait does)
                    continue
                o = {"function": fn, "block": block, "instance": inst, "row": k, "text": texts[k], "line": line,
                     "authored": authored, "field": name, "diff": d,
                     "reason": _reason(d, texts[k], texts[:k], ctls[:k])}
                if name == "wait_mask":
                    o["added"], o["dropped"] = now & ~pinned, pinned & ~now
                    o["for"] = _waited_for(applied, where[k], o["added"])
                out.append(o)
    return out, unaligned


def _next_waits_its_board(applied: List[Tuple[str, Dict[str, int]]], at: int) -> bool:
    """Whether the applied row after ``at`` waits on a scoreboard the row at ``at`` sets."""
    if at + 1 >= len(applied):
        return False
    got, nxt = applied[at][1], applied[at + 1][1]
    boards = {int(got.get(f, 7)) for f in ("wr_barrier", "rd_barrier")} - {7}
    return any((int(nxt.get("wait_mask", 0)) >> b) & 1 for b in boards)


def _rw(text: str) -> Optional[Tuple[set, set]]:
    """``(writes, reads)`` of one row (regflow's sass_rw), or None when it cannot say."""
    try:
        from .regflow_edge import stall_mods
        c = stall_mods()["sass_rw"].classify(text)
        return set(c.writes), set(c.reads)
    except Exception:
        return None


def _waited_for(applied: List[Tuple[str, Dict[str, int]]], at: int,
                added: int) -> List[Tuple[int, List[str], str]]:
    """``(board, setter texts, what the row does)`` for each added wait bit. The setters are the rows before it
    in the function, across the block's seam, that set the board since its last wait, the row holding that
    wait included (a row sets its board after it waits): the one whose result the row reads (``reads``), or
    whose source, or result, it overwrites (``overwrites``); when no register shows which, every setter is
    named, since the board waits for all of them."""
    def clean(t: str) -> str:
        return str(t).strip().rstrip(";").strip()
    me = _rw(clean(applied[at][0]))
    out = []
    for b in range(6):
        if not added >> b & 1:
            continue
        setters: List[Tuple[str, str]] = []           # (text, "wr" | "rd"), nearest first
        for i in range(at - 1, -1, -1):
            t, c = applied[i]
            if int(c.get("wr_barrier", 7)) == b:
                setters.append((clean(t), "wr"))
            elif int(c.get("rd_barrier", 7)) == b:
                setters.append((clean(t), "rd"))
            if int(c.get("wait_mask", 0)) >> b & 1:
                # this row's wait retired the older sets, and its own set comes after it: a load that waits
                # on the board it sets (a seam wait sunk onto it) is still a setter
                break
        hits: List[Tuple[str, str]] = []
        if me is not None:
            writes, reads = me
            for t, kind in setters:
                rw = _rw(t)
                if rw is None:
                    continue
                if kind == "wr" and rw[0] & reads:
                    hits.append((t, "reads"))
                elif (kind == "wr" and rw[0] & writes) or (kind == "rd" and rw[1] & writes):
                    hits.append((t, "overwrites"))
        if hits:
            out.append((b, [t for t, _h in hits], " and ".join(sorted({h for _t, h in hits}))))
        else:
            how = "overwrites" if setters and all(k == "rd" for _t, k in setters) else "reads"
            out.append((b, [t for t, _k in setters], how))
    return out


def _wait_words(o: Dict[str, Any]) -> str:
    """``added wait B0 for `LDG.E R4, ...` that line 8 reads`` for an added-wait override."""
    who = f"line {o['line']}" if o.get("line") is not None else f"row {o['row']}"
    parts = [f"B{b} for " + (" or ".join(f"`{t}`" for t in ts) if ts else "a result")
             for b, ts, _how in o.get("for") or ()]
    how = " and ".join(sorted({h for _b, _ts, hw in o.get("for") or () for h in hw.split(" and ")})) or "reads"
    plural = "s" if len(parts) > 1 else ""
    return f"added wait{plural} {' and '.join(parts)} that {who} {how}"


def pin_override_notes(ops: List[Dict[str, Any]], binds: Dict[Any, Any],
                       applied_by_fn: Dict[str, List[Tuple[str, Dict[str, int]]]],
                       found: Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = None
                       ) -> List[str]:
    """One line per pinned row whose applied control differs from its pin (``pin_overrides``, or ``found``,
    its result already computed)."""
    overrides, unaligned = found if found is not None else pin_overrides(ops, binds, applied_by_fn)
    notes = [f"pin overridden, block {o['block']} row {o['row']} ({o['text']}): {o['diff']}: "
             + (f"{_wait_words(o)}: " if o.get("added") else "") + o["reason"]
             for o in overrides[:MAX_NOTES]]
    if len(overrides) > len(notes):
        notes.append(f"... and {len(overrides) - len(notes)} more pinned fields changed")
    if unaligned:
        named = "; ".join(f"block {u['block']} row {u['row']} ({u['text']})"
                          + (", which fits two places equally" if u.get("ambiguous") else "")
                          for u in unaligned[:MAX_NOTES]) + (
            f"; and {len(unaligned) - MAX_NOTES} more" if len(unaligned) > MAX_NOTES else "")
        notes.append(f"pin override check skipped for {len(unaligned)} pinned row(s) "
                     f"it could not find in the applied program: {named}")
    return notes


def span_text(ctl: Dict[str, int]) -> str:
    """A control dict as the span the author writes: ``{S4 Y W- R- B0,2}``."""
    wr, rd = int(ctl["wr_barrier"]), int(ctl["rd_barrier"])
    waits = ",".join(str(i) for i in range(6) if int(ctl["wait_mask"]) >> i & 1)
    return ("{S%d%s W%s R%s B%s}" % (
        # control bit 0, the yield hint, is the span's Y
        int(ctl["stall"]), " Y" if not int(ctl["yield"]) else "",
        "-" if wr == 7 else wr, "-" if rd == 7 else rd, waits or "-"))


MAX_SPAN_ROWS = 64


def block_spans(ops: List[Dict[str, Any]], binds: Dict[Any, Any],
                applied_by_fn: Dict[str, List[Tuple[str, Dict[str, int]]]],
                origins_by_fn: Optional[Dict[str, List[Optional[int]]]] = None
                ) -> Dict[str, List[Dict[str, Any]]]:
    """Each block's rows as shipped, ``{"<function> block <b> instance <i>": [{row, sass, span, pinned}]}``
    (field note 2.16), at most MAX_SPAN_ROWS a block; a row not placed (``place``) has no span."""
    starts = final_starts(ops)
    placed = place(ops, binds, applied_by_fn, origins_by_fn)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for (fn, block, inst), bind in sorted(binds.items(), key=lambda kv: str(kv[0])):
        applied = applied_by_fn.get(fn)
        if applied is None or starts.get((fn, block, inst)) is None:
            continue
        rows = bind.rows if hasattr(bind, "rows") else bind["rows"]
        texts = _texts(bind)
        where = placed[(fn, block, inst)][0]
        lst = []
        for k, r in enumerate(rows[:MAX_SPAN_ROWS]):
            ctl = r.control if hasattr(r, "control") else r.get("control")
            row: Dict[str, Any] = {"row": k, "sass": texts[k], "pinned": ctl is not None}
            if where[k] is not None:
                row["span"] = span_text(applied[where[k]][1])
                shipped = str(applied[where[k]][0])
                if "desc[" in texts[k] and "desc[" not in shipped:
                    # sm_80/sm_89: the row as the SASS pane shows it (and as
                    # a block may write it); its desc[URk] would refuse
                    row["sass"] = shipped.strip().rstrip(";").strip()
            lst.append(row)
        if len(rows) > MAX_SPAN_ROWS:
            lst.append({"more": len(rows) - MAX_SPAN_ROWS})
        out[f"{fn} block {block} instance {inst}"] = lst
    return out
