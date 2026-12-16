"""The words of ktime's ``ktime_sched_verify`` refusals. The scheduler repeats every blocking
dependency once per ladder tier (~6 KB through the MCP), so a refusal here names at most NAMED
dependencies in CAP characters and keeps every record once in ``detail.blocking``. This module
only words a refusal; it never decides one.
"""
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from rsi_core.sched_records import dependency_rows

from . import model as _model

CAP = 1024
NAMED = 4
_TEXT = 72

# One rendered Infeasibility: a ``[RULE] ...`` head at a record's start, then optional
# producer/consumer lines. Records join with "; " (tiers with " | "), so each row line ends at
# its instruction's own ";"; a one-row record prints only its producer line.
_RECORD = re.compile(
    r"(?:(?<=^)|(?<=\()|(?<=: )|(?<=; )|(?<=\n))"
    r"\[([A-Z][A-Z0-9_-]+)\] "
    r"((?:(?!; \[| \| |\);)[^\n])*)"
    r"(?:\n\s*producer \[(-?\d+)\]: ([^;\n]*))?"
    r"(?:;?\n\s*consumer \[(-?\d+)\]: ([^;\n]*))?")
# A ladder tier whose fill raised ("fill_partial raised: %r"), up to the next tier or the end.
_RAISED = re.compile(
    r"(?:\(| \| )([\w+-]+): fill_partial raised:?\s*(.*?)"
    r"(?= \| [\w+-]+: |\)(?:;|\n|$)|\n|$)")
_DEP = re.compile(r"dep (?:(\S+) )?(-?\d+)->(-?\d+)")
# A one-row scoreboard record (older text spelled it ``dep -1->C``, which _DEP still reads).
_ROW = re.compile(r"^row (\d+) cannot be covered")
_FLOOR = re.compile(r"needs spacing >= (\d+) but pinned stalls cap it at (\d+)")
_AT = re.compile(r"at instr (\d+)")
_NOTE_RULE = re.compile(r"verify_barriers ([A-Z]+\d+)\):\s*(.*)")


def _clip(text: str, n: int = _TEXT) -> str:
    text = " ".join(str(text or "").split()).rstrip(";").strip()
    return text if len(text) <= n else text[:n - 1] + "…"


def _same(a: str, b: str) -> bool:
    return _clip(a, 10 ** 6) == _clip(b, 10 ** 6)


def _row(row: Optional[int], texts: Optional[Sequence[str]], origins, given=""):
    """``{"row", "pc", "text"}`` of one scheduled row (``pc``: as compiled, "new" if inserted,
    None if unknown). ``origins``: per-row origins or ``(text, origin)`` pairs, whose pc is
    used only when the text matches (a misaligned workspace leaves a row unnamed, never
    misnamed)."""
    if row is None or row < 0:
        return None
    text = given
    if not text and texts is not None and row < len(texts):
        text = texts[row]
    pc = None
    if origins is not None and row < len(origins):
        o = origins[row]
        if isinstance(o, tuple):
            wtext, o = o
            if not text:
                text = wtext
            elif not _same(text, wtext):
                o = False
        if o is not False:
            pc = ("new" if o in (None, "new") else "0x%x" % o if isinstance(o, int)
                  else str(o))
    out = {"row": int(row), "pc": pc, "text": _clip(text, 200)}
    if pc == "new":
        after = _kernel_row_near(origins, row, -1)
        before = _kernel_row_near(origins, row, +1)
        if after is not None:
            out["after"] = after
        if before is not None:
            out["before"] = before
    return out


def _origin_pc(o) -> Optional[str]:
    """One row's origin as a pc string; None for an inserted or unknown row."""
    if isinstance(o, tuple):
        o = o[1]
    if o in (None, "new", False):
        return None
    return "0x%x" % o if isinstance(o, int) else str(o)


def _kernel_row_near(origins, row: int, step: int) -> Optional[str]:
    """The pc of the nearest kernel row above (``step`` -1) or below (+1) inserted ``row``:
    where a reader finds it, since an inserted row's index counts the instrumented copy. None
    when no kernel row lies that way."""
    k = min(row, len(origins)) + step
    while 0 <= k < len(origins):
        pc = _origin_pc(origins[k])
        if pc is not None:
            return pc
        k += step
    return None


def workspace_rows(path: str) -> Optional[List[tuple]]:
    """``(text, origin)`` per row of a kernelbox workspace jsonl (origin None for an inserted
    row), or None when unreadable."""
    rows: List[tuple] = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict) or "_format" in rec:
                    continue
                text = rec.get("s", rec.get("sass", rec.get("text")))
                if text is None:
                    continue
                o = rec.get("origin", rec.get("old_pc"))
                rows.append((str(text), None if o is None else
                             "0x%x" % o if isinstance(o, int) else str(o)))
    except (OSError, ValueError, TypeError):
        return None
    return rows


_WORKSPACE = re.compile(r"(\S+\.sass\.jsonl): scheduler-of-record")


def refusal_workspace(stderr: str, fact: Optional[dict]) -> Optional[str]:
    """The workspace jsonl a refusal is about: the fact's label, else the stderr's path."""
    label = (fact or {}).get("label")
    if label and str(label).endswith(".sass.jsonl"):
        return str(label)
    m = _WORKSPACE.search(stderr or "")
    return m.group(1) if m else None


def records_from_fact(fact: dict, origins=None) -> List[dict]:
    """``detail.blocking`` records from kernelbox's ``sched_refusal`` fact. Scoreboard records
    store (consumer ``i``, producer ``j``), floor records the reverse (render's convention)."""
    out = []
    for inf in fact.get("infeasibilities") or ():
        rule = str(inf.get("rule") or "")
        i, j = int(inf.get("i", -1)), int(inf.get("j", -1))
        prod, cons = dependency_rows(rule, i, j, inf.get("walk_rule"), inf.get("note"))
        if rule in ("encoding", "pin-plan") or (prod == cons and rule != "scoreboard"):
            prod, cons = -1, i  # a record of one row
        ptxt = ctxt = ""
        for line in str(inf.get("text") or "").splitlines():
            m = re.match(r"\s*(producer|consumer) \[(-?\d+)\]: (.*)", line)
            if m:
                if m.group(1) == "producer":
                    ptxt = m.group(3)
                else:
                    ctxt = m.group(3)
        if prod < 0 and not ctxt:
            # A record of one row: render prints it once, as "producer".
            ctxt = ptxt
        out.append({"kind": rule, "reg": inf.get("reg"), "note": inf.get("note") or "",
                    "floor": inf.get("floor"), "achieved": inf.get("achieved"),
                    "producer": _row(prod, None, origins, ptxt if prod >= 0 else ""),
                    "consumer": _row(cons, None, origins, ctxt),
                    "tiers": list(inf.get("tiers") or ())})
    return out


def records_from_stderr(stderr: str, origins=None) -> List[dict]:
    """The same records parsed from the scheduler's text, deduped across tiers."""
    out: List[dict] = []
    seen: Dict[tuple, dict] = {}
    for kind, head, p, ptxt, c, ctxt in _RECORD.findall(stderr or ""):
        head = head.rstrip(";").strip()
        note = head.split(" — ", 1)[1] if " — " in head else ""
        reg = floor = achieved = None
        m = _DEP.search(head)
        one = _ROW.match(head)
        if one:
            prod, cons = -1, int(one.group(1))
        elif m:
            reg = m.group(1)
            prod, cons = int(m.group(2)), int(m.group(3))
            if prod == cons and kind != "SCOREBOARD":
                prod = -1  # a record of one row
        else:
            at = _AT.search(head)
            prod = -1
            cons = (int(at.group(1)) if at else int(c) if c
                    else int(p) if p else -1)
        if prod < 0 and not ctxt:
            ctxt = ptxt  # a record of one row
        fl = _FLOOR.search(head)
        if fl:
            floor, achieved = int(fl.group(1)), int(fl.group(2))
        key = (kind, prod, cons, reg, note)
        prior = seen.get(key)
        if prior is not None:
            # The same record from another tier: keep the worst shortfall, as kernelbox does.
            if floor is not None and achieved is not None and (
                    prior["floor"] is None or prior["achieved"] is None
                    or floor - achieved > prior["floor"] - prior["achieved"]):
                prior["floor"], prior["achieved"] = floor, achieved
            continue
        rec = {"kind": kind.lower(), "reg": reg, "note": note,
               "floor": floor, "achieved": achieved,
               "producer": _row(prod, None, origins, ptxt if prod >= 0 else ""),
               "consumer": _row(cons, None, origins, ctxt)}
        seen[key] = rec
        out.append(rec)
    return out


def _where(r: Optional[dict]) -> str:
    """One row for a reader: a kernel row by its pc as compiled (with idx and source line when
    :func:`annotate_rows` filled them); an inserted row by the kernel rows around it."""
    if r is None:
        return ""
    pc = r.get("pc")
    from .model import row_ref
    if pc not in (None, "new"):
        extra = ", ".join(x for x in (
            f"idx {r['idx']}" if r.get("idx") is not None else "",
            str(r.get("source") or "")) if x)
        at = f"pc {pc}" + (f" ({extra})" if extra else "")
    elif pc == "new":
        at = f"ktime row (inserted{_between(r)})"
    else:
        at = f"row {row_ref(r['row'])}"
    return f"{at} `{_clip(r.get('text'))}`" if r.get("text") else at


def _why(rec: dict, clip: bool = True) -> str:
    """The broken rule in a few words: its note first, then the spacing a floor record needs.
    ``clip`` False keeps the note whole (a shared rule said once is the reason)."""
    def cut(text, n):
        return _clip(text, n if clip else 10 ** 9)
    note, reg = rec.get("note") or "", rec.get("reg")
    on = f" on {reg}" if reg else ""
    kind = str(rec.get("kind") or "").upper()
    m = _NOTE_RULE.search(note)
    if m and m.group(1) == "S4" and "nosb" in m.group(2):
        base = (f"S4 {m.group(2)}: the consumer rewrites {reg or 'a register'} the "
                f"producer may still be reading, with no read scoreboard between")
    elif m:
        base = f"{m.group(1)}{on}: {cut(m.group(2), 60)}"
    elif note and kind == "PIN":
        base = cut(note, 160)
    elif note:
        base = f"{kind}{on}: {cut(note, 220)}"
    else:
        base = f"{kind}{on}"
    if rec.get("floor") is not None and rec.get("achieved") is not None:
        base += (f" (needs {rec['floor']} cycle(s) between them, the pinned "
                 f"stalls give {rec['achieved']})")
    return base


def _between(r: dict) -> str:
    """Where an inserted row sits among the kernel's rows, by pc (and idx when known)."""
    def one(k):
        pc, idx = r.get(k), r.get(k + "_idx")
        return f"pc {pc}" + (f" (idx {idx})" if idx is not None else "")
    a, b = r.get("after"), r.get("before")
    return (f", between {one('after')} and {one('before')}" if a and b
            else f", after {one('after')}" if a
            else f", before {one('before')}" if b else "")


def annotate_rows(detail: dict, idx_of_pc: Dict[int, int],
                  where_of_pc: Optional[Dict[int, object]] = None) -> int:
    """Give every row ``detail.blocking`` names the numbers sass_deps and sass_provenance take:
    ``idx`` from its pc, its source line from ``where_of_pc``, and for an inserted row the idx
    of the kernel rows around it (``after_idx``, ``before_idx``). Returns the rows named."""
    from . import where as _where_mod
    n = 0

    def pc_int(v):
        try:
            return int(str(v), 16) if isinstance(v, str) else None
        except ValueError:
            return None
    for rec in detail.get("blocking") or ():
        for side in ("producer", "consumer"):
            r = rec.get(side) if isinstance(rec, dict) else None
            if not isinstance(r, dict):
                continue
            pc = pc_int(r.get("pc"))
            if pc is not None and pc in idx_of_pc:
                r["idx"] = idx_of_pc[pc]
                w = (where_of_pc or {}).get(pc)
                if w is not None and getattr(w, "line", None) is not None:
                    r["source"] = _where_mod.words(w)
                    r["chain"] = [list(x) for x in getattr(w, "chain", ())]
                n += 1
            for k in ("after", "before"):
                q = pc_int(r.get(k))
                if q is not None and q in idx_of_pc:
                    r[k + "_idx"] = idx_of_pc[q]
    return n


def blocking_pcs(detail: dict) -> List[int]:
    """Every kernel pc a refusal's ``detail.blocking`` names."""
    out = set()
    for rec in detail.get("blocking") or ():
        for side in ("producer", "consumer"):
            r = rec.get(side) if isinstance(rec, dict) else None
            if not isinstance(r, dict):
                continue
            for k in ("pc", "after", "before"):
                v = r.get(k)
                if isinstance(v, str) and v.startswith("0x"):
                    try:
                        out.add(int(v, 16))
                    except ValueError:
                        pass
    return sorted(out)


def kernel_rows_line(detail: dict, cap: int = 480) -> str:
    """``Rows by idx (sass_deps, sass_provenance): idx 497 = pc 0x1f10, kernel.cu:310; ...``
    for a refusal whose message is not rebuilt from its records."""
    seen, parts = set(), []
    for rec in detail.get("blocking") or ():
        for side in ("producer", "consumer"):
            r = rec.get(side) if isinstance(rec, dict) else None
            if not isinstance(r, dict) or r.get("idx") is None or r["idx"] in seen:
                continue
            seen.add(r["idx"])
            parts.append(f"idx {r['idx']} = pc {r.get('pc')}"
                         + (f", {r['source']}" if r.get("source") else ""))
    if not parts:
        return ""
    line = "Rows by idx (as sass_deps and sass_provenance take them): " + "; ".join(parts)
    return cap_text(line, cap)


def dep_words(rec: dict, why: bool = True, clip: bool = True) -> str:
    """One dependency on one line (``why``: with its rule; ``clip`` False: the rule whole)."""
    p, c = _where(rec.get("producer")), _where(rec.get("consumer"))
    head = f"{p} -> {c}" if p and c else (c or p)
    if not head:
        return _why(rec, clip=clip)
    return f"{head}: {_why(rec, clip=clip)}" if why else head


def _fit(lines: List[str], head: str, tail: str, total: int, cap: int) -> str:
    """``head``, as many ``lines`` as fit under ``cap`` (at most NAMED, the first always),
    ``+N more``, ``tail``. Only the dependency lines are capped: head and tail (what failed,
    why, the step) are never cut. Every record stays whole in ``detail.blocking``."""
    shown: List[str] = []
    for k, line in enumerate(lines[:NAMED]):
        rest = total - k - 1
        more = f"\n  +{rest} more (detail.blocking)" if rest else ""
        trial = "\n".join([head] + shown + [f"  - {line}"]) + more + tail
        if len(trial) > cap and shown:
            break
        shown.append(f"  - {line}")
    rest = total - len(shown)
    more = f"\n  +{rest} more (detail.blocking)" if rest else ""
    return "\n".join([head] + shown) + more + tail


# The pin-plan record when the CFG engine fell back: its reason is every such record's cause,
# so it is said once, whole.
_FELL_BACK = re.compile(r";\s*the CFG engine fell back:\s*(.*?)\)?\s*$", re.S)


def _fallback_reason(records: List[dict]) -> Tuple[Optional[str], List[dict]]:
    """``(reason, records)``: the CFG fallback reason the notes carry, taken out of each note so
    the head says it once; ``(None, records)`` when none carries one."""
    reason = None
    out = []
    for r in records:
        note = r.get("note") or ""
        m = _FELL_BACK.search(note) if isinstance(note, str) else None
        if m is None:
            out.append(r)
            continue
        reason = reason or m.group(1).strip()
        out.append(dict(r, note=(note[:m.start()] + ")") if "(" in note[:m.start()]
                        else note[:m.start()]))
    return reason, out


def _shared_head(head: str, records: List[dict]) -> Tuple[str, bool, List[dict]]:
    """``(head, shared, records)``: the fallback reason, then the rule every record broke when
    they all broke one, said whole in the head."""
    reason, records = _fallback_reason(records)
    if reason:
        head += f"; the scheduler's CFG engine fell back: {reason}"
    whys = {_why(r, clip=False) for r in records}
    shared = len(whys) == 1 and len(records) > 1
    if shared:
        head += f"; each is {next(iter(whys))}"
    return head, shared, records


def named_refusal(head: str, records: List[dict], tail: str = "",
                  cap: int = CAP) -> str:
    """``head:``, one line per record (a shared rule said in the head), ``+N more``, ``tail``."""
    head, shared, records = _shared_head(head, records)
    lines = [dep_words(r, why=not shared, clip=len(records) > 1) for r in records]
    return _fit(lines, head + ":", tail, len(lines), cap)


def cap_text(text: str, cap: int = CAP) -> str:
    return text if len(text) <= cap else text[:cap - 1] + "…"


# A narrow-XU producer whose source is overwritten with no read barrier (S4 ``nosb``): an XU op
# reads its source late and no issue distance is safe (silicon on B200, H100, B300; E0577). A
# later XU op's write-barrier wait covers it where measured (verify_barriers.XU_RCOVER, D168);
# ``xucov-unproven`` marks such a cover unmeasured for its form or arch. The words name no
# internal record: "our silicon cells".
_XU_ROOTS = ("MUFU", "F2F", "F2I", "I2F", "FRND", "POPC", "FLO", "BREV")
_XU_TAIL_UNPROVEN = (
    "\nAn XU op (MUFU, F2F, I2F, ...) reads its source late. nvcc orders that read with a wait on a "
    "later XU op's write barrier; our silicon cells back that cover only for the reader/coverer pairs "
    "measured on each GPU (B200 2026-11-22, H100 2026-10-07; B300 admits the XU family). This read is "
    "not shown covered by one of them on this GPU, so ktime refuses; it is not a known hazard.")
_XU_TAIL_NONE = (
    "\nAn XU op (MUFU, F2F, I2F, ...) reads its source late, and nothing orders that read before the "
    "overwrite. Our B200/H100/B300 silicon cells (2026-10-03) found no safe issue distance, so it can "
    "race. A read barrier on the XU op, or a wait on a later XU op's write barrier, orders it.")

# Where a reader needing source-level times goes when the SASS verifier refuses ktime's copy: the
# engine's pointer, on a line of its own.
PROBE_POINTER = "\n" + _model.PROBE_POINTER


def probe_pointer(state=None) -> str:
    """The pointer a SASS-level refusal ends with, true for this deployment: PROBE_POINTER where
    probe capture runs, else that it cannot run here and why, and nothing where probe mode is
    known not to serve the request (preflight.probe_known)."""
    from .preflight import PROBE_YES, is_probe_ruled_out, probe_capability, probe_note
    if is_probe_ruled_out():
        return ""
    st = state if state is not None else probe_capability()
    if st[0] == PROBE_YES:
        return PROBE_POINTER
    return "\n" + probe_note(st)


def _xu_war_nosb(rec: dict) -> bool:
    """An S4 ``nosb`` record whose producer is a narrow-XU op (a guard ignored)."""
    m = _NOTE_RULE.search(rec.get("note") or "")
    if not (m and m.group(1) == "S4" and "nosb" in m.group(2)):
        return False
    text = re.sub(r"^@!?U?P\w+\s+", "", str((rec.get("producer") or {}).get("text") or "").strip())
    if not text:
        return False
    opc = text.upper().split(None, 1)[0]
    # A 64-bit convert is a held-source form, not a narrow-XU reader: no XU barrier covers it.
    if any(m in ("F64", "S64", "U64") for m in opc.split(".")[1:]):
        return False
    return opc.split(".", 1)[0] in _XU_ROOTS


def _xu_tail(records: List[dict]) -> str:
    """The XU explanation: ``xucov-unproven`` on every record says nvcc's cover is there but
    unmeasured; otherwise nothing orders the read."""
    xu = [r for r in records if _xu_war_nosb(r)]
    if not xu:
        return ""
    if all("xucov-unproven" in (r.get("note") or "") for r in xu):
        return _XU_TAIL_UNPROVEN
    return _XU_TAIL_NONE


# The step a ktime reader can take on an inserted row; SASS trace has no point selection.
INSERTED_STEP = (
    " Rows marked (inserted) are ktime's own. A wait's pre and post stamps "
    "usually sit by its row; a producer stamp (latency 'total-global', the "
    "default, or 'total') sits right after the row that armed the wait's "
    "scoreboard, which may be far from the wait. points.skip on the wait drops "
    "both (on the producer's row it does not); latency 'exposed' drops producer "
    "stamps; quick mode may help. The entry rows and the exit block cannot be "
    "skipped.")


# What a ktime refusal leaves a reader: the verbs that run the kernel as compiled. SASS trace
# instruments a copy too, so it is not named.
WITHOUT_KTIME = ("\nWithout ktime: run {bench: true} times the kernel as compiled, "
                 "and profile reads NCU's stalls per row (full package only).")


# ``_next_step`` when every named row is the kernel's own: the first clause only, since the
# message ends on PROBE_POINTER and is capped.
_OWN_ROWS = " Every named row is the kernel's own code as compiled"
_OWN_ROWS_STEP = _OWN_ROWS + ", not a ktime capture: a build with other code or flags may time."

# what the pristine waiver did with a refusal whose rows are all the kernel's own. Off, it
# never judged them; on, its first kept pair's verdict is the reason.
_WAIVER_OFF = ("the pristine waiver is off: it judges only unedited compiler "
               "output (a .cu ktime compiles, or a .cubin with --pristine-cubin)")
# The waiver's stock tail after an unreadable row's reason, left out of the clause.
_UNREAD_TAIL = ": nothing that rests on it is waived"
_WAIVER_KEPT_CLIP = 120


def waiver_state(args, fact) -> Optional[dict]:
    """``{"armed": bool[, "kept": str]}`` of an apply-project step: armed when its args carry
    ``--sched-waive-pristine``; ``kept``, the verdict of the first pair the waiver kept. None when
    the args are unknown."""
    if not isinstance(args, (list, tuple)):
        return None
    # --sched-waive-pristine-floors arms it too.
    out: dict = {"armed": any(str(a).startswith("--sched-waive-pristine")
                              for a in args)}
    tiers = [t for t in ((fact or {}).get("waiver_kept") or ())
             if isinstance(t, dict)] if out["armed"] else []
    # A refused pair's verdict first: the reference tier may be kept for a reason naming no pair.
    whys = [t["refused"][0].get("why") for t in tiers
            if t.get("refused") and isinstance(t["refused"][0], dict)]
    whys += [t.get("why") for t in tiers if not t.get("refused")]
    why = next((w for w in whys if w), None)
    if why:
        out["kept"] = _clip(_reason(why), _WAIVER_KEPT_CLIP)
    return out


def _reason(why: str) -> str:
    """A verdict whole but for ``_UNREAD_TAIL``: its other colons carry its cause."""
    why = " ".join(str(why or "").split())
    return why[:-len(_UNREAD_TAIL)] if why.endswith(_UNREAD_TAIL) else why


def _waiver_clause(waiver: Optional[dict]) -> str:
    """What the pristine waiver did, unpunctuated; "" with no state, or armed with no verdict."""
    if not isinstance(waiver, dict):
        return ""
    if not waiver.get("armed"):
        return _WAIVER_OFF
    if waiver.get("kept"):
        return f"the pristine waiver kept them: {waiver['kept']}"
    return ""


def _sentence(text: str) -> str:
    return text if text.endswith("…") else text + "."


# kerneltools' sentence when the edit dropped the kernel's jump tables (sassedit/sched.py
# _dropped_words), its reason up to the period before a "Route:" or the end of its line.
_DROPPED_TABLES = re.compile(
    r"The kernel's jump tables were dropped, so the walk treats their branches as landing "
    r"anywhere: ([^\n]+?)\.(?=\s+Route: |[ \t]*$)", re.M)
_LANDINGS_CLIP = 200
# the shortest reason worth saying; with less room the line points at detail.landings_refusal
_LANDINGS_MIN = 40


def dropped_tables(stderr: str) -> List[str]:
    """The reasons kerneltools' refusal text gives for dropping the kernel's jump tables, once
    each, in order; [] when it gives none."""
    return list(dict.fromkeys(m.strip() for m in _DROPPED_TABLES.findall(stderr or "")))


def _landings_words(landings: Sequence[str], inserted_step: bool, room: int = CAP) -> str:
    """One line saying why the scheduler's CFG walk could not follow the kernel's indirect
    branches: kerneltools dropped its jump tables after the edit, in kerneltools' own
    words, the first reason only (``detail.landings_refusal`` keeps each); "" with none. The
    reason is clipped so the line takes at most ``room`` characters; when even a short reason
    would not fit, the line points at the detail instead, and it is left out when even that
    would not fit."""
    if not landings:
        return ""
    edit = "ktime's edit" if inserted_step else "the edit"
    lead = (f"\nkerneltools dropped the kernel's jump tables after {edit}, so its CFG walk "
            f"treats their branches as landing anywhere")
    more = (f" (+{len(landings) - 1} more in detail.landings_refusal)"
            if len(landings) > 1 else "")
    fit = min(_LANDINGS_CLIP, room - len(lead) - len(more) - 3)
    if fit < _LANDINGS_MIN:
        short = lead + " (detail.landings_refusal says why)."
        return short if len(short) <= room else ""
    why = _clip(str(landings[0]).rstrip(". "), fit)
    return f"{lead}: {_sentence(why + more)}"


def _next_step(records: List[dict]) -> str:
    """The one step a reader can take, by whose rows the records name: an inserted row may be a
    point's capture (``points.skip`` leaves it out), a producer stamp, or entry/exit rows
    every build carries; rows all the kernel's own are its code as compiled."""
    rows = [x for r in records for x in (r.get("producer"), r.get("consumer"))
            if x is not None]
    if any(isinstance(x, dict) and x.get("pc") == "new" for x in rows):
        return INSERTED_STEP
    if rows and all(isinstance(x, dict) and x.get("pc") not in (None, "new")
                    for x in rows):
        return _OWN_ROWS_STEP
    return " detail.blocking lists every record."


def sched_refusal(what: str, records: List[dict], tiers: Sequence[str] = (),
                  pin_violations: Sequence[str] = (), cap: int = CAP,
                  unrecorded: Sequence[str] = (),
                  raised: Sequence[dict] = (),
                  inserted_step: bool = True,
                  waiver: Optional[dict] = None,
                  landings: Sequence[str] = ()) -> str:
    """The message of a scheduler refusal of one build step. ``unrecorded``: tiers that failed
    without records (unknown, not clean); ``raised``: {"tier", "error"} of tiers whose fill
    raised, named first; ``inserted_step`` False leaves out INSERTED_STEP (SASS trace);
    ``waiver`` (``waiver_state``): when every named row is the kernel's own, say what the
    pristine waiver did; ``landings``: kerneltools' reasons for dropping the kernel's
    jump tables, said first in the tail; the probe pointer, the waiver's clause and named records
    past the first give way to that line, and the message keeps the cap."""
    n = len(records)
    errs = [r for r in raised if r.get("error")]
    err_tiers = {r["tier"] for r in errs}
    silent = [t for t in unrecorded if t not in err_tiers]
    known = len(tiers) - len(unrecorded)
    if n:
        noun = "dependency stays" if n == 1 else "dependencies stay"
        why_not = "; ".join(
            x for x in (f"{len(err_tiers)} raised an error" if err_tiers else "",
                        f"{len(silent)} left no record" if silent else "") if x)
        tried = (f" in {known} of {len(tiers)} scheduler tiers tried ({why_not})"
                 if unrecorded or err_tiers else
                 f" in all {len(tiers)} scheduler tiers tried" if len(tiers) > 1
                 else f" in tier {tiers[0]}" if tiers else "")
        head = (f"{what}: the scheduler of record (sass_sched) cannot prove the "
                f"instrumented kernel safe: {n} {noun} uncovered{tried}")
    else:
        head = (f"{what}: the scheduler of record (sass_sched) raised an error in "
                f"{len(err_tiers)} tier(s) and recorded no dependency")
    # The pins are the cause only of pinned scoreboard records; others say their own cause.
    pinned = n and all(r.get("kind") == "scoreboard" for r in records) and not errs
    tail = ("\nktime may not change the kernel's own stalls, barriers or waits "
            "(tier minimal-pin), so it cannot add the cover and refuses."
            if pinned or pin_violations else
            "\nktime refuses rather than run a copy it cannot prove.")
    if inserted_step:
        # ktime's own words ahead of why it stops (SASS trace passes inserted_step False).
        tail = WITHOUT_KTIME + tail
    xu =_xu_tail(records) if pinned else ""
    # the waiver judges scoreboard pairs only (no floor record); ktime's words only, since
    # SASS trace's reader has no ktime flag.
    clause = (_waiver_clause(waiver) if inserted_step and pinned
              and _next_step(records) == _OWN_ROWS_STEP else "")
    with_clause = None
    if xu:
        tail += xu
        if clause:
            with_clause = tail + " " + _sentence(clause[:1].upper() + clause[1:])
    elif n:
        step = _next_step(records)
        if inserted_step and step == _OWN_ROWS_STEP:
            step = _OWN_ROWS + "."
            if clause:
                with_clause = tail + _sentence(_OWN_ROWS + "; " + clause)
        if inserted_step or step != INSERTED_STEP:
            tail += step
    lines = [f"tier {r['tier']} raised {_clip(r['error'], 160)}" for r in errs]
    recs = list(records) + [{"kind": "pin", "note": f"pin audit: {_clip(v, 120)}"}
                            for v in pin_violations]
    head, shared, recs = _shared_head(head, recs)
    # A refusal of one dependency: its rule is the reason, said whole.
    lines += [dep_words(r, why=not shared, clip=len(recs) + len(lines) > 1)
              for r in recs]
    pointer = probe_pointer() if inserted_step else ""
    if landings:
        # Why the CFG walk gave up, at the head of the tail, right after the records it explains.
        # It is the refusal's cause, so it outranks the ways out: its reason gets the room the cap
        # leaves past the head, the first record and the bare tail, and the probe pointer, the
        # waiver's clause and named records past the first give way to it. The cap still holds.
        room = cap - len(_fit(lines[:1], head + ":", tail, len(lines), cap))
        said = _landings_words(landings, inserted_step, room=room)
        tail = said + tail
        if with_clause is not None:
            with_clause = said + with_clause
    if inserted_step:
        # ktime's way out, last and only whole: a message the cap would cut keeps its step.
        if with_clause is not None:
            # the waiver's clause is the nearer step for the kernel's own rows. It may cost
            # a named row past the first (detail.blocking has each) and the pointer goes first,
            # but it never costs the cap (detail.waiver still says it).
            short = _fit(lines, head + ":", with_clause, len(lines), cap)
            if len(short) <= cap:
                msg = _fit(lines, head + ":", with_clause + pointer, len(lines), cap)
                return msg if len(msg) <= cap and _named(msg) >= _named(short) else short
        msg = _fit(lines, head + ":", tail + pointer, len(lines), cap)
        if len(msg) <= cap:
            return msg
    return _fit(lines, head + ":", tail, len(lines), cap)


def _named(msg: str) -> int:
    return msg.count("\n  - ")


def raised_tiers(stderr: str) -> List[dict]:
    """``{"tier", "error"}`` of each tier whose fill raised, from the scheduler's text."""
    out, seen = [], set()
    for tier, err in _RAISED.findall(stderr or ""):
        if tier not in seen:
            seen.add(tier)
            out.append({"tier": tier, "error": err.strip()[:16000]})
    return out


def tool_failure(what: str, stdout: str, stderr: str, cap: int = CAP) -> str:
    """A failed tool step without records: its last output lines (stderr first), duplicates
    dropped, cut on a line boundary, at most ``cap``."""
    head = f"{what} failed:"
    text = (stderr or "").strip() or (stdout or "").strip()
    if (stderr or "").strip() and (stdout or "").strip() and \
            stdout.strip() not in stderr:
        text = stdout.strip() + "\n" + stderr.strip()
    lines: List[str] = []
    for line in text.splitlines():
        if not lines or line != lines[-1]:
            lines.append(line)
    budget = cap - len(head) - 3
    kept: List[str] = []
    used = 0
    for line in reversed(lines):
        if used + len(line) + 1 > budget:
            if not kept:  # one line longer than the budget
                kept.append("…" + line[-(budget - 1):])
            else:
                kept.append("…")
            break
        kept.append(line)
        used += len(line) + 1
    return cap_text(head + "\n" + "\n".join(reversed(kept)), cap)


_CLI_FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9]*(?:-[a-z0-9]+)*\b")


def _cli_flag_words(*texts: str) -> str:
    """One line naming the CLI flags a tool's words offer, which a ktime caller cannot pass."""
    flags = sorted({m.group(0)[:40] for t in texts
                    for m in _CLI_FLAG.finditer(t or "")})
    if not flags:
        return ""
    more = f" (+{len(flags) - 3} more)" if len(flags) > 3 else ""
    return (f"\n{', '.join(flags[:3])}{more}: kbox command-line flags, no "
            "ktime key; ktime never times a copy it could not build whole.")


# THE EDIT FAULT: the assembler's refusal of one row, by its text. A batch step assembles
# only rows ktime wrote (a kernel row keeps its own word), so a refusal with these words is about
# ktime's own edit and never about the kernel's schedule. step_refusal marks it in
# ``detail.reason`` and ``detail.unassembled``, and the build hands it over under the code
# ``ktime_edit_fault`` with edit_fault_words (driver.builder._name_edit_fault).
_NOT_ASSEMBLED = re.compile(r"could not assemble '([^'\n]*)'")
EDIT_FAULT = "edit_fault"


def edit_fault_words(detail: dict) -> str:
    """The line that says whose fault an unassembled row is, for a refusal step_refusal marked."""
    return (f"ktime wrote the row '{detail.get('unassembled')}' itself, and the assembler has no "
            f"encoding for it." + _model.SELF_FAULT_TAIL)


# KernelBox's refusal of a CALL whose moved return point cannot be re-baked.
_CALL_REBAKE = re.compile(r"cannot be re-baked", re.I)
_CALL_ORIGIN = re.compile(r"CALL\S*\s+at\s+origin=(0x[0-9a-fA-F]+)")


def _call_rebake_words(what: str, *texts: str) -> Optional[str]:
    """ktime's one line for a step refused because inserted rows moved a CALL's return point
    KernelBox cannot re-bake, or None (keyed on substance, not wording)."""
    text = "\n".join(t or "" for t in texts)
    if not _CALL_REBAKE.search(text) or "CALL" not in text:
        return None
    m = _CALL_ORIGIN.search(text)
    at = f" (the CALL at {m.group(1)} as compiled)" if m else ""
    why = _proof_reason(text)
    # The proof's reason is actionable; its 0-based rows are the kernel's own, numbered as the
    # SASS pane does.
    proof = (f" (KernelBox's return-address proof: "
             f"{_PROOF_ROW.sub(lambda m: f'row #{int(m.group(1)) + 1}', why)})"
             if why else "")
    return (f"{what}: ktime's timing rows would move a CALL whose return "
            f"point KernelBox cannot re-bake{at}{proof}, so ktime cannot time "
            "this kernel.")


_PROOF_HEAD = "the return-address proof:"
_PROOF_ROW = re.compile(r"\brow (\d+)\b")


def _proof_reason(text: str, cap: int = 240) -> Optional[str]:
    """The reason KernelBox's ``(the return-address proof: ...)`` names (inner parentheses
    kept), capped; None when it names none."""
    k = text.find(_PROOF_HEAD)
    if k < 0:
        return None
    i = k + len(_PROOF_HEAD)
    depth, out = 0, []
    for ch in text[i:]:
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                break
            depth -= 1
        elif ch == "\n":
            break
        out.append(ch)
    why = "".join(out).strip()
    if not why:
        return None
    return why if len(why) <= cap else why[:cap - 3].rstrip() + "..."


def step_refusal(what: str, stdout: str, stderr: str,
                 fact: Optional[dict] = None,
                 origins=None, waiver: Optional[dict] = None,
                 landings: Sequence[str] = ()) -> Tuple[str, Dict]:
    """``(message, detail)`` of a failed kernelbox batch step: the short named form and
    ``detail.blocking`` from scheduler records, else the tail with ``detail.stderr``.
    ``waiver`` (``waiver_state``) is kept in ``detail.waiver`` for the words. ``landings`` (the
    step result's ``landings_refusal``, else the reasons kerneltools' text gives) is kept in
    ``detail.landings_refusal`` and said in one line."""
    records: List[dict] = []
    tiers: List[str] = []
    viol: List[str] = []
    unrecorded: List[str] = []
    errors = raised_tiers(stderr)
    if fact:
        records = records_from_fact(fact, origins)
        tiers = [str(t) for t in fact.get("tiers") or ()]
        viol = [str(v) for v in fact.get("pin_violations") or ()]
        unrecorded = [str(t) for t in fact.get("unrecorded") or ()]
        by_tier = {e["tier"]: e["error"] for e in errors}
        errors = [{"tier": str(t), "error": by_tier.get(str(t))}
                  for t in fact.get("raised") or ()] + [
            e for e in errors if e["tier"] not in (fact.get("raised") or ())]
    fallback = not records and not viol
    if fallback:
        records = records_from_stderr(stderr, origins)
    if not records and not viol and not any(e.get("error") for e in errors):
        call = _call_rebake_words(what, stderr, stdout)
        if call is not None:
            # KernelBox's "re-plan the edit" is for a user's own edit; ktime's reader gets one
            # line and what works without ktime (KernelBox's words stay in detail.stderr).
            return (call + WITHOUT_KTIME,
                    {"step": what, "stderr": (stderr or "")[-16000:],
                     **({"stdout": stdout[-16000:]} if stdout else {})})
        # An edit or tool step's own words: name any CLI flag, then what works without ktime.
        tail = _cli_flag_words(stderr, stdout) + WITHOUT_KTIME
        not_assembled = _NOT_ASSEMBLED.findall(stderr or "")
        return (cap_text(tool_failure(what, stdout, stderr,
                                      cap=max(64, CAP - len(tail))) + tail),
                {"step": what, "stderr": (stderr or "")[-16000:],
                 **({"stdout": stdout[-16000:]} if stdout else {}),
                 **({"reason": EDIT_FAULT, "unassembled": not_assembled[-1]}
                    if not_assembled else {})})
    for r in records:
        if r.get("tiers") == tiers:
            r.pop("tiers")
    detail = {"step": what, "n_blocking": len(records), "blocking": records}
    if errors:
        detail["raised"] = errors
    if fact:
        detail.update(tiers=tiers, free_rows=list(fact.get("free") or ()),
                      pin_violations=viol, unrecorded=unrecorded)
    if fallback:
        # Parsed text, not records: keep its own words too.
        detail["stderr"] = (stderr or "")[-2000:]
    if waiver is not None:
        detail["waiver"] = dict(waiver)
    landings = [str(w) for w in landings or ()] or dropped_tables(stderr)
    if landings:
        detail["landings_refusal"] = landings
    return (sched_refusal(what, records, tiers, viol, unrecorded=unrecorded,
                          raised=errors, waiver=waiver, landings=landings), detail)


def step_refusal_words(detail: dict, inserted_step: bool = True) -> Optional[str]:
    """:func:`step_refusal`'s message rebuilt from ``detail``, or None for another refusal.
    ``inserted_step`` False drops INSERTED_STEP before the cap."""
    if not isinstance(detail.get("blocking"), list) or "step" not in detail:
        return None
    return sched_refusal(str(detail["step"]), detail["blocking"],
                         detail.get("tiers") or (),
                         detail.get("pin_violations") or (),
                         unrecorded=detail.get("unrecorded") or (),
                         raised=detail.get("raised") or (),
                         inserted_step=inserted_step,
                         waiver=detail.get("waiver"),
                         landings=detail.get("landings_refusal") or ())


def row_record(row: int, texts: Sequence[str], origins) -> Optional[dict]:
    """One row as a blocking record names it (``{"row", "pc", "text"}``, with the kernel rows
    around an inserted one)."""
    return _row(row, texts, origins)


# The head of a refusal for waits that only a kernel row could carry (waits.restore).
KERNEL_WAIT_HEAD = "ktime can't keep this kernel's own wait masks"


def kernel_wait_words(rec: dict, bar: int, carrier: Optional[dict] = None,
                      why: str = "no_path", rule: str = "") -> str:
    """One wait ktime can't keep off a kernel row, as a clause: the scoreboard, the row that set
    it, the kernel row it is still pending at, and why no row ktime added carries the wait.
    ``why`` (``waits._walk``): "no_path" (no row of ktime's runs on every path into the kernel
    row), "before" (``carrier``, ktime's row on every path into it, runs before the producer
    sets the scoreboard; None: no row of ktime's does), "bypass" (``carrier`` runs on every path
    into it, but a path from the producer skips it), "breaks" (the wait moved onto ``carrier``
    breaks the verifier's ``rule``), "stands" (the verifier still finds it pending with the
    wait moved onto ``carrier``)."""
    head = (f"scoreboard SB{bar}, set by {_where(rec.get('producer'))}, is still pending at "
            f"{_where(rec.get('consumer'))}")
    own = ", so the wait would have to go on the kernel's own row"
    if why == "before" and carrier is not None:
        return (f"{head}, and the nearest row ktime added on every path into it, "
                f"{_where(carrier)}, runs before SB{bar} is set{own}")
    if why == "before":
        return f"{head}, and no row ktime added runs on every path from the setter to it" + own
    if why == "bypass":
        return (f"{head}, and a path from the setter skips {_where(carrier)}, the nearest row "
                f"ktime added on every path into it{own}")
    if why == "breaks":
        because = (f", because that row would wait too soon after SB{bar} is set"
                   if rule.endswith("fast-wait") else "")
        return (f"{head}, and moving the wait onto {_where(carrier)} breaks the verifier's "
                f"{rule} rule{because}")
    if why == "stands":
        return (f"{head}, and the verifier still finds it pending with the wait moved onto "
                f"{_where(carrier)}")
    return f"{head}, and no row ktime added runs on every path into that row" + own


def kernel_waits_refusal(lines: List[str], cap: int = CAP) -> str:
    """``KERNEL_WAIT_HEAD`` and one sentence for one wait, or a capped list for several."""
    if len(lines) == 1:
        return f"{KERNEL_WAIT_HEAD}: {lines[0]}."
    return _fit(lines, f"{KERNEL_WAIT_HEAD} ({len(lines)} waits):", "", len(lines), cap)


def hazard_record(h, texts: Sequence[str], origins) -> dict:
    """A verify_barriers ``Hazard`` (consumer ``i``, producer ``j``) as a blocking record."""
    j = int(getattr(h, "j", -1))
    return {"kind": "scoreboard", "reg": getattr(h, "reg", None),
            "note": f"uncovered scoreboard dep (verify_barriers {h.rule}): {h.kind}"
                    + (f", {h.note}" if getattr(h, "note", "") else ""),
            "floor": None, "achieved": None,
            "producer": _row(j, texts, origins) if j >= 0 else None,
            "consumer": _row(int(h.i), texts, origins)}
