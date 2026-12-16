"""NOP pads (D145): when the rows between two dependent rows cannot hold a fixed-latency floor (a
stall holds at most 15 cycles; two dependent sm_120a ``HMMA.16816.F32`` need 29), the fill adds NOP rows
before the consumer, only in windows it owns. Callers read them from the ``sched-nop-pads@1`` line."""
from __future__ import annotations

import json

from kerneltools.sassedit import common as _common
from rsi_core.sass_text import never_transfers

# fixed-latency floor records (sass_sched fill_partial / verify_kernel)
PAD_RULES = frozenset({"raw_or_dep", "raw", "waw", "war"})
MAX_STALL = 15
MAX_ROUNDS = 4
MAX_PER_WINDOW = 8
# rows whose issue timing the stall field does not describe
_CONTROL_ROOTS = frozenset({
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT", "BSSY",
    "BSYNC", "BREAK", "WARPSYNC", "BAR", "KILL", "BPT", "YIELD", "NANOSLEEP",
    "RTT", "JCAL", "LEPC"})
# baked addresses a moved row would break (JMP's absolute target is not re-encoded)
_BAKED_ROOTS = frozenset({"CALL", "RET", "LEPC", "BRX", "BRXU", "JMP", "JMX", "JMXU", "JCAL"})


def _root(text: str) -> str:
    """The opcode root; a control row that never transfers (`@!PT RET`, `BRA.U !UPT`) reads NOP, so it
    neither bars a pad nor blocks the plan."""
    parts = text.strip().split()
    if not parts:
        return ""
    op = parts[1] if parts[0].startswith("@") and len(parts) > 1 else parts[0]
    root = op.split(".")[0].rstrip(";")
    if root in _CONTROL_ROOTS and never_transfers(text.strip().rstrip(";"), root):
        return "NOP"
    return root


def branch_targets(texts: list[str]) -> dict[int, int]:
    """Targets of PC-relative rows and absolute JMPs in decoder text."""
    out = {}
    for i, text in enumerate(texts):
        absolute = _common.JMP_ABS_RE.match(text.strip())
        if absolute is not None and _root(text) != "NOP":
            pc = int(absolute.group("target"), 0)
            if pc % 16 == 0:
                out[i] = pc // 16
            continue
        m = _common.PCREL_RE.match(text.strip())
        if m is None or _root(text) == "NOP":
            continue  # a row that never transfers lands nothing
        try:
            disp = int(m.group("target"), 0)
        except ValueError:
            continue
        if disp % 16 == 0:
            out[i] = i + disp // 16
    return out


def pad_plan(records, *, texts: list[str], origins: list[str],
             attrs: list[str], free, explicit,
             stalls: list[int] | None = None, junctions=()) -> dict[int, dict]:
    """``{row: {"n": NOP rows, "windows": [record, ...]}}`` for records only more rows can meet, the pads
    going before ``row``: the consumer, in a window of inserted free rows. ``stalls`` marks exact-audit
    records: padded only where the consumer's predecessor holds ``MAX_STALL``. exact has no floor layer,
    so where it left room it met its own floor (an sm_120a ``CS2R R10, SRZ`` -> ``MOV R16, R10`` window
    once gained a NOP in each of 4 rounds).

    ``junctions``: the rows a dead-run fold marked (junction.JUNCTION). A window of compiler rows that
    crosses one, where the deleted run held more than the 15 cycles a stall holds, gets its pads right
    after the marked row, where the deleted rows were, once that row holds ``MAX_STALL``."""
    from kerneltools.sassedit import attrs as _attrs
    n = len(texts)
    free, explicit = set(free), set(explicit)
    junctions = sorted(set(junctions), reverse=True)
    roots = [_root(t) for t in texts]
    if any(r in _BAKED_ROOTS for r in roots):
        return {}
    landed = set(branch_targets(texts).values())
    plan: dict[int, dict] = {}
    for rec in records or ():
        rule, i, j = rec.get("rule"), rec.get("i"), rec.get("j")
        floor, got = rec.get("floor"), rec.get("achieved")
        if rule not in PAD_RULES or None in (i, j, floor, got):
            continue
        i, j, short = int(i), int(j), int(floor) - int(got)
        if short <= 0 or not (0 <= i < j < n):
            continue
        window = range(i, j + 1)
        if any(k in landed for k in range(i + 1, j + 1)):
            continue
        # the fill must own every row before the consumer; the consumer may be a pinned row, whose word the pads
        # before it leave as written (a pinned HMMA after an unpinned one). A row whose stall alone is
        # pinned (PIN_STALL, a bare {Sn}) keeps its spacing as a whole pinned word does, so no pad goes after
        # it either (the maintainer's ruling of 2026-12-14: the scoreboards being pinned or not never decides that)
        if (any(k not in free or k in explicit or _attrs._attrs_have_pin_stall(attrs[k]) for k in range(i, j))
                or any(origins[k] != "new"
                       or _attrs._attrs_raw_word(attrs[k]) is not None
                       or roots[k] in _CONTROL_ROOTS for k in window)):
            # the window's last junction takes the pads after it; only it may transfer, as a pad after
            # a branch lengthens its fall-through, the path this window's record walks
            at = next((m for m in junctions if i <= m < j), None)
            if at is None or any(roots[k] in _CONTROL_ROOTS for k in window if k != at):
                continue
            if stalls is not None and int(stalls[at]) < MAX_STALL:
                continue
            slot = plan.setdefault(at + 1, {"n": 0, "windows": []})
            slot["n"] = max(slot["n"], min(MAX_PER_WINDOW, -(-short // MAX_STALL)))
            slot["windows"].append({k: rec.get(k) for k in ("rule", "i", "j", "reg", "floor", "achieved")})
            continue
        if stalls is None:
            want = -(-short // MAX_STALL)
        elif int(stalls[j - 1]) < MAX_STALL:
            continue
        else:
            # exact refills a padded window from its consumer back: that row drops to 1 (sm_120a HMMA ->
            # MOV of D: 1 + 15 + 12), the earlier rows keep their stalls, the pads carry the rest
            want = max(1, -(-(int(floor) - (int(got) - int(stalls[j - 1])) - 1) // MAX_STALL))
        want = min(MAX_PER_WINDOW, want)
        slot = plan.setdefault(j, {"n": 0, "windows": []})
        slot["n"] = max(slot["n"], want)
        slot["windows"].append({k: rec.get(k) for k in ("rule", "i", "j", "reg", "floor", "achieved")})
    return plan


def shift_of(plan: dict[int, dict], n: int) -> list[int]:
    """Old row -> new row once ``plan``'s pads are in (index ``n``: the end)."""
    at = sorted(plan)
    shift, acc, k = [], 0, 0
    for row in range(n + 1):
        while k < len(at) and at[k] == row:
            acc += plan[at[k]]["n"]
            k += 1
        shift.append(row + acc)
    return shift


def insert_pads(plan: dict[int, dict], *, words: list[int], origins: list[str],
                attrs: list[str], parallel: tuple = (), nop_word: int,
                texts: list[str]) -> list[int]:
    """Insert the plan's NOPs in place -> their new rows. ``parallel`` lists stay aligned. Every
    PC-relative row keeps its target, and an inserted branch's ``BRTGT=@delta`` anchor moves with it.
    The anchor's fingerprint of its target's text moves too when the pads re-encode that target, a
    branch of its own (one link of a chain of new branches), or the next retarget would refuse it; a
    fingerprint that was already stale stays stale (``attrs._restamped_anchor_sha8``)."""
    from kerneltools.sassedit import attrs as _attrs
    from kerneltools.sassedit import jsonl as _jsonl
    shift = shift_of(plan, len(words))
    new_words = list(words)
    reencoded: set[int] = set()
    for i, t in branch_targets(texts).items():
        if not (0 <= t <= len(words)):
            continue
        new_disp = (shift[t] - shift[i]) * 16
        if new_disp != (t - i) * 16:
            new_words[i] = _jsonl._reencode_pcrel_word(
                texts[i], words[i], new_disp, shift[i] * 16, shift[t] * 16)
            reencoded.add(i)
    new_attrs = list(attrs)
    for i, a in enumerate(attrs):
        anchor = _attrs._attrs_branch_anchor_rel(a)
        if anchor is None:
            continue
        delta, sha8 = anchor
        t = i + delta
        if not (0 <= t <= len(words)):
            continue
        nd = shift[t] - shift[i]
        new_sha8 = sha8
        if t in reencoded:
            from kerneltools.sassedit import text as _text
            old_text, new_text = _text._decode_words([words[t], new_words[t]])
            new_sha8 = _attrs._restamped_anchor_sha8(sha8, old_text, new_text)
        if nd != delta or new_sha8 != sha8:
            new_attrs[i] = _attrs._attrs_with_branch_anchor_rel(a, nd, new_sha8)
    words[:] = new_words
    attrs[:] = new_attrs
    for j in sorted(plan, reverse=True):
        src = next((_attrs._attrs_src(attrs[k]) for k in range(j, -1, -1)
                    if k < len(attrs) and _attrs._attrs_src(attrs[k]) is not None),
                   None)
        pad_attr = _attrs._attrs_with_sched_pending(_attrs._attrs_with_src("", *src) if src else "")
        for _ in range(plan[j]["n"]):
            words.insert(j, nop_word)
            origins.insert(j, "new")
            attrs.insert(j, pad_attr)
            for lst in parallel:
                lst.insert(j, nop_word)
    added: list[int] = []
    for j in sorted(plan):
        added.extend(range(shift[j] - plan[j]["n"], shift[j]))
    return added


def to_edit_layout(fact: dict | None, pads: list[int]) -> dict | None:
    """A ``sched_audit`` fact read on the padded program, put back in the edit's layout (a record on a
    pad keeps the row after it, its consumer)."""
    if not fact or not pads:
        return fact
    import re
    ps = sorted(pads)
    pad_set = set(ps)

    def back(k):
        k = int(k)
        return k - sum(1 for p in ps if p < k)

    out = dict(fact)
    if isinstance(out.get("n"), int):
        out["n"] = out["n"] - len(ps)
    for key in ("free", "explicit"):
        if isinstance(out.get(key), list):
            out[key] = [back(k) for k in out[key] if int(k) not in pad_set]
    recs = []
    for rec in out.get("infeasibilities") or []:
        r = dict(rec)
        for key in ("i", "j"):
            if isinstance(r.get(key), int) and r[key] >= 0:
                r[key] = back(r[key])
        if r.get("text"):
            r["text"] = re.sub(
                r"((?:producer|consumer) \[)(\d+)(\])",
                lambda m: "%s%d%s" % (m.group(1), back(m.group(2)), m.group(3)),
                str(r["text"]))
        recs.append(r)
    if "infeasibilities" in out:
        out["infeasibilities"] = recs
    if isinstance(out.get("changes"), list):
        out["changes"] = [dict(c, row=back(c["row"])) if "row" in c else c for c in out["changes"]]
    out["nop_pads"] = ps
    return out


# ``sched-nop-pads@1 {"kernel": NAME, "rows": [...]}``, rows in the shipped layout
REPORT_TAG = "sched-nop-pads@1"


def report_line(kernel: str, rows: list[int]) -> str:
    """apply-project's line for a padded kernel, so SASS Trace's copy can account for every row."""
    return REPORT_TAG + " " + json.dumps(
        {"kernel": str(kernel), "rows": sorted(int(r) for r in rows)},
        sort_keys=True)


# ``sched-audit@1 {"kernel", "findings", "rows" (lowest 16), "all_rows", "unchanged", "unchanged_rows"}``:
# windows exact's audit left below nvidia_mimicry after padding, or ``"error"`` when it could not run (ktime
# refuses an inserted branch consumer). ``unchanged`` counts the findings the mixed mode's labeller
# calls "compiled": a straight-line window that is the input's own rows bit for bit, with the control flow
# kept (sass_sched/ownership.py) and no row whose word may change before it ships (sched.audit_owner). They
# are ptxas's own when the input is the compiler's output
AUDIT_TAG = "sched-audit@1"


def audit_line(kernel: str, audit: dict, owner=None) -> str:
    """apply-project's line for an exact build whose audit kept findings. ``owner`` labels one record
    "compiled" or "yours" (sched.audit_owner). With it the line adds ``unchanged``, the number of
    "compiled" findings, and ``unchanged_rows``, their consumer rows. The line never names a finding
    "yours", because the labeller says that of every record it cannot vouch for, ptxas's own scoreboard
    and loop-carried records among them."""
    recs = audit.get("infeasibilities") or []
    rows = sorted({int(r["j"]) for r in recs if isinstance(r.get("j"), int) and r["j"] >= 0})
    rec = {"kernel": str(kernel), "findings": len(recs), "rows": rows[:16], "all_rows": rows}
    if owner is not None:
        same = [r for r in recs if owner(r) == "compiled"]
        rec["unchanged"] = len(same)
        rec["unchanged_rows"] = sorted({int(r["j"]) for r in same})
    if audit.get("error"):
        rec["error"] = str(audit["error"])[:300]
    return AUDIT_TAG + " " + json.dumps(rec, sort_keys=True)
