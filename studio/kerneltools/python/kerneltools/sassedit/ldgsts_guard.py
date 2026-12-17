"""The LDGSTS fill check on the sm_120 family: an STS then an LDGSTS to the same shared address can
leave the STS's value unless a never-executed ``@!PT LDS RZ, [RZ]`` sits between. It mirrors
verify_schedule.ldgsts_fill_violations on the verifier's CFG; only pairs the input lacked refuse
(SASS_EDITING.md "The LDGSTS guard")."""
from __future__ import annotations

import json
import re

from rsi_core.sass_memory import (LDGSTS_FILL_ARCHES as FILL_ARCHES, LDGSTS_SMEM_STORES as STORES,
                                  ldgsts_fill_applies as applies)
from rsi_core.sass_text import may_fall_through, never_runs, never_transfers

FILLER = "@!PT LDS RZ, [RZ]"
_TRANSFERS = frozenset({"BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU"})
# rows that never fall through unless conditional
_ENDS = _TRANSFERS | {"EXIT", "RET", "KILL"}
# rows after which a block starts (analyze_deps CTRL_FLOW)
_CTRL_FLOW = _ENDS | {"CALL", "BREAK", "WARPSYNC", "NANOSLEEP", "YIELD", "BAR", "BSYNC"}
# transfers to a label the text resolves
_DIRECT = frozenset({"BRA", "JMP"})
WHY = ("the LDGSTS fill rule: a shared-memory store reaches the LDGSTS with no "
       "never-executed `%s` row between them, so on sm_120 the store can land over "
       "the copy (a NOP or a stall does not replace the row)" % FILLER)


def _norm(text):
    t = str(text or "").split(";;")[0].strip().rstrip(";").strip()
    return " ".join(t.replace(".reuse", "").split())


def _root(text):
    """The opcode root; a control row that never transfers (`BRA.U !UPT`, `@!PT RET`) is a NOP: no edge,
    no store."""
    toks = _norm(text).split()
    if toks and toks[0].startswith("@"):
        toks = toks[1:]
    root = toks[0].split(".")[0] if toks else ""
    if root in _CTRL_FLOW | {"CALL", "RET", "BSSY"} and never_transfers(_norm(text), root):
        return "NOP"
    return root


def is_filler(text):
    return _norm(text).replace(", ", ",") == FILLER.replace(", ", ",")


def reaching(texts, targets=None, arch=None):
    """``{LDGSTS row: {store rows}}`` reaching each LDGSTS with no filler between. ``targets``: {row:
    target row} of every resolved label. Empty off FILL_ARCHES."""
    if not applies(arch) or not any(_root(t) == "LDGSTS" for t in texts):
        return {}
    n = len(texts)
    targets = {i: t for i, t in (targets or {}).items() if 0 <= t < n}
    roots = [_root(t) for t in texts]
    never = [never_runs(_norm(t)) for t in texts]
    preds = [set() for _ in range(n)]
    leaders = {0}
    for i in range(n):
        if roots[i] in _CTRL_FLOW and i + 1 < n:
            leaders.add(i + 1)
        if roots[i] in _TRANSFERS | {"CALL"} and i in targets:
            leaders.add(targets[i])
    bssy = [targets.get(i) for i in range(n) if roots[i] == "BSSY" and not never[i]]
    opaque = []
    for i, t in enumerate(texts):
        if i + 1 < n and (never[i] or roots[i] not in _ENDS or may_fall_through(_norm(t))):
            preds[i + 1].add(i)  # a CALL returns below itself
        r = roots[i]
        if never[i]:
            continue
        if r in _DIRECT or r == "CALL":
            if i in targets:
                preds[targets[i]].add(i)
            else:
                opaque.append(i)  # unresolved, or a register CALL
        elif r in _TRANSFERS or r == "RET":
            opaque.append(i)
        elif r == "BSYNC":
            if bssy and None not in bssy:
                for d in bssy:
                    preds[d].add(i)
            else:
                opaque.append(i)
    for o in opaque:
        for d in leaders:
            preds[d].add(o)
    store = [not never[k] and roots[k] in STORES
             and not (roots[k] == "CALL" and k in targets) for k in range(n)]
    out = {}
    for j in range(n):
        if roots[j] != "LDGSTS" or never[j]:
            continue
        seen, todo, hits = set(), list(preds[j]), set()
        while todo:
            k = todo.pop()
            if k in seen:
                continue
            seen.add(k)
            if is_filler(texts[k]):
                continue
            if store[k]:
                hits.add(k)
            todo.extend(preds[k])
        if hits:
            out[j] = hits
    return out


def _why(texts, j, k):
    return ("LDGSTS at row %d: the store at row %d (%s) reaches it with no %s row "
            "between them" % (j, k, _norm(texts[k]), FILLER))


def findings(texts, targets=None, arch=None):
    """``[(ldgsts row, store row, why)]``, with the lowest such store row."""
    return [(j, min(ks), _why(texts, j, min(ks)))
            for j, ks in sorted(reaching(texts, targets, arch).items())]


def program(path):
    """``(texts, targets, origins)`` of a .sass.jsonl program; origin ``"new"`` for an added row."""
    texts, origins, label_row, wants = [], [], {}, {}
    with open(path) as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if "_format" in row:
                continue
            for name in row.get("labels") or ():
                label_row[name] = len(texts)
            if row.get("target"):
                wants[len(texts)] = row["target"]
            texts.append(str(row.get("s", "")))
            o = row.get("old_pc")
            origins.append("new" if o in (None, "", "new") else "0x%x" % int(str(o), 0))
    targets = {i: label_row[t] for i, t in wants.items() if t in label_row}
    return texts, targets, origins


def program_arch(path):
    """The arch in a .sass.jsonl header's schema path, or None."""
    with open(path) as f:
        for raw in f:
            if raw.strip():
                m = re.search(r"\bsm_\d+[a-z]?\b", str(json.loads(raw).get("_schema") or ""))
                return m.group(0) if m else None
    return None


_LABEL_RE = re.compile(r"^\s*(\.?L\w*):")
_ROW_RE = re.compile(r"/\*([0-9a-fA-F]{4,})\*/\s+(.*?)\s*;")
_REF_RE = re.compile(r"`\((\.?L\w*)\)")


def listing(sass):
    """``(texts, targets)`` of an ``nvdisasm -c`` listing; empty unless row ``i`` sits at ``16 * i``."""
    texts, label_row, wants = [], {}, {}
    for line in (sass or "").splitlines():
        m = _LABEL_RE.match(line)
        if m:
            label_row[m.group(1)] = len(texts)
            continue
        m = _ROW_RE.search(line)
        if not m:
            continue
        if int(m.group(1), 16) != 16 * len(texts):
            return [], {}
        r = _REF_RE.search(m.group(2))
        if r:
            wants[len(texts)] = r.group(1)
        texts.append(m.group(2))
    return texts, {i: label_row[t] for i, t in wants.items() if t in label_row}


def pc_targets(texts):
    """``{row: target row}`` of rows whose PC-relative operand is an absolute pc, row ``i`` at ``16 *
    i``."""
    from kerneltools.sassedit import common as _common
    n, out = len(texts), {}
    for i, t in enumerate(texts):
        m = _common.PCREL_RE.match(str(t or "").strip())
        if m is None:
            continue
        try:
            pc = int(m.group("target"), 0)
        except ValueError:
            continue  # a label: unresolved
        if pc % 16 == 0 and 0 <= pc // 16 < n:
            out[i] = pc // 16
    return out


def has_ldgsts(texts):
    return any(_root(t) == "LDGSTS" for t in texts)


def new_findings(before, after, origin_of, arch):
    """``[(LDGSTS row, why)]`` of pairs in ``after`` that ``before`` lacked; ``origin_of`` maps a row
    back, None for a new row."""
    base = reaching(*before, arch=arch)
    out = []
    for j, ks in sorted(reaching(*after, arch=arch).items()):
        old = base.get(origin_of(j), set()) if origin_of(j) is not None else set()
        new = sorted(k for k in ks if origin_of(k) is None or origin_of(k) not in old)
        if new:
            out.append((j, _why(after[0], j, new[0])))
    return out


def fix_line(why):
    """One finding and its fix on one line."""
    return "%s; fix: keep or add `%s` rows between them (ptxas puts three directly before " \
        "the LDGSTS)" % (why, FILLER)


def gate(new, *, allow_hazard, out=None, mcp=False):
    """Refuse the new findings (ValueError of kind ``hazard``, the first line the fix) unless
    ``allow_hazard``, then return them as lines. ``mcp``: name the MCP key, not a CLI flag."""
    lines = [w for _i, w in new]
    if not lines:
        return []
    if allow_hazard is True:
        how = "allow_hazard=true" if mcp else "--allow-hazard"
        return ["HAZARD (written anyway, %s): " % how + ln for ln in lines]
    exc = ValueError(
        "refused: %s%s\nthe edit breaks %s (%d LDGSTS); nothing written%s:\n  %s\nKeep (or "
        "add) `%s` rows between the store and the LDGSTS (ptxas puts three directly before "
        "the LDGSTS); %s writes it anyway"
        % (fix_line(lines[0]), " (+%d more below)" % (len(lines) - 1) if len(lines) > 1 else "",
           WHY, len(lines), " to %s" % out if out else "", "\n  ".join(lines), FILLER,
           "allow_hazard=true" if mcp else "--allow-hazard (MCP: allow_hazard=true)"))
    exc.kind = "hazard"  # common.refusal's kind, without the import
    raise exc


def flag_check(report, new):
    """Mark ``new`` findings ``short`` on a text-edit --check report and count them."""
    report["ldgsts_guard"] = [{"idx": i, "why": w} for i, w in new]
    if not new or not report.get("ok"):
        return report
    rows = report.get("rows") or []
    for i, w in new:
        if 0 <= i < len(rows):
            r = rows[i]
            if r.get("verdict") in ("ok", "unset", "over"):
                r["verdict"] = "short"
            r.setdefault("why", []).append(w + " — " + WHY)
    sm = report.get("summary") or {}
    counts = {}
    for r in rows:
        counts[r.get("verdict")] = counts.get(r.get("verdict"), 0) + 1
    for k in ("ok", "short", "over", "illegal", "unset"):
        if k in sm and sm[k] is not None:  # a null over stays unknown (sched_check.scheduler_answer)
            sm[k] = counts.get(k, 0)
    if sm.get("verdict") != "illegal":  # the worst verdict wins
        sm["verdict"] = "short"
    report["summary"] = sm
    return report
