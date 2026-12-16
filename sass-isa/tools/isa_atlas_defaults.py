"""Fill only unwritten inline operands, keeping a line the assembler accepts.

Zero is the preferred register base and immediate. A head can require another
value (for example an IMAD alias), so each simplification is checked against
the same assembler that serves the viewer. Nothing is cached here.
"""
from __future__ import annotations

import re

from isa_atlas_forms import _align_sample, _split_head, _split_top
from isa_atlas_resolve import _rs_fit_text

_REG = re.compile(r"\b(UR|R|UP|P)\d+\b")
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![\w.])")


def _preferred(text, sentinels=True):
    text = text.replace(".reuse", "")
    text = _REG.sub(lambda m: ({"P": "PT", "UP": "UPT"}.get(m[1], m[1] + "0")
                               if sentinels else m[1] + "0"), text)
    text = re.sub(r"(?<![\w.])[-+]?(?:INF|QNAN|NAN)(?![\w.])", "0", text)
    return re.sub(r"\+0(?=\])", "", _NUMBER.sub("0", text))


def fill_defaults(result, doc, assemble):
    """Add target.defaults for missing slots of the resolved form, or a reason.

    assemble(text) returns the viewer's {ok, sass, ...} verdict. Written inline
    references are read through only for this check, and are returned verbatim.
    The selected form and head never change to make a default fit.
    """
    target = result.get("target")
    if result.get("context") != "inline" or not target:
        return result
    form = next(f for f in doc["forms"] if f["id"] == target["form_id"])
    ops = [o for o in form["operands"] if not o["never"]]
    written = {s["slot"]: s["text"] for s in target["slots"]}
    if len(written) != len(result["written"]["operands"]):
        return result
    guard = _rs_fit_text(result["written"]["guard"], "inline", {})

    def failure(verdict=None, error=None):
        verdict = verdict or {}
        target["defaults_error"] = error or verdict.get("error", "No valid defaults for this form.")
        kind = verdict.get("kind")
        target["defaults_error_kind"] = ("unfinished" if error else
                                         kind if kind in ("refused", "fails", "unchecked", "unfinished") else "unchecked")

    def accepted(verdict):
        if verdict.get("ok") is not True:
            return False
        if verdict.get("ur_range"):
            verdict.update(kind="refused", error=verdict["ur_range"].get("advice", "A uniform register is past the silicon limit."))
            return False
        if verdict.get("vk") != target["form"]:
            verdict["error"] = f"Defaults assemble as {verdict.get('vk')}, but the selected form is {target['form']}."
            verdict["kind"] = "unfinished"
            return False
        return True

    combo = next((c for c in doc["combos"] if c["id"] == target["combo"]), {})
    samples = [e["sass"] for e in combo.get("examples", [])]
    samples.append(form.get("sample") or "")
    typed = result['written'].get('head', '').upper().split('.')
    wanted = target['head'].upper().split('.')
    same_head = typed[0] == wanted[0] and sorted(typed[1:]) == sorted(wanted[1:])
    without_examples = bool(target.get('seen') and same_head and not combo.get('examples'))
    if without_examples:
        # A nearby observed head can hold a required literal that the form's
        # sample lacks (IMAD.IADD and IMAD.SHL share a form with IMAD.MOV).
        mine = {v for v in combo.get('vals', []) if v}
        nearby = [c for c in doc['combos'] if c.get('examples') and form['id'] in c.get('forms', {})
                  and len(mine ^ {v for v in c.get('vals', []) if v}) == 1]
        nearby.sort(key=lambda c: c['forms'][form['id']], reverse=True)
        samples.extend(e['sass'] for c in nearby[:4] for e in c['examples'])
    aligned = []
    for sample in samples:
        _guard, _head, rest = _split_head(sample)
        row = _align_sample(_split_top(rest.replace(".reuse", "")), [o["kind"] for o in ops])
        if row is not None and row not in aligned:
            aligned.append(row)
    if without_examples:
        seed = [o.get('text') for o in ops]
        if all(isinstance(t, str) and t for t in seed) and seed not in aligned:
            aligned.append(seed)
    if not aligned:
        if any(not o["cond"] and o["label"] not in written for o in ops):
            failure(error="This form has no printable operand sample.")
        return result
    # A printed sample distinguishes absent optional predicates from missing
    # required operands. A written optional operand always stays present.
    missing = {o["label"] for j, o in enumerate(ops)
               if o["label"] not in written and any(row[j] is not None for row in aligned)}
    if not missing:
        if not written:
            verdict = assemble(" ".join(t for t in (guard, target["head"]) if t))
            if not accepted(verdict):
                failure(verdict)
        return result
    head = target["head"]
    last = None

    def check(values):
        nonlocal last
        line = " ".join(t for t in (guard, head, ", ".join(
            _rs_fit_text(written.get(o["label"], values[j]), "inline", {})
            for j, o in enumerate(ops) if o["label"] in written or values[j] is not None)) if t)
        last = assemble(line)
        return accepted(last)

    picked = None
    for row in aligned:
        choices = [[None if t is None else _preferred(t, sentinels) for t in row]
                   for sentinels in (True, False)]
        for preferred in choices:
            if check(preferred):
                picked = preferred
                break
        if picked is not None:
            break
        if check(row):
            picked = row[:]
            for j, o in enumerate(ops):
                if o["label"] in written or row[j] is None:
                    continue
                for preferred in choices:
                    if preferred[j] == picked[j]:
                        break
                    trial = picked[:]
                    trial[j] = preferred[j]
                    if check(trial):
                        picked = trial
                        break
            break
    if picked is None:
        failure(last)
        return result
    target["defaults"] = [{"slot": o["label"], "text": picked[j]}
                          for j, o in enumerate(ops) if o["label"] in missing and picked[j] is not None]
    result["info"] = [i for i in result["info"] if i["kind"] != "operands"]
    return result
