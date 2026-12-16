"""X-ray explain core: routing candidate analysis and per-bit ownership for one 128-bit instruction
(/api/explain).

Candidate qualification mirrors tools/variant_resolve.py (itself in lockstep with regen-rs
resolver.rs) but re-walks the clauses to say why a candidate lost; every verdict and the winner are
cross-checked against variant_resolve and any disagreement is surfaced (mirror_mismatch,
mirror.agrees), not absorbed. `ic` is the plain 128-bit integer; windows are LSB-first as
schema_decode.bit_field. Engine-free: rendering is injected by serve.py.
"""
from __future__ import annotations

import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_THIS)
for _p in (_REPO, os.path.join(_REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import variant_resolve as VR  # noqa: E402  -- the sanctioned routing mirror
import viewerstore as VS  # noqa: E402  -- the schema store's opcode prefilter
from schema_decode import (  # noqa: E402  -- THE bit accessor + flag sigils
    bit_field,
    PRE_MODIFIER_FLAGS,
)

BIT_WIDTH = 128


def _win_val(ic: int, wins) -> int:
    v = 0
    shift = 0
    for st, ln in wins:
        v |= bit_field(ic, st, ln) << shift
        shift += ln
    return v


# Candidate analysis: every variant sharing the IC's value in its own opcode window, with rank
# components and elimination reasons.

_RW_SET_SAMPLE = 12


def _reserved_detail(v: dict, ic: int):
    """(violation_count, [window detail]) over reserved_bits: the rank's second component plus per-
    window evidence."""
    viol = 0
    detail = []
    for rb in v.get("reserved_bits") or []:
        st = rb.get("start", 0)
        ln = rb.get("len", 0)
        want = rb.get("value", 0)
        got = bit_field(ic, st, ln)
        bad = got != want
        viol += 1 if bad else 0
        detail.append({"start": st, "len": ln, "expected": want,
                       "got": got, "violated": bad})
    return viol, detail


def _all_conditions(v: dict, ic: int) -> list:
    """Every routing gate the variant declares, met or unmet for `ic`, in resolver order
    (opcode_parts, routing_disqualify, route_when); reserved_bits only rank. The one copy of the
    clause semantics; _gate_verdict derives reasons and specificity from it."""
    out = []
    for part in v.get("opcode_parts") or []:
        if "value" not in part:
            continue
        st, ln = part.get("start", 0), part.get("len", 0)
        got = bit_field(ic, st, ln)
        out.append({"kind": "opcode_part", "start": st, "len": ln,
                    "expected": part["value"], "got": got,
                    "role": part.get("role"), "met": got == part["value"]})
    for c in v.get("routing_disqualify") or []:
        if isinstance(c, dict):
            fld = c.get("field")
            if not fld:
                continue
            got = bit_field(ic, fld[0], fld[1])
            if "equals" in c:
                fired, mode, val = got == c["equals"], "equals", c["equals"]
            elif "not_equals" in c:
                fired, mode, val = got != c["not_equals"], "not_equals", c["not_equals"]
            else:
                fired, mode, val = got != 0, "nonzero", None
            out.append({"kind": "routing_disqualify", "field": [fld[0], fld[1]],
                        "mode": mode, "value": val, "got": got, "met": not fired})
        elif isinstance(c, (list, tuple)) and len(c) == 2:
            got = bit_field(ic, c[0], c[1])
            out.append({"kind": "routing_disqualify", "field": [c[0], c[1]],
                        "mode": "nonzero", "got": got, "met": got == 0})
    for clause, c in enumerate(v.get("route_when") or []):
        if not isinstance(c, dict):
            continue
        fld = c.get("field")
        if not fld:
            continue
        if isinstance(fld[0], (list, tuple)):
            wins, got, shift = [list(w) for w in fld if len(w) == 2], 0, 0
            for w in fld:
                if len(w) == 2:
                    got |= bit_field(ic, w[0], w[1]) << shift
                    shift += w[1]
        elif len(fld) == 2:
            wins, got = [[fld[0], fld[1]]], bit_field(ic, fld[0], fld[1])
        else:
            continue
        vset = c.get("value_in")
        if vset is None:
            continue
        sample = sorted(x for x in vset if isinstance(x, int))[:_RW_SET_SAMPLE]
        out.append({"kind": "route_when", "clause": clause, "windows": wins, "got": got,
                    "value_set_size": len(vset), "value_set_sample": sample,
                    "met": got in vset})
    return out


def _reason_from_condition(c: dict) -> dict:
    """The elimination-reason dict for one unmet condition row, in the shapes analyze_candidates has
    always shipped (a nonzero-mode disqualify reason has no `value` key)."""
    if c["kind"] == "opcode_part":
        return {"type": "opcode_part",
                "start": c["start"], "len": c["len"],
                "expected": c["expected"], "got": c["got"],
                "role": c["role"]}
    if c["kind"] == "routing_disqualify":
        out = {"type": "routing_disqualify",
               "field": list(c["field"]), "mode": c["mode"]}
        if c["mode"] != "nonzero":
            out["value"] = c["value"]
        out["got"] = c["got"]
        return out
    # The clause index keeps two clauses over the same windows apart.
    return {"type": "route_when", "clause": c["clause"],
            "windows": [list(w) for w in c["windows"]], "got": c["got"],
            "value_set_size": c["value_set_size"],
            "value_set_sample": list(c["value_set_sample"])}


def _gate_verdict(conditions: list):
    """(specificity, reason | None): the first unmet row in resolver order is the reason the
    sequential gates would report."""
    spec = 0
    reason = None
    for c in conditions:
        if c["kind"] == "opcode_part":
            spec += c["len"]
        if reason is None and not c["met"]:
            reason = _reason_from_condition(c)
    return spec, reason


def _routing_disqualify_reason(v: dict, ic: int):
    """First firing routing_disqualify clause as a reason, else None; for callers probing this gate
    alone."""
    for c in _all_conditions(v, ic):
        if c["kind"] == "routing_disqualify" and not c["met"]:
            return _reason_from_condition(c)
    return None


def analyze_candidates(schema: dict, ic: int) -> dict:
    """Every variant whose opcode window matches `ic`, qualified (rank components) or eliminated
    (first reason) -> {candidates, winner_vk, mirror_vk, mirror_agrees, decision, control_veto}. Qualified by
    rank first, then eliminated in file order; each verdict and the winner are cross-checked
    against variant_resolve."""
    qualified = []
    eliminated = []
    variants = schema.get("variants") or {}
    if VS.is_native(variants):
        # only the variants whose opcode `ic` may hold are read (each keeps its file index), and the
        # resolver's checks below run on them alone, which rank them as on the whole schema
        cands = VS.opcode_candidates(variants, ic)
        view = VS.subset(schema, [vk for _idx, vk in cands], keep=("control_legality",))
    else:   # LEGACY: the legacy store's plain schema, scanned whole
        cands, view = list(enumerate(variants)), schema
    for idx, vk in cands:
        v = view["variants"][vk]
        op = v.get("opcode") or {}
        if "value" not in op:
            continue
        if bit_field(ic, op.get("start", 0), op.get("len", 0)) != op["value"]:
            continue
        rec = {
            "vk": vk,
            "ins_key": v.get("ins_key") or vk,
            "base_name": v.get("base_name"),
            "file_idx": idx,
            "gold_rows": v.get("gold_rows", 0),
            "opcode": {"start": op.get("start", 0), "len": op.get("len", 0),
                       "value": op["value"]},
        }
        rec["conditions"] = conds = _all_conditions(v, ic)
        # One clause walk per candidate gives the reason and the specificity.
        score, reason = _gate_verdict(conds)
        # Cross-check only the gate the recorded reason implies: a candidate failing an earlier gate
        # may also fail a later one, and asserting otherwise would flag a phantom disagreement.
        if reason is None:
            mirror_ok = (not VR.routing_disqualified(v, ic)
                         and VR.route_when_qualified(v, ic))
        elif reason["type"] == "routing_disqualify":
            mirror_ok = VR.routing_disqualified(v, ic)
        elif reason["type"] == "route_when":
            mirror_ok = not VR.route_when_qualified(v, ic)
        else:
            mirror_ok = bit_field(ic, reason["start"], reason["len"]) \
                == reason["got"] != reason["expected"]
        if not mirror_ok:
            rec["mirror_mismatch"] = True
        if reason is not None:
            rec["qualified"] = False
            rec["eliminated_by"] = reason
            eliminated.append(rec)
            continue
        viol, rsv_detail = _reserved_detail(v, ic)
        rec["qualified"] = True
        rec["eliminated_by"] = None
        rec["rank"] = {
            "specificity": score,
            "reserved_violations": viol,
            "gold_rows": rec["gold_rows"],
            "file_idx": idx,
        }
        rec["reserved_violated_windows"] = [
            [d["start"], d["len"]] for d in rsv_detail if d["violated"]]
        # Resolver key order; gold_rows is display-only since Gen4.
        rec["_key"] = (-viol, score, -idx)
        qualified.append(rec)
    qualified.sort(key=lambda r: r["_key"], reverse=True)
    for r in qualified:
        del r["_key"]
    winner_vk = qualified[0]["vk"] if qualified else None
    # A schema's control_legality table vetoes the winner, as the router does: the word then
    # routes nowhere, and no sibling catches it.
    control_veto = None
    veto = VR.control_veto(view)
    if winner_vk is not None and veto is not None:
        rule = veto(winner_vk, view["variants"][winner_vk], ic)
        if rule is not None:
            control_veto = {"vk": winner_vk, "rule": rule}
            winner_vk = None
    # Which rank component decided the win, observational only: the first component where the winner
    # differs from the best other qualifier (file_idx is unique). Eliminated candidates are not
    # opponents.
    decision = None
    if control_veto is not None:
        pass                        # nothing won
    elif len(qualified) == 1:
        decision = {"decided_by": "only_candidate",
                    "against_vk": None, "margin": None}
    elif qualified:
        wr, rr = qualified[0]["rank"], qualified[1]["rank"]
        for name, comp in (("reserved", "reserved_violations"),
                           ("specificity", "specificity"),
                           ("file_order", "file_idx")):
            if wr[comp] != rr[comp]:
                decision = {"decided_by": name,
                            "against_vk": qualified[1]["vk"],
                            "margin": [wr[comp], rr[comp]]}
                break
    mirror_v = VR.build_resolver(view)(ic)
    mirror_vk = None
    if mirror_v is not None:
        for k, v in (view.get("variants") or {}).items():
            if v is mirror_v:
                mirror_vk = k
                break
    return {
        "candidates": qualified + eliminated,
        "winner_vk": winner_vk,
        "mirror_vk": mirror_vk,
        "mirror_agrees": mirror_vk == winner_vk,
        "decision": decision,
        "control_veto": control_veto,
    }


# The one forced-decode budget for &oracle mode (serve.py and tools/explain_ic.py): reused routed
# texts count toward it. Overflow sets forced_truncated and makes the adjudication incomplete.
FORCED_DECODE_CAP = 64


def force_decode_candidates(cands: list, variants: dict, render,
                            cap: int = FORCED_DECODE_CAP) -> tuple:
    """&oracle mode: give candidates a `forced_text` (ic rendered as if each variant owned it)
    within the total budget `cap` -> (truncated, failures). Mutates candidate dicts, never their
    routing verdicts."""
    truncated = False
    failures = 0
    budget = cap
    for c in cands:
        if budget <= 0:
            truncated = True
            break
        budget -= 1
        if c.get("text") is not None:
            c["forced_text"] = c["text"]
            continue
        if c.get("text_error"):
            c["forced_text"] = None
            c["forced_error"] = c["text_error"]
            failures += 1
            continue
        v = variants.get(c["vk"])
        if v is None:
            c["forced_text"] = None
            c["forced_error"] = "variant missing from schema"
            failures += 1
            continue
        try:
            c["forced_text"] = render(v)
        except Exception as e:
            c["forced_text"] = None
            c["forced_error"] = f"{type(e).__name__}: {e}"
            failures += 1
        if not c.get("qualified"):
            c["forced"] = True
    return truncated, failures


def adjudication_completeness(cands: list, n_total: int,
                              table_truncated: bool, forced_truncated: bool,
                              norm_ok: bool = True) -> dict:
    """`complete` only when every candidate sharing the opcode window was rendered and compared; a
    "matches no candidate" claim is honest only then (`incomplete_reason` otherwise)."""
    compared = sum(1 for c in cands if "oracle_match" in c)
    failures = sum(1 for c in cands if c.get("forced_error"))
    reasons = []
    if table_truncated:
        reasons.append("candidate table truncated")
    if forced_truncated:
        reasons.append(f"forced-decode cap ({FORCED_DECODE_CAP})")
    if failures:
        reasons.append(f"{failures} render failure"
                       + ("s" if failures != 1 else ""))
    if not norm_ok:
        reasons.append("normalizer unavailable")
    complete = compared == n_total and not reasons
    if not complete and not reasons:
        reasons.append("not every candidate was compared")
    out = {"compared": compared, "total_candidates": n_total,
           "complete": complete, "forced_cap": FORCED_DECODE_CAP}
    if not complete:
        out["incomplete_reason"] = "; ".join(reasons)
    return out


def adjudicate_oracle(cands: list, oracle_text: str, norm) -> "str | None":
    """Set `oracle_match` on every rendered candidate and return the first matching vk (winner
    first), or None. `norm` must be the audit normalizer (rsi_core.sass_text.norm_sass), injected
    so the codebase keeps one."""
    target = norm(oracle_text)
    agrees = None
    for c in cands:
        t = c.get("forced_text")
        if t is None:
            t = c.get("text")
        if t is None:
            continue
        c["oracle_match"] = norm(t) == target
        if c["oracle_match"] and agrees is None:
            agrees = c["vk"]
    return agrees


# Per-bit ownership for the winning variant.

def _pred_text(p: dict, val: int) -> str:
    """4-bit guard: bits 0..2 register, top bit negate; register 7 is PT/UPT."""
    ln = p.get("len", 0)
    kind = "UP" if p.get("kind") == "UP" else "P"
    if ln < 2:
        return f"raw {val}"
    reg = val & ((1 << (ln - 1)) - 1)
    neg = (val >> (ln - 1)) & 1
    tname = f"{kind}T" if reg == (1 << (ln - 1)) - 1 else f"{kind}{reg}"
    if not neg and tname.endswith("T"):
        return f"@{tname} — unguarded (always executes)"
    return f"@{'!' if neg else ''}{tname}"


# Stands in for a schema's control_code.fields, so it keeps the schema's names: `r-bar` [110,3]
# is the write barrier and `w-bar` [113,3] the read barrier (app/kernel.js CTRL_BITS, the
# engine's control_word), as viewer/ctrlword.mjs explains. The fallback rule is the same too.
_DEFAULT_CTRL_FIELDS = {
    "b-mask": [116, 6],
    "r-bar": [110, 3],
    "reuse": [122, 4],
    "stall": [105, 4],
    "w-bar": [113, 3],
    "y": [109, 1],
}


def bit_ownership(schema: dict, v: "dict | None", ic: int,
                  render_operand=None) -> dict:
    """{fields, bits} for `ic` under winning variant `v` (None: only control-code fields claim
    bits).

    fields: [{id, cat, label, windows, value, value_hex, text, expected, violated, op_index, role,
    note}]; bits: 128 x {b, v, f, viol?, claims?}. Paint order, later wins the primary owner:
    control, reserved, modifier groups, operand windows, sub-operands, operand groups, operand
    flags, variant flags, predicate, opcode parts (the client bit editor's rule). Render failures
    degrade to text=None.
    """
    fields: list[dict] = []
    claims: list[list] = [[] for _ in range(BIT_WIDTH)]
    primary = [None] * BIT_WIDTH
    rsv_exp: list[list] = [[] for _ in range(BIT_WIDTH)]
    used_ids: set = set()

    def add_field(fid, cat, label, windows, *, text=None, expected=None,
                  violated=None, op_index=None, role=None, note=None,
                  claim=True, win=True):
        # Ids must be unique; some variants have two operands with the same `index`
        # (2065.LEA_R_R_I_I).
        if fid in used_ids:
            n = 2
            while f"{fid}~{n}" in used_ids:
                n += 1
            fid = f"{fid}~{n}"
        used_ids.add(fid)
        windows = [[int(s), int(ln)] for s, ln in windows
                   if 0 <= int(s) and int(s) + int(ln) <= BIT_WIDTH]
        val = _win_val(ic, windows)
        fields.append({
            "id": fid, "cat": cat, "label": label, "windows": windows,
            "value": val, "value_hex": hex(val), "text": text,
            "expected": expected, "violated": violated,
            "op_index": op_index, "role": role, "note": note,
        })
        fi = len(fields) - 1
        for st, ln in windows:
            for b in range(st, st + ln):
                if claim:
                    claims[b].append(fi)
                if win:
                    primary[b] = fi
                if cat == "reserved" and expected is not None:
                    rsv_exp[b].append((expected >> (b - st)) & 1)
        return fields[fi]

    # 1) Control-code fields first, so any variant field overrides them.
    # The schema's windows only when it has every one the B:R:W:Y:S readout reads.
    ctl = (schema.get("control_code") or {}).get("fields")
    complete = isinstance(ctl, dict) and all(
        ctl.get(k) is not None for k in ("stall", "y", "r-bar", "w-bar", "b-mask"))
    cc = ctl if complete else _DEFAULT_CTRL_FIELDS
    for name, win in sorted(cc.items()):
        if isinstance(win, (list, tuple)) and len(win) == 2:
            add_field(f"ctl_{name}", "control", name, [win],
                      note="scheduling control word (schema-level, "
                           "not variant-specific)")

    if v is not None:
        base_name = v.get("base_name") or ""

        # 2) Reserved windows; live fields below re-claim their bits.
        for rb in v.get("reserved_bits") or []:
            st, ln = rb.get("start", 0), rb.get("len", 0)
            want = rb.get("value", 0)
            got = bit_field(ic, st, ln)
            add_field(f"rsv_{st}_{ln}", "reserved", f"reserved[{st}+{ln}]",
                      [[st, ln]], expected=want, violated=got != want,
                      text=("satisfied" if got == want else
                            f"VIOLATED — expects {hex(want)}"))

        # 3) Top-level modifier groups.
        for gi, g in enumerate(v.get("modifier_groups") or []):
            wins = (g.get("bits") if isinstance(g.get("bits"), list)
                    and g.get("bits") else [[g.get("start", 0),
                                             g.get("len", 0)]])
            gid = g.get("id") if isinstance(g.get("id"), str) else None
            role = g.get("role")
            val = _win_val(ic, [w for w in wins if len(w) == 2])
            tok = (g.get("values") or {}).get(str(val))
            add_field(f"mg_{gid or gi}", "modifier",
                      gid or role or f"modifier[{gi}]", wins,
                      text=(f".{tok}" if tok else
                            ("(empty token)" if tok == "" else
                             f"value {val} — no token in table")),
                      role=role)

        # 4) Operands: outer windows, sub-fields, attached modifier groups.
        for o in v.get("operands") or []:
            oi = o.get("index", 0)
            text = None
            note = None
            if render_operand is not None:
                try:
                    text = render_operand(o, ic, base_name, v)
                except Exception as e:
                    note = f"render failed: {type(e).__name__}"
            add_field(f"op{oi}", "operand", f"op{oi} {o.get('kind') or '?'}",
                      o.get("bits") or [], text=text, op_index=oi, note=note)
            for sub in o.get("sub_operands") or []:
                add_field(f"op{oi}.{sub.get('role') or 'sub'}", "operand",
                          f"op{oi}·{sub.get('role') or 'sub'}",
                          sub.get("bits") or [], op_index=oi,
                          role=sub.get("role"),
                          note=f"sub-field of op{oi}")
            for tag, g in ([("mg", o.get("modifier_group"))] if
                           o.get("modifier_group") else []) + \
                          [(f"emg{k}", eg) for k, eg in
                           enumerate(o.get("extra_modifier_groups") or [])]:
                wins = (g.get("bits") if isinstance(g.get("bits"), list)
                        and g.get("bits") else [[g.get("start", 0),
                                                 g.get("len", 0)]])
                val = _win_val(ic, [w for w in wins if len(w) == 2])
                tok = (g.get("values") or {}).get(str(val))
                add_field(f"op{oi}.{tag}", "modifier",
                          f"{g.get('role') or tag}·op{oi}", wins,
                          text=(f".{tok}" if tok else
                                ("(empty token)" if tok == "" else
                                 f"value {val} — no token in table")),
                          op_index=oi, role=g.get("role"))
            # Per-operand flags win their cell, as the client bit editor paints them (an unclaimed
            # FFMA cNEG bit was a push-gate blocker). Sigils follow
            # schema_decode._PRE_MODIFIER_FLAGS.
            for f in o.get("flags") or []:
                b = f.get("bit")
                if not isinstance(b, int) or not (0 <= b < BIT_WIDTH):
                    continue
                name = f.get("name") or "flag"
                sig = PRE_MODIFIER_FLAGS.get(name)
                on = bit_field(ic, b, 1) == 1
                if on:
                    text = (f"prints {sig[0]}…{sig[1]} on op{oi}" if sig
                            else f".{name} on op{oi}")
                else:
                    text = f"{name} (off)"
                add_field(f"op{oi}.flag_{b}", "operand_flag",
                          f"{name}·op{oi}", [[b, 1]], text=text,
                          op_index=oi, role=name)

        # 5) Single-bit flags win over wider groups.
        for f in v.get("flags") or []:
            b = f.get("bit")
            if not isinstance(b, int) or not (0 <= b < BIT_WIDTH):
                continue
            on = bit_field(ic, b, 1) == 1
            add_field(f"flag_{b}", "modifier", f".{f.get('name')}",
                      [[b, 1]],
                      text=(f".{f.get('name')}" if on
                            else f"{f.get('name')} (off)"),
                      role="flag")

        # 6) Predicate.
        p = v.get("predicate")
        if p and "start" in p and "len" in p:
            val = bit_field(ic, p["start"], p["len"])
            add_field("pred", "predicate",
                      f"predicate ({p.get('kind') or 'P'})",
                      [[p["start"], p["len"]]], text=_pred_text(p, val))

        # 7) Opcode window and opcode_parts always win.
        op = v.get("opcode") or {}
        if "start" in op and "len" in op:
            add_field("opcode", "opcode", f"opcode {base_name}",
                      [[op["start"], op["len"]]], expected=op.get("value"),
                      text=base_name)
        for part in v.get("opcode_parts") or []:
            if "value" not in part:
                continue
            st, ln = part.get("start", 0), part.get("len", 0)
            if (st == op.get("start") and ln == op.get("len")
                    and part["value"] == op.get("value")):
                continue
            add_field(f"part_{st}_{ln}", "opcode",
                      part.get("role") or f"opcode_part[{st}+{ln}]",
                      [[st, ln]], expected=part["value"],
                      role=part.get("role"))

    # `viol` from every reserved claimant: a live field painted on top must not hide a violation.
    bits = []
    for b in range(BIT_WIDTH):
        fi = primary[b]
        rec = {"b": b, "v": bit_field(ic, b, 1),
               "f": fields[fi]["id"] if fi is not None else None}
        if any(e != rec["v"] for e in rsv_exp[b]):
            rec["viol"] = True
        cl = [fields[i]["id"] for i in claims[b]]
        if len(cl) > 1:
            rec["claims"] = cl
        bits.append(rec)
    return {"fields": fields, "bits": bits}
