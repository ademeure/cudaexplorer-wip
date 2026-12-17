"""Per-opcode timing for the ISA atlas, read from the timing law
(sass-isa/timing/resolve.py)."""
import contextlib
import hashlib
import json
import os
import re

from rsi_core import identity

_HERE = os.path.dirname(os.path.abspath(__file__))


TIMING_RESOLVE = os.path.join(os.path.dirname(_HERE), "timing", "resolve.py")
TIMING_LAW = os.path.join(os.path.dirname(_HERE), "timing", "law.json")
TIMING_EVIDENCE = os.path.join(os.path.dirname(_HERE), "timing", "law_evidence.json")


def _quiet(ask, default=None):
    """`ask()`, or `default` when the law raises: an answer it cannot give is left
    off the page, never raised."""
    try:
        return ask()
    except Exception:
        return default


def identical_inputs(arch: str) -> tuple:
    """The files an arch's timing reads beyond the law and its own catalog,
    with their identities: a cache key. The evidence sidecar is one of them."""
    try:
        return tuple(_timing_module().identical_inputs(arch)) + (
            (TIMING_EVIDENCE, identity.file_sig(TIMING_EVIDENCE)),)
    except Exception as e:
        return (("identical_inputs", repr(e)),)


_TIMING_MOD: dict = {}            # {"ident": (mtime_ns, size) or None, "mod", "err"}
_TIMING_FIELDS = ("pipe", "pipe_label", "units", "mode", "cadence", "peak", "raw_same",
                  "raw_cross", "raw_far", "raw_d0", "raw_d1", "bar_release",
                  "pred_data", "pred_guard", "release", "read_release")


# Roots whose result comes through the memory hierarchy: a release is a
# latency only at the level the measurement was taken at.
_MEM_LEVELED = frozenset({"LD", "LDG", "LDL", "LDC", "ATOM", "ATOMG", "RED", "REDG", "LDGSTS",
                          "TEX", "TLD", "TLD4", "TMML", "TXD", "SULD", "SUATOM", "SURED"})


def _identical_donor(x, arch: str) -> "str | None":
    """The donor arch of the first field (any depth) an unchanged instruction
    inherited from another arch, else None."""
    if isinstance(x, dict):
        if (x.get("status") == "inherited" and str(x.get("rule") or "").startswith("identical to ")
                and isinstance(x.get("from"), list) and x["from"] and x["from"][0] != arch):
            return str(x["from"][0])
        vals = x.values()
    elif isinstance(x, list):
        vals = x
    else:
        return None
    return next((d for d in (_identical_donor(v, arch) for v in vals) if d), None)


def _donor_status(mine, donor):
    """A copy of `mine` with `donor_status` (the donor's own status at the
    same place in `donor`) on each field inherited from the donor, so the page
    shows a number only where the donor measured it."""
    if isinstance(mine, dict):
        out = {k: _donor_status(v, donor.get(k) if isinstance(donor, dict) else None)
               for k, v in mine.items()}
        if (mine.get("status") == "inherited" and "value" in mine
                and str(mine.get("rule") or "").startswith("identical to ")):
            st = donor.get("status") if isinstance(donor, dict) else None
            out["donor_status"] = st if isinstance(st, str) else None
        return out
    if isinstance(mine, list):
        return [_donor_status(v, donor[i] if isinstance(donor, list) and i < len(donor) else None)
                for i, v in enumerate(mine)]
    return mine


def _with_donor(got, arch: str, mnemonic: str, build):
    """`got` with the donor's status on each inherited field, nested ones too."""
    d = _identical_donor(got, arch)
    if not d:
        return got
    return _donor_status(got, _quiet(lambda: build(d, mnemonic)))


def _timing_module():
    """sass-isa/timing/resolve.py (docs/PUBLIC_API.md) loaded on its own, the
    one timing law the atlas, KernelScope and the SASS footer read; None where
    the tree has none. Reloaded when the file changes (its full stat), and a read of it for any
    rsi_core.identity read set open around the call: its bytes are the code that answers."""
    ident = identity.file_sig(TIMING_RESOLVE)
    if ident is not None:
        identity.note(TIMING_RESOLVE)
    if "ident" not in _TIMING_MOD or _TIMING_MOD["ident"] != ident:
        mod, err = None, None
        if ident is not None:
            import importlib.util
            try:
                spec = importlib.util.spec_from_file_location("sass_isa_timing_resolve", TIMING_RESOLVE)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            except Exception as e:     # a broken law is said on the page, not raised
                mod, err = None, f"{type(e).__name__}: {e}"
        _TIMING_MOD.update(ident=ident, mod=mod, err=err)
    return _TIMING_MOD["mod"]


def _law_node(node, path: str):
    """(the law node a law_evidence.json path names, whether it is an item) or (None, False). A key may
    hold dots ("forward.half_pairs.IADD3.X|IMAD.WIDE|h1"), so the longest key that exists wins, and
    "pipe_map[FFMA]" is the pipe_map rule whose first form is FFMA, as table.py names it."""
    parts = [(seg[1:-1], True) if seg.startswith("[") else (seg, False)
             for seg in re.findall(r"[^.\[\]]+|\[[^\]]*\]", path)]
    i, item = 0, False
    while i < len(parts):
        if not isinstance(node, dict):
            return None, False
        key, bracketed = parts[i]
        if bracketed and isinstance(node.get("rules"), list):
            rule = next((r for r in node["rules"] if isinstance(r, dict)
                         and ((r.get("forms") or [None])[0] or r.get("class")) == key), None)
            if rule is None:
                return None, False
            node, i, item = rule, i + 1, True
            continue
        for j in range(len(parts), i, -1):
            if any(b for _, b in parts[i + 1:j]):
                continue
            joined = ".".join(k for k, _ in parts[i:j])
            if joined in node:
                node, i, item = node[joined], j, False
                break
        else:
            return None, False
    return node, item


def _with_evidence(raw: bytes, evidence: dict) -> dict:
    """The parsed law with each value's measured GPU, date and method put back where the full law
    kept them: a section's in its `_prov`, an item's in its own `source`."""
    data = json.loads(raw)
    for arch, ev in (evidence.get("archs") or {}).items():
        entry = (data.get("archs") or {}).get(arch)
        for path, x in [*(ev.get("scopes") or {}).items(), *(ev.get("rows") or {}).items()]:
            node, item = _law_node(entry, path)
            if not isinstance(node, dict) or not x.get("source"):
                continue
            if item or path in (ev.get("rows") or {}):
                node["source"] = x["source"]      # an item's own evidence (resolve's _prov(sec, own))
            else:
                node["_prov"] = dict(node.get("_prov") or {}, source=x["source"])
    return data


_EVIDENCE_LAW = {}


def _evidence_law(R):
    """law.json with the evidence of timing/law_evidence.json, as a law object resolve() reads, so
    each field carries the GPU, date and method that measured it. None, and the plain law is read,
    when the sidecar is missing or was cut for another law.json."""
    # The law object belongs to this resolver module: a reloaded resolve.py needs its own.
    ident = (id(R), identity.file_sig(TIMING_LAW), identity.file_sig(TIMING_EVIDENCE))
    if _EVIDENCE_LAW.get("ident") != ident:
        def build():
            with open(TIMING_LAW, "rb") as f:
                raw = f.read()
            with open(TIMING_EVIDENCE) as f:
                evidence = json.load(f)
            if evidence.get("law_sha256") != hashlib.sha256(raw).hexdigest():
                return None
            return R.law_from_bytes(json.dumps(_with_evidence(raw, evidence)).encode(), TIMING_LAW)
        _EVIDENCE_LAW.update(ident=ident, law=_quiet(build))
    return _EVIDENCE_LAW["law"]


def _timing(arch: str, mnemonic: str) -> "dict | None":
    """An opcode's timing from the law: pipe, cadence (cy/op/SMSP), peak
    (inst/SM/cy) and RAW latencies, each a field {value, unit, status, source,
    note}; unmeasured is {"status": "unknown"}. None without a law. pipes.json's
    latency_cy is never a latency: it is ptxas's minimum spacing."""
    R = _timing_module()
    if R is None:
        err = _TIMING_MOD.get("err")
        return {"error": err} if err else None
    try:
        r = R.resolve(arch, mnemonic, path=_evidence_law(R))
    except Exception as e:         # the law cannot place it: the page says so
        return {"error": f"{type(e).__name__}: {e}"}
    out = {k: r[k] for k in _TIMING_FIELDS if isinstance(r.get(k), dict)}
    ctl = _timing_control(R, arch, mnemonic)
    if ctl:
        out["control"] = ctl
    gr = _timing_guard_read(R, arch, mnemonic)
    if gr:
        out["pred_read"] = gr
    # a warp MMA: issue distance from a fixed-latency producer to each source (resolve.mma_in)
    mi = _quiet(lambda: R.mma_in(arch, mnemonic, _evidence_law(R))) or {}
    if mi.get("positions"):
        out["mma_in"] = {"positions": mi["positions"], "producers": mi.get("producers") or [],
                         "note": mi.get("note") or ""}
    if isinstance(r.get("far"), dict):
        out["far"] = r["far"]
    # a global load's result per serving level (resolve.load_level)
    if mnemonic.split(".")[0] in R.LOAD_ROOTS:
        levels = _quiet(lambda: {L: R.load_level(arch, mnemonic, L, path=_evidence_law(R)) for L in R.LEVELS}, {})
        if any(isinstance(f, dict) and f.get("value") is not None for f in levels.values()):
            out["levels"] = levels
    # other memory results: the level the release record names (None: no latency shown)
    rel = out.get("release")
    if mnemonic.split(".")[0] in _MEM_LEVELED and "levels" not in out and isinstance(rel, dict):
        out["release"] = dict(rel, level=None if rel.get("status") == "inferred" else R.release_level(arch, mnemonic))
    out["form"] = mnemonic
    out["fixed"] = bool(r.get("fixed"))
    out["calibration"] = r.get("calibration")
    # a rule the operands settle (DFMA's bubble, S2R's special register)
    rule = _quiet(lambda: R.pipe_rule(arch, mnemonic, _evidence_law(R))[1])
    if rule and rule.get("bubble"):
        c_only = rule.get("bubble_operand", "any") == "c"
        b = R.resolve(arch, mnemonic, f"{mnemonic} R0, R2, R4, RZ", path=_evidence_law(R))
        out["operand_rule"] = {
            "when": "an immediate, UR or RZ " + ("in the last source" if c_only else "source"),
            **{k: b[k] for k in ("cadence", "peak") if isinstance(b.get(k), dict)}}
    elif rule and rule.get("adu_srs"):
        out["operand_rule"] = {"when": "S2R of " + ", ".join(rule["adu_srs"]) + ": the adu pipe"}
    with contextlib.suppress(Exception):    # a law without a digest: the page shows none
        out["law"] = str(R.law_digest())[:12]
    # an instruction unchanged against a donor arch shows the donor's statuses
    return _with_donor(out, arch, mnemonic, _timing)


# The law's control section: per root, the rows its chip shows as (row, label,
# modifiers the head must carry, added on top of others?).
_CONTROL_ROWS = {
    "BRA": (("bra_taken", "taken", (), False), ("bra_not_taken", "not taken", (), False)),
    "WARPSYNC": (("warpsync_all", "WARPSYNC.ALL", (), False), ("warpsync_reg", "a register mask", (), False)),
    "BSSY": (("bssy_interval", "back to back", (), False),),
    "BSYNC": (("bsync", "next row", (), False),),
    "BREAK": (("break_taken", "taken", (), True),),
    "CALL": (("call_rel", "taken", ("REL",), False),),        # measured on CALL.REL.NOINC only
    "RET": (("ret_rel", "next row", ("REL",), False),),       # measured on RET.REL.NODEC only
}


def _timing_control(R, arch: str, mnemonic: str) -> "dict | None":
    """{rows: [{label, field, added}], note} from the law's control section, or None."""
    parts = mnemonic.split(".")
    rows = [r for r in _CONTROL_ROWS.get(parts[0], ()) if set(r[2]) <= set(parts[1:])]
    if not rows:
        return None
    sec = _quiet(lambda: R.arch_section(arch, "control", _evidence_law(R)) or {})
    if sec is None:
        return None
    prov = sec.get("_prov") or {}
    out = []
    for key, label, _need, added in rows:
        x = sec.get(key)
        if not isinstance(x, dict) or x.get("value") is None or isinstance(x.get("value"), dict):
            continue
        # a value timed on listed spellings is no other spelling's
        if isinstance(x.get("forms"), list) and mnemonic not in x["forms"]:
            continue
        f = {"value": x["value"], "unit": "cy" if isinstance(x["value"], (int, float)) else None,
             "status": x.get("status") or prov.get("status") or "unknown",
             "source": x.get("source") or prov.get("source")}
        if x.get("note"):
            f["note"] = x["note"]
        out.append({"label": label, "field": f, "added": added})
    return {"rows": out, "note": prov.get("note") or sec.get("note")} if out else None


_ST_RANK = {"CONFIRMED": 3, "measured": 2, "inferred": 1}


def _timing_guard_read(R, arch: str, mnemonic: str) -> "dict | None":
    """A guard reader's predicate read (VOTE, BRA/EXIT's P, DSETP's chain,
    LDGSTS): read at the guard distance, not the data one, as
    resolve.guard_read gives it for each producer the law names. The field
    is the best-timed 32-bit producer's, with value64/status64, data/data64
    and by_producer rows. None for other roots."""
    pr = _quiet(lambda: R.arch_section(arch, "predicate", _evidence_law(R)) or {})
    if pr is None:
        return None
    gm = pr.get("guard_reader_measured") or {}
    cands = dict.fromkeys([*(pr.get("measured_producers") or ()),
                           *(p for g in gm.values() if isinstance(g, dict)
                             for p in (g.get("producers") or ()))])
    rows, src = [], None
    for p in cands:
        r = _quiet(lambda p=p: R.guard_read(arch, mnemonic, p, _evidence_law(R)))
        if not isinstance(r, dict) or r.get("value") is None:
            continue
        rows.append({"producer": p, "wide": bool(set(p.split(".")[1:]) & {"64", "S64", "U64"}),
                     "value": r["value"], "status": r.get("status") or "unknown", "reason": r.get("reason")})
        src = src or r.get("source")
    if not rows:
        return None
    best = lambda rs: max(rs, key=lambda x: _ST_RANK.get(x["status"], 0)) if rs else None
    b32 = best([x for x in rows if not x["wide"]]) or best(rows)
    b64 = best([x for x in rows if x["wide"]])
    num = lambda k: (pr[k].get("value") if isinstance(pr.get(k), dict) else pr.get(k))
    own = gm.get(mnemonic.split(".")[0])
    own = own.get("source") if isinstance(own, dict) else None
    out = {"value": b32["value"], "unit": "cy", "status": b32["status"],
           "source": own or src or {},
           "value64": b64["value"] if b64 else None, "status64": b64["status"] if b64 else "unknown",
           "data": num("data"), "data64": num("data64"), "by_producer": rows}
    if b32["status"] not in ("CONFIRMED", "measured"):
        out["note"] = (f"no producer was run into {mnemonic}: the guard value is drawn for it"
                       + (f" ({b32['reason']})" if b32.get("reason") else ""))
    return out


def _timing_up_read(arch: str, mnemonic: str) -> "dict | None":
    """BRA.U's uniform-predicate operand read where the law's upredicate
    section measured it (consumers.bra): {value, unit, status, source, read,
    voteu, producers}, or None."""
    R = _timing_module()
    if R is None:
        return None
    up = _quiet(lambda: R.arch_section(arch, "upredicate", _evidence_law(R)))
    if not isinstance(up, dict):
        return None
    root = mnemonic.split(".")[0]
    key = "bra" if root in ((up.get("consumers") or {}).get("bra") or ()) else None
    v = up.get(key) if key else None
    v = v.get("value") if isinstance(v, dict) else v
    if v is None:
        return None
    prov = up.get("_prov") or {}
    return {"value": v, "unit": "cy", "status": prov.get("status") or "unknown",
            "source": prov.get("source") or {}, "read": key,
            "voteu": (up.get("voteu") or {}).get(key) if isinstance(up.get("voteu"), dict) else None,
            "producers": list(up.get("measured_producers") or ())}


def _rw_any(fdocs, kind: str, mark: str) -> bool:
    """Whether some form's rw reads ("r") or writes ("w") a register of `kind`."""
    return any(x.get("kind") == kind and x.get(mark)
               for f in fdocs or () for slot in ((f.get("rw") or {}).get("ops") or ())
               for x in slot or ())


def _law_fields(ask) -> "dict | None":
    """The field objects `ask(law)` returns, or None without a law (None) or an answer."""
    R = _timing_module()
    r = _quiet(lambda: ask(R))
    return {k: v for k, v in r.items() if isinstance(v, dict)} if r is not None else None


def _timing_upred(arch: str, mnemonic: str) -> "dict | None":
    """A UP result's {data, chain, bra, guard} (resolve.upred_result), or None."""
    r = _law_fields(lambda R: R.upred_result(arch, mnemonic, _evidence_law(R)))
    if not r or not any(v.get("value") is not None for v in r.values()):
        return None
    return _with_donor(r, arch, mnemonic, _timing_upred)


def _timing_pred(arch: str, mnemonic: str) -> "dict | None":
    """{pred_data, pred_guard} of the predicate result (resolve.pred_result), or None."""
    r = _law_fields(lambda R: R.pred_result(arch, mnemonic, _evidence_law(R)))
    return _with_donor(r, arch, mnemonic, _timing_pred) if r else None


def _timing_heads(arch: str, base: "dict | None", heads) -> dict:
    """Each seen head whose timing differs from the opcode's (IMAD.WIDE's
    cadence is IMAD's twice)."""
    if not base or base.get("error"):
        return {}
    # pipe_label compares by what the chip shows, not per-key provenance text
    strip = lambda t: {k: ({x: v.get(x) for x in ("value", "status", "law_agrees", "shown")}
                           if k == "pipe_label" and isinstance(v, dict) else v)
                       for k, v in t.items() if k not in ("form", "law")}
    ref = json.dumps(strip(base), sort_keys=True)
    out = {}
    for h in dict.fromkeys(heads):
        t = _timing(arch, h)
        if t and not t.get("error") and json.dumps(strip(t), sort_keys=True) != ref:
            out[h] = t
    return out
