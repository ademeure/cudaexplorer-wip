"""/api/explain: the X-ray view of one 128-bit word (VIEWER plan P3): every variant sharing the
opcode window in resolver rank, per-bit ownership, engine and mirror checks and, with oracle=1,
nvdisasm on each forced decode. The analysis is explain_core's (shared with tools/explain_ic.py)."""
from __future__ import annotations

import explain_core as XC
import schema_decode as SD
from rsi_core.sass_text import norm_sass
from viewer.server import config as VC
from viewer.server import decode as DEC, disasm as D
from viewer.server.cache import LRU
from viewer.server.http import _qs, _truthy

_EXPLAIN_TEXT_CAP = 12

_EXPLAIN_FORCED_CAP = XC.FORCED_DECODE_CAP


def _explain_oracle_memo_key(arch: str, hex32: str, ctx: "dict | None"):
    """ctx["identity"], never a fresh stat (a swap before the write would misfile old results)."""
    return (arch, hex32, ctx["identity"] if ctx else None)


def _explain_oracle_memo_admissible(oracle_info: dict, cands: list) -> bool:
    """Complete, or cut only by the table or forced-decode caps: transient failures never stick."""
    if not oracle_info.get("available") or oracle_info.get("illegal"):
        return False
    if any(c.get("forced_error") for c in cands):
        return False
    if oracle_info.get("complete") is True:
        return True
    reason = oracle_info.get("incomplete_reason") or ""
    allowed = ("candidate table truncated", "forced-decode cap")
    parts = [p.strip() for p in reason.split(";") if p.strip()]
    return bool(parts) and all(
        any(p.startswith(a) for a in allowed) for p in parts)


_EXPLAIN_CAND_CAP = 2000


def api_explain(app, query_string: str) -> dict:
    """GET /api/explain?ic=<32-hex>&arch=<sm_...>: winner, candidates, fields/bits ownership,
    engine/mirror checks; oracle=1 adds nvdisasm. An unrouted ic is matched=false, not an error."""
    qs = _qs(query_string)
    raw = (qs.get("ic", [""])[0]).strip().lower()
    hex_str = raw.replace("0x", "").replace(" ", "").replace("_", "")
    if not hex_str or len(hex_str) > 32 \
            or not all(c in "0123456789abcdef" for c in hex_str):
        return {"ok": False,
                "error": "ic= wants up to 32 hex chars (one 128-bit "
                         "instruction, bit-editor ic order)"}
    ic = int(hex_str, 16)
    hex32 = f"{ic:032x}"
    want_oracle = _truthy(qs.get("oracle", [""])[0])
    # A shared studio keeps nvdisasm off: it answers without the oracle, and the answer says why.
    off_note = D.NVDISASM_OFF if want_oracle and app.cfg.shared else None
    if off_note:
        want_oracle = False
    ctx, error = app.req_ctx(qs.get("arch", [""])[0])
    if error:
        return error
    schema, arch = (ctx or app.primary)["schema"], (ctx or app.primary)["arch"]
    try:
        ana = XC.analyze_candidates(schema, ic)
    except Exception as e:
        return {"ok": False,
                "error": f"analysis fail: {type(e).__name__}: {e}"}
    cands = ana["candidates"]
    truncated = len(cands) > _EXPLAIN_CAND_CAP
    if truncated:
        cands = cands[:_EXPLAIN_CAND_CAP]
    variants = schema.get("variants") or {}
    shown = 0
    for c in cands:
        if not c.get("qualified") or shown >= _EXPLAIN_TEXT_CAP:
            continue
        shown += 1
        v = variants.get(c["vk"])
        try:
            c["text"] = SD.decode_ic(v, ic) if v is not None else None
        except Exception as e:
            c["text"] = None
            c["text_error"] = f"{type(e).__name__}: {e}"
    winner = None
    win_v = None
    if ana["winner_vk"] is not None:
        for c in cands:
            if c["vk"] == ana["winner_vk"]:
                winner = {
                    "vk": c["vk"], "ins_key": c["ins_key"],
                    "base_name": c["base_name"], "text": c.get("text"),
                    "rank": c.get("rank"),
                }
                break
        win_v = variants.get(ana["winner_vk"])
    # The best differing qualifier decides; identical text is a benign alias.
    dec = ana.get("decision")
    if winner is not None and dec:
        winner["decided_by"] = dec["decided_by"]
        if dec["against_vk"] is not None:
            winner["decided_against"] = dec["against_vk"]
            winner["margin"] = dec["margin"]
            ru = next((c for c in cands if c["vk"] == dec["against_vk"]),
                      None)
            ru_text = ru.get("text") if ru else None
            if ru_text is None and not (ru or {}).get("text_error"):
                rv = variants.get(dec["against_vk"])
                if rv is not None:
                    try:
                        ru_text = SD.decode_ic(rv, ic)
                    except Exception:
                        ru_text = None  # Undetermined.
            if winner.get("text") is not None and ru_text is not None:
                winner["tie_is_alias"] = winner["text"] == ru_text
            else:
                winner["tie_is_alias"] = None
    # Observational; routing never reads it.
    oracle_info = None
    forced_truncated = False
    if want_oracle:
        mkey = _explain_oracle_memo_key(arch, hex32, ctx)
        ent = app.explain.oracle_cache.lookup(mkey)
        if ent is not None:
            for c in cands:
                r = ent["rows"].get(c["vk"])
                if r:
                    c.update(r)
            oracle_info = dict(ent["oracle"])
            forced_truncated = ent["forced_truncated"]
        else:
            forced_truncated, _fails = XC.force_decode_candidates(
                cands, variants, lambda v: SD.decode_ic(v, ic))
            nvarch = app.nvdisasm_arch if arch == app.arch else VC.nvdisasm_arch(arch)
            row = D._cross_disasm_one(app, ic, nvarch)
            if "error" in row:
                oracle_info = {"available": False, "nvarch": nvarch,
                               "error": row["error"], "agrees_with": None}
            elif row.get("sass") is None:
                oracle_info = {"available": True, "illegal": True,
                               "text": None, "nvarch": nvarch,
                               "agrees_with": None}
            else:
                oracle_info = {"available": True, "illegal": False,
                               "text": row["sass"], "nvarch": nvarch}
                oracle_info["agrees_with"] = XC.adjudicate_oracle(
                    cands, oracle_info["text"], norm_sass)
                # "No match" only when every candidate was compared.
                oracle_info.update(XC.adjudication_completeness(
                    cands, len(ana["candidates"]), truncated, forced_truncated))
            if _explain_oracle_memo_admissible(oracle_info, cands):
                rows = {}
                for c in cands:
                    sub = {k: c[k] for k in ("forced_text", "forced_error",
                                             "forced", "oracle_match")
                           if k in c}
                    if sub:
                        rows[c["vk"]] = sub
                app.explain.oracle_cache.put(mkey, {
                    "rows": rows, "oracle": dict(oracle_info),
                    "forced_truncated": forced_truncated})
    engine = {"checked": False, "vk": None, "agrees": None}
    try:
        evk = SD.find_variant_key(schema, ic)
        engine = {"checked": True, "vk": evk,
                  "agrees": evk == ana["winner_vk"]}
    except Exception as e:
        engine["error"] = f"{type(e).__name__}: {e}"
    try:
        own = XC.bit_ownership(
            schema, win_v, ic,
            render_operand=lambda o, ic_, bn, vv:
                SD.operand_str(o, ic_, bn, vv))
    except Exception as e:
        return {"ok": False,
                "error": f"ownership fail: {type(e).__name__}: {e}"}
    out = {
        "ok": True,
        "arch": arch,
        "ic_hex": hex32,
        "matched": winner is not None,
        "ctrl": DEC._ctrl_str(schema, ic),
        "winner": winner,
        "engine": engine,
        "mirror": {"vk": ana["mirror_vk"], "agrees": ana["mirror_agrees"]},
        "fields": own["fields"],
        "bits": own["bits"],
        "candidates": cands,
        "n_candidates": len(ana["candidates"]),
    }
    if truncated:
        out["candidates_truncated"] = True
    if oracle_info is not None:
        out["oracle"] = oracle_info
        if forced_truncated:
            out["forced_truncated"] = True
    if off_note:
        out["off_note"] = off_note
    return out


class State:
    def __init__(self, cfg):
        self.oracle_cache = LRU(256)
