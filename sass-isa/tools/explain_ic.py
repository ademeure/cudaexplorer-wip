#!/usr/bin/env python3
"""Per-IC routing adjudication without the viewer server: /api/explain's core
(viewer/explain_core.py) as a CLI.

  python3 tools/explain_ic.py sm_103a|path/to/schema.json <ic-32hex> [--oracle] [--json]

The ic is plain 128-bit hex (0x, whitespace and _ tolerated; short inputs zero-extend). Output: the
routed winner with `decided_by` (`tie_is_alias` null = unverified), every candidate's rank
components and elimination reason; --oracle adds forced decodes of every candidate (bounded by
explain_core.FORCED_DECODE_CAP) and nvdisasm's reading with honest completeness, via
rsi_core.nvdisasm.words and synthlib.norm_sass. A missing engine drops texts, a missing oracle reports
{available: false}; routing analysis is engine-free. Schema: explicit path, else SASS_ISA_SCHEMA
when it names the arch, else schemas/<arch>/schema.json, then the root schema.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_TOOLS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_TOOLS)
for _p in (_REPO, _TOOLS, os.path.join(_REPO, "viewer")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import explain_core as XC  # noqa: E402  -- viewer/: the /api/explain core
import schema_decode as SD  # noqa: E402

# Ranked qualifiers rendered without --oracle (parity with /api/explain's _EXPLAIN_TEXT_CAP).
_TEXT_CAP = 12


def _resolve_schema(spec: str) -> tuple[str, dict]:
    """Explicit path wins; else `spec` is an arch (SASS_ISA_SCHEMA first)."""
    if os.path.isfile(spec):
        with open(spec) as f:
            return spec, json.load(f)
    arch = spec.strip().lower()
    tried = []
    cands = []
    env = os.environ.get("SASS_ISA_SCHEMA")
    if env:
        cands.append(env)
    cands.append(os.path.join(_REPO, "schemas", arch, "schema.json"))
    cands.append(os.path.join(_REPO, "schema.json"))
    for p in cands:
        tried.append(p)
        if not os.path.isfile(p):
            continue
        try:
            with open(p) as f:
                s = json.load(f)
        except Exception:
            continue
        if (s.get("arch") or "").lower() == arch:
            return p, s
    raise SystemExit(
        f"explain_ic: no schema found for arch {arch!r} (tried, in order: "
        f"{', '.join(tried)}) — pass a schema path or set "
        f"SASS_ISA_SCHEMA")


def _nvdisasm_arch(arch: str) -> str:
    """sm_103a -> SM103a (serve.py's rule)."""
    pre, _, rest = arch.partition("_")
    return pre.upper() + rest if rest else arch.upper()


def _oracle_read(ic: int, nvarch: str) -> dict:
    """nvdisasm's reading (rsi_core.nvdisasm.words, offset 0, synthlib.norm_sass) ->
    {available, illegal, text} or {available: False, error}; never raises."""
    try:
        import synthlib as S
        sass = S.oracle_texts([ic], nvarch)[0]
    except Exception as e:
        return {"available": False, "error": f"{e}".strip() or "nvdisasm failed"}
    return {"available": True, "illegal": sass is None, "text": sass}


def _print_table(p: dict) -> None:
    w = p["winner"]
    print(f"arch {p['arch']}  ic {p['ic_hex']}")
    if p.get("engine_error"):
        print(f"  (engine unavailable — rendered texts degraded: "
              f"{p['engine_error']})")
    if w:
        extra = ""
        if w.get("decided_against"):
            alias = w.get("tie_is_alias")
            note = (", ALIAS TIE — benign" if alias is True
                    else ", text differs" if alias is False
                    else ", alias UNVERIFIED")
            extra = (f" vs {w['decided_against']} "
                     f"(margin {w['margin'][0]} vs {w['margin'][1]}{note})")
        print(f"winner {w['vk']}  decided_by {w.get('decided_by')}{extra}")
        if w.get("text") is not None:
            print(f"  {w['text']}")
    else:
        print("winner NONE — no variant routes these bits")
    o = p.get("oracle")
    if o:
        if not o.get("available"):
            print(f"oracle UNAVAILABLE: {o.get('error')}")
        elif o.get("illegal"):
            print(f"oracle ({o['nvarch']}): ILLEGAL — nvdisasm rejects "
                  f"this encoding")
        else:
            ag = o.get("agrees_with")
            wrec = (next((c for c in p["candidates"]
                          if c["vk"] == w["vk"]), None) if w else None)
            winner_tested_diff = (wrec is not None
                                  and wrec.get("oracle_match") is False)
            if w and ag == w["vk"]:
                verdict = "matches the WINNER — routing oracle-confirmed"
            elif ag and (not w or winner_tested_diff):
                # A defect needs the winner tested and differing (or no winner), not just a runner
                # match.
                verdict = f"matches {ag} — ROUTING DEFECT at this ic"
            elif ag:
                verdict = (f"adjudication INCOMPLETE — nvdisasm matches "
                           f"{ag}, but the WINNER could not be compared "
                           "(render failed); both could be aliases, so no "
                           "defect is claimed")
            elif o.get("complete") is True:
                verdict = "matches NO candidate — modeling gap"
            else:
                verdict = (
                    "adjudication INCOMPLETE — matched none of the "
                    f"{o.get('compared')} compared candidates (of "
                    f"{o.get('total_candidates')}; "
                    f"{o.get('incomplete_reason', 'incomplete')})")
            print(f"oracle ({o['nvarch']}): {o['text']}")
            print(f"  -> {verdict}")
    print(f"candidates ({p['n_candidates']}):")
    for c in p["candidates"]:
        st = ("W" if (w and c["vk"] == w["vk"])
              else "q" if c.get("qualified") else "x")
        r = c.get("rank")
        rk = (f"spec {r['specificity']} resv {r['reserved_violations']} "
              f"gold {r['gold_rows']} #{r['file_idx']}" if r
              else f"gold {c.get('gold_rows')} #{c.get('file_idx')}")
        nv = ""
        if "oracle_match" in c:
            nv = "  [nv ✓]" if c["oracle_match"] else "  [nv ✗]"
        print(f" {st} {c['vk']}  ({rk}){nv}")
        if c.get("forced_text") is not None:
            print(f"     {'forced' if c.get('forced') else 'text'}: "
                  f"{c['forced_text']}")
        if c.get("eliminated_by"):
            print(f"     eliminated: {json.dumps(c['eliminated_by'])}")
        if c.get("forced_error"):
            print(f"     render error: {c['forced_error']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Per-IC routing adjudication (serverless /api/explain): "
                    "winner + decided_by, every candidate's rank / "
                    "elimination reason / forced decode, optional nvdisasm "
                    "adjudication.")
    ap.add_argument("schema", help="arch name (e.g. sm_103a) or a "
                                   "schema.json path")
    ap.add_argument("ic", help="up to 32 hex chars — one 128-bit "
                               "instruction, bit-editor ic order")
    ap.add_argument("--oracle", action="store_true",
                    help="ask nvdisasm to read the bits and report which "
                         "candidate (if any) it matches")
    ap.add_argument("--json", action="store_true", dest="as_json",
                    help="print the full payload as JSON (default: compact "
                         "human table)")
    a = ap.parse_args(argv)
    raw = (a.ic.strip().lower().replace("0x", "").replace("_", "")
           .replace(" ", ""))
    if not raw or len(raw) > 32 \
            or any(c not in "0123456789abcdef" for c in raw):
        ap.error("ic wants up to 32 hex chars (one 128-bit instruction)")
    ic = int(raw, 16)
    path, schema = _resolve_schema(a.schema)
    arch = schema.get("arch") or ""
    ana = XC.analyze_candidates(schema, ic)
    cands = ana["candidates"]
    variants = schema.get("variants") or {}
    # Texts for the top qualifiers only (a 2,000-candidate family must not cost thousands of round
    # trips); a missing engine degrades texts, never verdicts.
    engine_error = None
    try:
        SD.register_schema_path(schema, os.path.abspath(path))
    except Exception as e:
        engine_error = f"{type(e).__name__}: {e}"
    if engine_error is None:
        shown = 0
        for c in cands:
            if not c.get("qualified") or shown >= _TEXT_CAP:
                continue
            shown += 1
            try:
                c["text"] = SD.decode_ic(variants[c["vk"]], ic)
            except Exception as e:
                c["text_error"] = f"{type(e).__name__}: {e}"
                engine_error = f"{type(e).__name__}: {e}"
                break  # Engine gone: report once, keep verdicts.
    winner = None
    dec = ana.get("decision")
    if ana["winner_vk"] is not None:
        wrec = next(c for c in cands if c["vk"] == ana["winner_vk"])
        winner = {"vk": wrec["vk"], "ins_key": wrec["ins_key"],
                  "base_name": wrec["base_name"],
                  "text": wrec.get("text"), "rank": wrec.get("rank")}
        if dec:
            winner["decided_by"] = dec["decided_by"]
            if dec["against_vk"] is not None:
                winner["decided_against"] = dec["against_vk"]
                winner["margin"] = dec["margin"]
                ru = next((c for c in cands
                           if c["vk"] == dec["against_vk"]), None)
                rut = ru.get("text") if ru else None
                if winner["text"] is not None and rut is not None:
                    winner["tie_is_alias"] = winner["text"] == rut
                else:
                    winner["tie_is_alias"] = None   # alias UNVERIFIED
    oracle_info = None
    forced_truncated = False
    if a.oracle:
        # Forced decode of every candidate, under the API's one shared cap.
        if engine_error is None:
            forced_truncated, _fails = XC.force_decode_candidates(
                cands, variants, lambda v: SD.decode_ic(v, ic))
        nvarch = _nvdisasm_arch(arch) if arch else "SM103a"
        oracle_info = _oracle_read(ic, nvarch)
        oracle_info["nvarch"] = nvarch
        oracle_info.setdefault("agrees_with", None)
        if oracle_info.get("text"):
            norm_ok = True
            try:
                import synthlib as S
                oracle_info["agrees_with"] = XC.adjudicate_oracle(
                    cands, oracle_info["text"], S.norm_sass)
            except Exception as e:
                norm_ok = False
                oracle_info["match_error"] = f"{type(e).__name__}: {e}"
            oracle_info.update(XC.adjudication_completeness(
                cands, len(cands), False, forced_truncated,
                norm_ok=norm_ok))
    payload = {
        "ok": True,
        "arch": arch,
        "schema_path": os.path.abspath(path),
        "ic_hex": f"{ic:032x}",
        "matched": winner is not None,
        "winner": winner,
        "mirror": {"vk": ana["mirror_vk"], "agrees": ana["mirror_agrees"]},
        "candidates": cands,
        "n_candidates": len(cands),
    }
    if engine_error:
        payload["engine_error"] = engine_error
    if oracle_info is not None:
        payload["oracle"] = oracle_info
        if forced_truncated:
            payload["forced_truncated"] = True
    if a.as_json:
        json.dump(payload, sys.stdout, indent=1)
        print()
    else:
        _print_table(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
