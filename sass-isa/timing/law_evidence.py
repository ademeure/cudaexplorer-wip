"""Cut ``law_evidence.json``, the per-value evidence the Timing law page shows, from a full law.

    python sass-isa/timing/law_evidence.py FULL_LAW.json > sass-isa/timing/law_evidence.json

The shipped ``law.json`` keeps only the values and statuses, because compiled libraries pin its
digest. The full law it was cut from also says, for each value, which GPU measured it, when, how,
in how many rounds, and which noise-shape and load rounds hold it. This tool flattens both laws with
``table.py``, keeps those words for every value whose path, value and status agree in both, and
writes them as a sidecar bound to the shipped law's SHA-256. The viewer shows the sidecar only while
that digest still names ``law.json``.

What it leaves out on purpose: record paths, free-text notes, derivation rules and control
descriptions, because they point at research records that do not ship. Paths, experiment codes,
tracker references and the internal names of measurement cells and harnesses ("reads-lane F9",
"lane sets i1-i6", "o_e2e") that remain inside a method's words are cut out of the text.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "sass-isa/timing-law-evidence@1"

_PATH = r"(?:analysis|experiments|docs|lab|sass-isa|results)/[\w./*-]+"
_CODE = r"\b(?:[ER]\d{4}|KI-\d+|D\d{3})\b|#\d{2,5}\b"
_PAREN_REF = re.compile(r"\s*\((?=[^()]*(?:%s|%s|\b[\w-]+\.(?:py|md|json|cu)\b))[^()]*\)" % (_PATH, _CODE))
_LOOSE_REF = re.compile(r"%s|%s|\b[\w-]+\.(?:py|md|json|cu)\b" % (_PATH, _CODE))
# Internal names of measurement cells and harnesses, and the plain words that replace them.
_CELL_NAMES = [
    (re.compile(r"\s*\((?:pipes|reads) lanes?(?: sets?)? [\w-]+(?:, \w+)*\)"), ""),   # (pipes lane sets i1-i6)
    (re.compile(r"\breads[- ]lane F\d+ "), ""),                                    # reads-lane F9 clock cell
    (re.compile(r"\bthe o_lsu F\d+ cell\b"), "the LSU clock cell"),
    (re.compile(r"\b(?:o_)?e2e harness(?: set \w+)?"), "timing harness"),
    (re.compile(r"\bgeneralize harness\b"), "timing harness"),
    (re.compile(r"\be2e\b"), "end-to-end"),
    (re.compile(r"\bthe multiwarp lane's set \w+ cells\b"), "the multiwarp cells"),
    (re.compile(r"\bmultiwarp-match \("), "multiwarp ("),
    (re.compile(r"\bthaz rin\b\s*"), ""),
    (re.compile(r"\bthaz dmma\b"), "DMMA"),
    (re.compile(r"\(tensor lane r1 \+ depth r1 agree\)"), "(two rounds agree)"),
    (re.compile(r"\bdepth rin\d+\b"), "the depth round"),
    (re.compile(r"\blat_match_any: "), ""),
    (re.compile(r"\be_\d+ \("), "one cell ("),
    (re.compile(r"\bf_\d+ and f_\d+ miss\b"), "two cells miss"),
    (re.compile(r"\btma_ring (sm_\w+) duration shard\b"), r"\1 TMA ring timings"),
    # the measurement lanes a value's rounds ran in
    (re.compile(r"\b(round \d) (?:tensor|depth) lane (\d{4}-\d\d-\d\d)"), r"\1 on \2"),
    (re.compile(r"\bthe (depth|robust) lane's\b"), r"the \1 round's"),
    (re.compile(r"\bthe latency lane's\b"), "the"),
    (re.compile(r"\s*\((?:latency|proof) lane\)"), ""),
    (re.compile(r"\bpipes lane\b"), "pipe cells"),
    (re.compile(r"\bthe lanes named in each unit's record\b"), "per-unit pipe cells"),
]


def scrub(text):
    """``text`` without references to records that do not ship: a parenthesis naming one goes whole,
    a bare path, script name or experiment code goes alone, and the punctuation is tidied after."""
    if not isinstance(text, str):
        return text
    s = re.sub(r"\b(?:gb|gh|ga|ad)\d{3}\b", lambda m: m.group(0).upper(), text)   # chip names, as the GPU fields spell them
    for rx, to in _CELL_NAMES:
        s = rx.sub(to, s)
    s = _PAREN_REF.sub("", s)
    s = _LOOSE_REF.sub("", s)
    s = re.sub(r"\(\s*[,;/]*\s*\)", "", s)
    s = re.sub(r"\s+([,;:.)])", r"\1", s)
    s = re.sub(r"([(:])\s*[,;/]\s*", r"\1 ", s)
    s = re.sub(r"[,;/]\s*(?=[,;/)]|$)", "", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,;:/")
    return s or None


def _source(src):
    if not isinstance(src, dict):
        return None
    out = {k: scrub(str(src[k])) for k in ("gpu", "date", "method") if src.get(k)}
    return {k: v for k, v in out.items() if v} or None


def _evidence(x: dict, scope: bool) -> dict:
    out = {}
    src = _source(x.get("source"))
    if src:
        out["source"] = src
    for k in ("rounds", "rounds_detail"):
        if x.get(k) not in (None, "", []):
            out[k] = scrub(x[k]) if isinstance(x[k], str) else x[k]
    if not scope and x.get("noise"):
        out["noise"] = len(x["noise"])     # how many noise-shape rounds hold it; their records stay out
    if scope and isinstance(x.get("load"), dict) and x["load"].get("note"):
        out["load_note"] = scrub(x["load"]["note"])
    return out


def _table_module():
    spec = importlib.util.spec_from_file_location("sass_isa_timing_table_evidence", os.path.join(HERE, "table.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _flatten(T, raw: bytes, root: str) -> dict:
    with T.held(raw=raw) as path:
        return T.table(json.loads(raw), catalog_root=root, law_path=path)


def build(full_raw: bytes, shipped_raw: bytes, root: str) -> dict:
    """The sidecar for ``shipped_raw`` from the evidence in ``full_raw``."""
    T = _table_module()
    full, shipped = _flatten(T, full_raw, root), _flatten(T, shipped_raw, root)
    archs = {}
    for arch, tab in shipped.items():
        if arch not in full:
            continue
        theirs = {r["path"]: r for r in full[arch]["rows"]}
        rows = {}
        for r in tab["rows"]:
            f = theirs.get(r["path"])
            if f is None or (f.get("value"), f.get("status")) != (r.get("value"), r.get("status")):
                continue                     # the full law says something else here: no evidence is borrowed
            ev = _evidence(f, scope=False)
            if ev:
                rows[r["path"]] = ev
        scopes = {}
        for sid, sc in (full[arch].get("scopes") or {}).items():
            if sid in tab.get("scopes", {}):
                ev = _evidence(sc, scope=True)
                if ev:
                    scopes[sid] = ev
        archs[arch] = {"rows": rows, "scopes": scopes}
    return {"schema": SCHEMA, "law_sha256": hashlib.sha256(shipped_raw).hexdigest(), "archs": archs}


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    with open(argv[1], "rb") as f:
        full_raw = f.read()
    with open(os.path.join(HERE, "law.json"), "rb") as f:
        shipped_raw = f.read()
    doc = build(full_raw, shipped_raw, os.path.dirname(HERE))
    if any(a not in json.loads(shipped_raw)["archs"] for a in doc["archs"]):
        raise SystemExit("the sidecar names an arch the shipped law lacks")
    json.dump(doc, sys.stdout, indent=None, sort_keys=True, separators=(",", ":"))
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
