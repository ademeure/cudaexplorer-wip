"""F2FP three-layer model: the one consumer surface for the viewer and `schema_decode.py --explain`.

Implements sass-isa/docs/design/F2FP_MODEL_DESIGN.md: Layer 0 (window value -> token string or
ILLEGAL, an exhaustive oracle map), Layer 1 (axes plus legal_when/coupled/elided_when), Layer 2 (the
merged, regex-searchable alias), and the ILLEGAL/COUPLED/ALIAS/ELIDED taxonomy. Reads only the
distilled viewer/db/f2fp_index.<arch>.json; missing data (most arches) gives None or
`available: False`, never an exception.

Axis j is the j-th emitted modifier token (as layer1_factor.py builds slot_val), so a legal
encoding's axes are read straight off the alias and elision is tail-only. Projecting the window
value through each axis's value_to_token is not possible: the factorizer loses the bit order
(replaying sm_90a FRND_0907 that way disagrees with Layer 0 on 23 of 512 values).
"""
from __future__ import annotations

import difflib
import heapq
import json
import os
import re
import threading
from bisect import bisect_left

INDEX_KIND = "f2fp-ui-index@1"

# Stamped into every index and used verbatim by both surfaces.
TAXONOMY = {
    "ILLEGAL": {
        "meaning": "nvdisasm refuses the encoding / combo absent from Layer 0",
        "surface": "hard error",
        "severity": "error",
    },
    "COUPLED": {
        "meaning": "legal, but axes share bits — not independently settable",
        "surface": "warning + partner named",
        "severity": "warning",
    },
    "ALIAS": {
        "meaning": "two encodings render identical text",
        "surface": "info; canonical_encoding picks the writer",
        "severity": "info",
    },
    "ELIDED": {
        "meaning": "default value suppressed in text",
        "surface": "info in --explain only",
        "severity": "info",
    },
}

_ENV_INDEX_DIR = "F2FP_INDEX_DIR"

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SASS_ISA = os.path.dirname(os.path.dirname(_THIS_DIR))

def index_dir():
    return os.environ.get(_ENV_INDEX_DIR) or os.path.join(_SASS_ISA, "viewer", "db")


def default_index_path(arch):
    return os.path.join(index_dir(), f"f2fp_index.{arch}.json")


def index_status(archs):
    """Where indexes were looked for and which arches resolved. A resolution that finds nothing is
    otherwise indistinguishable from the normal absence (a shadow-tree deployment once lost all
    eight arches silently); `dark` on a tree with committed indexes is a misconfiguration."""
    resolved = [a for a in archs if resolve_index_file(default_index_path(a))]
    return {
        "index_dir": index_dir(),
        "env_var": _ENV_INDEX_DIR,
        "resolved": resolved,
        "dark": not resolved,
    }


def dark_index_warning(archs):
    st = index_status(archs)
    if not st["dark"]:
        return None
    return (f"f2fp: no layer index found under {st['index_dir']} — the F2FP "
            f"layer surfaces are DARK on every arch. If this deployment serves "
            f"viewer/ from a shadow tree, point {_ENV_INDEX_DIR} at the "
            f"directory holding f2fp_index.<arch>.json[.gz].")


_CACHE: dict[str, tuple] = {}
# A threading server and 10 MB documents: a concurrent miss must not parse twice.
_CACHE_LOCK = threading.Lock()


def _file_identity(path):
    """The full stat (rsi_core.identity.stat_sig's fields; this module imports only the standard
    library): an in-place rewrite moves ctime even when it keeps the size and mtime."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def resolve_index_file(path):
    """The plain index, else its .gz sibling (the committed one), else None; a fresh local build
    wins."""
    if os.path.isfile(path):
        return path
    gz = path + ".gz"
    return gz if os.path.isfile(gz) else None


def load_index(arch, path=None):
    """`LayerIndex` for `arch`, or None; cached on the file's full stat so a rebuild or deletion is
    seen. A verdict on the file's bytes (not an index, another arch's) is kept with it, but an
    absent file or a failed read is looked at again on the next call."""
    want = path or default_index_path(arch)
    with _CACHE_LOCK:
        real = resolve_index_file(want)
        ident = _file_identity(real) if real else None
        hit = _CACHE.get(want)
        if ident is not None and hit and hit[0] == ident:
            return hit[1]
        if ident is None:
            return None
        path = real
        try:
            if path.endswith(".gz"):
                import gzip
                with gzip.open(path, "rt") as fh:
                    doc = json.load(fh)
            else:
                with open(path) as fh:
                    doc = json.load(fh)
        except OSError:
            return None
        except ValueError:
            # An unparsable artifact is a different absence; no LayerIndex is manufactured for it.
            _CACHE[want] = (ident, None)
            return None
        if doc.get("_meta", {}).get("kind") != INDEX_KIND:
            _CACHE[want] = (ident, None)
            return None
        idx = LayerIndex(doc, path)
        if idx.arch != arch:
            # A per-arch asset never answers for another SM.
            _CACHE[want] = (ident, None)
            return None
        _CACHE[want] = (ident, idx)
        return idx


class LayerIndex:
    def __init__(self, doc, path=None):
        self.doc = doc
        self.path = path
        self.meta = doc.get("_meta", {})
        self.arch = self.meta.get("arch")
        self.variants = doc.get("variants", {})
        self._by_opcode: dict[int, list] = {}
        for vk, rec in self.variants.items():
            self._by_opcode.setdefault(rec.get("opcode_int"), []).append(vk)

    def candidates(self, opcode_int, mnemonic=None):
        """Records at this opcode, narrowed by mnemonic. Several are common: F2FP_063E and F2FP_163E
        share opcode 0x63e because the distinguishing bit sits above the 12-bit field."""
        keys = list(self._by_opcode.get(opcode_int, []))
        if mnemonic:
            narrowed = [k for k in keys
                        if self.variants[k].get("mnemonic") == mnemonic]
            keys = narrowed or keys
        return [self.variants[k] for k in sorted(keys)]

    def lookup(self, vk=None, opcode_int=None, mnemonic=None):
        """The layer record for a variant. Variant keys are schema-local and get renamed, so the
        opcode is the fallback and the caller learns which matched (a weaker claim the UI
        states)."""
        if vk and vk in self.variants:
            return self.variants[vk], "variant_key"
        if opcode_int is not None:
            cands = self._by_opcode.get(opcode_int, [])
            if mnemonic:
                narrowed = [k for k in cands
                            if self.variants[k].get("mnemonic") == mnemonic]
                cands = narrowed or cands
            if len(cands) == 1:
                return self.variants[cands[0]], "opcode"
            if len(cands) > 1:
                return None, "ambiguous_opcode"
        return None, "absent"


def window_value(ic: int, window_bits) -> int:
    """Bit i of the result is bit window_bits[i] of the word, as layer0_map.py built the domain."""
    val = 0
    for i, b in enumerate(window_bits):
        if (ic >> b) & 1:
            val |= 1 << i
    return val


def map_lookup(rec, wval):
    """(text, status) with status ok, illegal (measured absent) or map_omitted (no evidence; never
    shown as illegal)."""
    if not rec.get("map_included"):
        return None, "map_omitted"
    vals = rec["map_values"]
    i = bisect_left(vals, wval)
    if i < len(vals) and vals[i] == wval:
        return rec["aliases"][rec["map_alias"][i]]["t"], "ok"
    return None, "illegal"


def alias_map(rec):
    """text -> alias entry, once per record: up to 24,576 aliases on the per-decode path."""
    cached = rec.get("_alias_map")
    if cached is None:
        cached = {a["t"]: a for a in rec["aliases"]}
        rec["_alias_map"] = cached
    return cached


def _coupling_rows(rec):
    """axis -> [(partner, shared bits)] from measured Layer 1 data."""
    axes = rec["axes"]
    out = {}
    for pair in rec.get("coupled", []):
        i, j = pair["axes"]
        if i >= len(axes) or j >= len(axes):
            continue
        out.setdefault(i, []).append({"axis": axes[j]["name"],
                                      "shared_bits": pair["shared_bits"]})
        out.setdefault(j, []).append({"axis": axes[i]["name"],
                                      "shared_bits": pair["shared_bits"]})
    return out


def decompose(rec, alias_text):
    """One row per declared axis from a Layer 2 alias, tail slots ELIDED."""
    parts = alias_text.split(".")
    tokens = parts[1:] if parts and parts[0] == rec.get("mnemonic") else parts
    coupling = _coupling_rows(rec)
    rows = []
    for i, ax in enumerate(rec["axes"]):
        elided = i >= len(tokens)
        partners = coupling.get(i, [])
        classes = []
        if elided:
            classes.append("ELIDED")
        if partners:
            classes.append("COUPLED")
        rows.append({
            "index": i,
            "name": ax["name"],
            "slot": ax["slot"],
            "kind": ax["kind"],
            "bits": ax["bits"],
            "token": None if elided else tokens[i],
            "elided": elided,
            "vocabulary": ax["tokens"],
            "elided_values": ax.get("elided_values", 0),
            "coupled_with": partners,
            "classes": classes,
        })
    extra = tokens[len(rec["axes"]):]
    return rows, extra


def explain_alias(rec, alias_text, wval=None, matched_by=None):
    """Structured explanation of one encoding. `alias_text` is the instruction head; a known `wval`
    upgrades the verdict from the text to the encoding.
    """
    entry = alias_map(rec).get(alias_text)
    classes = []
    notes = []

    map_status = None
    measured_text = None
    if wval is not None:
        measured_text, map_status = map_lookup(rec, wval)
        if map_status == "illegal":
            classes.append("ILLEGAL")
            notes.append(
                f"window value {wval} is absent from the exhaustive Layer 0 map "
                f"({rec['legal']:,} legal of {rec['domain_size']:,}) — ILLEGAL")
        elif map_status == "map_omitted":
            notes.append(rec.get("map_omitted") or
                         "per-encoding resolution unavailable in this index")

    if entry is None and "ILLEGAL" not in classes:
        classes.append("ILLEGAL")
        notes.append(
            f"{alias_text!r} is not among the {len(rec['aliases']):,} compound "
            f"aliases measured for {rec['variant']} — ILLEGAL")

    if entry is not None and entry["n"] > 1:
        # Structural only; both surfaces show it in the header.
        classes.append("ALIAS")

    rows, extra = decompose(rec, alias_text) if entry is not None else ([], [])
    if any("COUPLED" in r["classes"] for r in rows):
        classes.append("COUPLED")
    if any(r["elided"] for r in rows):
        classes.append("ELIDED")
    if extra:
        notes.append(
            f"{len(extra)} token(s) beyond the {len(rec['axes'])} measured axes: "
            f"{'.'.join(extra)} — not covered by this factoring")

    out = {
        "available": True,
        "arch": rec["arch"],
        "variant": rec["variant"],
        "matched_by": matched_by,
        "mnemonic": rec["mnemonic"],
        "opcode": rec["opcode"],
        "alias": alias_text,
        "alias_known": entry is not None,
        "encodings": entry["n"] if entry else 0,
        "canonical_window_value": entry["w"] if entry else None,
        "classes": sorted(set(classes)),
        "axes": rows,
        "extra_tokens": extra,
        "notes": notes,
        "window": {
            "bits": rec["window_bits"],
            "value": wval,
            "status": map_status,
            "measured_text": measured_text,
            "render_agrees": (None if measured_text is None
                              else measured_text == alias_text),
        },
        "counts": {
            "legal": rec["legal"],
            "domain": rec["domain_size"],
            "distinct_aliases": len(rec["aliases"]),
            "axes": len(rec["axes"]),
            "coupled_pairs": len(rec.get("coupled", [])),
        },
        "provenance": {
            "map_included": rec.get("map_included", False),
        },
    }
    # Schema render vs oracle map disagreement is the strongest signal here; never fold it into
    # notes.
    if measured_text is not None and measured_text != alias_text:
        out["classes"] = sorted(set(out["classes"]) | {"ILLEGAL"})
        out["notes"].insert(0, (
            f"RENDER DISAGREEMENT: Layer 0 measured {measured_text!r} for window "
            f"value {wval}, the decode rendered {alias_text!r}"))
    return out


# The most aliases one answer sequence-matches. A record holds up to 24,576, and matching each held the viewer's
# assembler lock for seconds a line.
NEAREST_MATCH_MAX = 256


def nearest_legal(rec, alias_text, limit=5):
    """Nearest measured-legal aliases to a rejected one, by token set difference then sequence
    similarity. Only an alias within the limit-th smallest difference can rank, so only those are
    matched, and at most NEAREST_MATCH_MAX of them, the fewest-differing first, then in alias order:
    a head that ties with more ranks among those only."""
    parts = alias_text.split(".")
    want = set(parts[1:]) if parts and parts[0] == rec.get("mnemonic") else set(parts)
    diffs = [(len(want ^ set(a["t"].split(".")[1:])), a["t"], a) for a in rec["aliases"]]
    if not diffs or limit <= 0:
        return []
    cutoff = heapq.nsmallest(limit, (d for d, _t, _a in diffs))[-1]
    near = heapq.nsmallest(NEAREST_MATCH_MAX, ((d, t, a) for d, t, a in diffs if d <= cutoff),
                           key=lambda x: x[:2])
    scored = sorted((diff, -difflib.SequenceMatcher(None, alias_text, t).ratio(), t, a["n"], a["w"])
                    for diff, t, a in near)
    return [{"alias": t, "encodings": n, "canonical_window_value": w,
             "tokens_differing": d}
            for d, _s, t, n, w in scored[:limit]]


def advise_text(idx, text, limit=5):
    """Layer verdict for a line the assembler was asked to build, by mnemonic across every family
    record (a head legal in any is never called ILLEGAL). None without layer data (all but
    F2FP/F2F/FRND)."""
    if idx is None:
        return None
    head = head_of(text)
    if not head:
        return None
    mnem = head.split(".")[0]
    cands = [rec for rec in idx.variants.values() if rec.get("mnemonic") == mnem]
    if not cands:
        return None
    carriers = []
    for rec in cands:
        entry = alias_map(rec).get(head)
        if entry is not None:
            carriers.append({"variant": rec["variant"], "opcode": rec["opcode"],
                             "encodings": entry["n"],
                             "canonical_window_value": entry["w"]})
    if carriers:
        return {
            "available": True, "arch": idx.arch, "alias": head,
            "classes": (["ALIAS"] if any(c["encodings"] > 1 for c in carriers)
                        else []),
            "legal": True, "carriers": carriers,
            "advice": (f"{head} is a measured-legal compound alias on "
                       f"{', '.join(c['variant'] for c in carriers)}"),
        }
    near = []
    seen = set()
    for rec in cands:
        for n in nearest_legal(rec, head, limit):
            if n["alias"] in seen:
                continue
            seen.add(n["alias"])
            near.append(dict(n, variant=rec["variant"]))
    near.sort(key=lambda n: n["tokens_differing"])
    near = near[:limit]
    scanned = sorted(r["variant"] for r in cands)
    return {
        "available": True, "arch": idx.arch, "alias": head,
        "classes": ["ILLEGAL"], "legal": False,
        "carriers": [], "nearest_legal": near,
        "variants_scanned": scanned,
        "advice": (
            f"[ILLEGAL] {head} is absent from the exhaustive Layer 0 map of "
            f"every {mnem} opcode measured on {idx.arch} "
            f"({', '.join(scanned)}). Nearest measured-legal combinations: "
            + "; ".join(f"{n['alias']} ({n['tokens_differing']} token(s) differ)"
                        for n in near)),
    }


def coupled_advice(ex):
    """The COUPLED warning naming partners, only for axes that carry a token; or None."""
    if not ex.get("available") or "COUPLED" not in ex.get("classes", []):
        return None
    parts = []
    for r in ex["axes"]:
        if r["elided"] or not r["coupled_with"]:
            continue
        partners = ", ".join(p["axis"] for p in r["coupled_with"])
        parts.append(f"{r['name']}={r['token']} shares bits with {partners}")
    if not parts:
        return None
    return ("[COUPLED] " + "; ".join(parts)
            + " — these axes are not independently settable")


class BadPattern(ValueError):
    pass


def compile_pattern(pattern, ignore_case=True):
    try:
        return re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as exc:
        raise BadPattern(str(exc)) from exc


def search_aliases(idx, pattern, mnemonic=None, vk=None, limit=200, offset=0,
                   ignore_case=True):
    """Regex over Layer 2 aliases per arch + opcode family, with totals so zero is a measured zero.
    Regex over Layer 2 aliases per arch + opcode family, with totals so zero is a measured zero."""
    rx = compile_pattern(pattern, ignore_case)
    hits, total, scanned = [], 0, 0
    for key in sorted(idx.variants):
        rec = idx.variants[key]
        if vk and key != vk:
            continue
        if mnemonic and rec.get("mnemonic") != mnemonic:
            continue
        scanned += 1
        for a in rec["aliases"]:
            if not rx.search(a["t"]):
                continue
            total += 1
            if total <= offset or len(hits) >= limit:
                continue
            hits.append({
                "alias": a["t"],
                "variant": key,
                "mnemonic": rec["mnemonic"],
                "opcode": rec["opcode"],
                "encodings": a["n"],
                "canonical_window_value": a["w"],
                "classes": (["ALIAS"] if a["n"] > 1 else []),
            })
    return {
        "available": True,
        "arch": idx.arch,
        "pattern": pattern,
        "matched": total,
        "returned": len(hits),
        "offset": offset,
        "limit": limit,
        "variants_scanned": scanned,
        "results": hits,
    }


def variant_profile(rec, matched_by=None, alias_preview=24):
    """Variant-level profile: axes, emissions, coupled pairs and the alias census, with no encoding
    in view."""
    coupling = _coupling_rows(rec)
    axes = []
    for i, ax in enumerate(rec["axes"]):
        axes.append({
            "index": i,
            "name": ax["name"],
            "slot": ax["slot"],
            "kind": ax["kind"],
            "bits": ax["bits"],
            "vocabulary": ax["tokens"],
            "elided_values": ax.get("elided_values", 0),
            "coupled_with": coupling.get(i, []),
            "classes": (["COUPLED"] if coupling.get(i) else []),
        })
    return {
        "available": True,
        "kind": "variant_profile",
        "arch": rec["arch"],
        "variant": rec["variant"],
        "matched_by": matched_by,
        "mnemonic": rec["mnemonic"],
        "opcode": rec["opcode"],
        "window_bits": rec["window_bits"],
        "axes": axes,
        "coupled": rec.get("coupled", []),
        "alias": rec["alias"],
        "alias_preview": [dict(a) for a in rec["aliases"][:alias_preview]],
        "counts": {
            "legal": rec["legal"],
            "domain": rec["domain_size"],
            "distinct_aliases": len(rec["aliases"]),
            "axes": len(rec["axes"]),
            "coupled_pairs": len(rec.get("coupled", [])),
        },
        "provenance": {
            "map_included": rec.get("map_included", False),
            "map_omitted": rec.get("map_omitted"),
        },
    }


def discriminating_bits(cands):
    """Bits that separate co-opcode candidates, excluding every candidate's swept window."""
    words = []
    winmask = 0
    for c in cands:
        bw = c.get("base_word_be_hex")
        if not bw:
            return 0, []
        words.append(int(bw, 16))
        for b in c["window_bits"]:
            winmask |= 1 << b
    diff = 0
    for w in words[1:]:
        diff |= w ^ words[0]
    return diff & ~winmask, words


def disambiguate(cands, ic=None, alias=None):
    """(record, how, remaining): decide by the encoding's discriminating bits, then by unique alias
    membership; otherwise the first, with the rest disclosed.
    """
    if not cands:
        return None, "absent", []
    if len(cands) == 1:
        return cands[0], "opcode", []
    pool = list(cands)
    if ic is not None:
        dbits, words = discriminating_bits(pool)
        if dbits:
            keep = [c for c, w in zip(pool, words)
                    if (ic & dbits) == (w & dbits)]
            if len(keep) == 1:
                return keep[0], "opcode+encoding", [c["variant"] for c in pool
                                                    if c is not keep[0]]
            if keep:
                pool = keep
    if alias:
        keep = [c for c in pool if alias in alias_map(c)]
        if len(keep) == 1:
            return keep[0], "opcode+alias", [c["variant"] for c in cands
                                             if c is not keep[0]]
        if keep:
            pool = keep
    return pool[0], "opcode_ambiguous", [c["variant"] for c in cands
                                         if c is not pool[0]]


def unavailable(reason, **extra):
    out = {"available": False, "reason": reason}
    out.update(extra)
    return out


def explain_instruction(arch, ic=None, vk=None, opcode_int=None, mnemonic=None,
                        rendered_text=None, index=None):
    """Explain one decoded instruction (the single entry point for both surfaces); `ic` upgrades the
    verdict to the encoding when the value map is indexed. `available: False` without layer data.
    """
    idx = index if index is not None else load_index(arch)
    if idx is None:
        return unavailable(f"no F2FP layer index for {arch}", arch=arch)
    alias = head_of(rendered_text) if rendered_text else None
    also = []
    if vk and vk in idx.variants:
        rec, how = idx.variants[vk], "variant_key"
    elif opcode_int is not None:
        rec, how, also = disambiguate(
            idx.candidates(opcode_int, mnemonic), ic=ic, alias=alias)
    else:
        rec, how = None, "absent"
    if rec is None:
        return unavailable(
            f"no layer artifact for this opcode on {arch}", arch=arch)
    wval = window_value(ic, rec["window_bits"]) if ic is not None else None
    if alias is None:
        if wval is None:
            # No encoding in view: answer the variant-level question.
            return _with_siblings(variant_profile(rec, matched_by=how), also, rec)
        measured, status = map_lookup(rec, wval)
        if status != "ok":
            prof = variant_profile(rec, matched_by=how)
            prof["notes"] = [
                "an encoding was supplied but no decoded text, and this "
                "variant's value map is not in the index — showing the "
                "variant profile only"]
            return _with_siblings(prof, also, rec)
        alias = measured
    return _with_siblings(
        explain_alias(rec, alias, wval=wval, matched_by=how), also, rec)


def _with_siblings(out, also, rec):
    """Always name the co-opcode records not used, and whether the choice was evidence-based."""
    if not also:
        return out
    out["also_measured"] = also
    out["ambiguous"] = out.get("matched_by") == "opcode_ambiguous"
    note = ("opcode " + str(rec.get("opcode")) + " on " + str(rec.get("arch"))
            + " carries " + str(len(also) + 1) + " separate layer measurements ("
            + ", ".join([rec["variant"]] + list(also)) + ")")
    if out["ambiguous"]:
        note += (" and nothing in this request distinguishes them — showing "
                 + rec["variant"] + ", the first by name")
    else:
        note += (" — " + rec["variant"] + " was selected by "
                 + str(out.get("matched_by")))
    out.setdefault("notes", []).insert(0, note)
    return out


def fmt_bits(bits, cap=None):
    if not bits:
        return "-"
    runs, start, prev = [], bits[0], bits[0]
    for b in bits[1:]:
        if b == prev + 1:
            prev = b
            continue
        runs.append((start, prev))
        start = prev = b
    runs.append((start, prev))
    out = ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)
    if cap and len(out) > cap:
        out = out[:cap - 1] + "…"
    return out


def head_of(text):
    """Mnemonic + modifiers before the first space, predicate stripped (as layer0_map.py:head_of).
    Mnemonic + modifiers before the first space, predicate stripped (as layer0_map.py:head_of)."""
    t = (text or "").strip()
    if t.startswith("@"):
        t = t.split(None, 1)[1] if " " in t else t
    return t.split(None, 1)[0] if t else ""


def format_explain(ex, indent="  "):
    if not ex.get("available"):
        return f"{indent}{ex.get('reason', 'no F2FP layer data for this instruction')}"
    L = []
    c = ex["counts"]
    match_note = {"variant_key": "matched by variant key",
                  "opcode": f"matched by opcode {ex['opcode']}",
                  }.get(ex.get("matched_by"), ex.get("matched_by") or "")
    L.append(f"{indent}F2FP layer model — {ex['arch']}  {ex['variant']}"
             + (f"  ({match_note})" if match_note else ""))

    L.append(f"{indent}  Layer 2 alias   {ex['alias']}")
    if not ex["alias_known"]:
        L.append(f"{indent}                  [ILLEGAL] absent from the "
                 f"{c['distinct_aliases']:,} measured aliases")
    elif ex["encodings"] > 1:
        L.append(f"{indent}                  [ALIAS] {ex['encodings']} encodings "
                 f"render this text; canonical writer = window value "
                 f"{ex['canonical_window_value']}")
    else:
        L.append(f"{indent}                  1 encoding (no alias ambiguity)")

    w = ex["window"]
    if w.get("value") is not None:
        verdict = {"ok": "legal (present in the exhaustive Layer 0 map)",
                   "illegal": "[ILLEGAL] absent from the Layer 0 map",
                   "map_omitted": "not resolvable from this index"}.get(
                       w.get("status"), str(w.get("status")))
        L.append(f"{indent}  window          bits {fmt_bits(w['bits'], 46)}  "
                 f"value {w['value']}  →  {verdict}")
        if w.get("render_agrees") is False:
            L.append(f"{indent}                  RENDER DISAGREEMENT: Layer 0 "
                     f"measured {w['measured_text']!r}")
    else:
        L.append(f"{indent}  window          bits {fmt_bits(w['bits'], 46)}  "
                 f"(no encoding supplied — text-level verdict only)")

    L.append("")
    L.append(f"{indent}  axes (Layer 1)  {c['axes']} axes, {c['coupled_pairs']} "
             f"coupled pairs, {c['legal']:,} legal of {c['domain']:,}")
    L.append(f"{indent}    {'slot':<5}{'token':<20}{'bits':<30}notes")
    for r in ex["axes"]:
        tok = r["token"] if not r["elided"] else "—"
        notes = []
        if r["elided"]:
            notes.append("[ELIDED] default suppressed in text")
        if r["coupled_with"]:
            partners = ", ".join(
                f"{p['axis']}({len(p['shared_bits'])}b)" for p in r["coupled_with"])
            notes.append(f"[COUPLED] shares bits with {partners}")
        L.append(f"{indent}    {r['slot']:<5}{tok:<20}"
                 f"{fmt_bits(r['bits'], 29):<30}{'; '.join(notes)}")
        if not r["elided"] and r["kind"] == "multi_valued":
            L.append(f"{indent}    {'':<5}{'':<20}{'':<30}"
                     f"vocabulary: {', '.join(r['vocabulary'][:10])}"
                     + (" …" if len(r["vocabulary"]) > 10 else ""))

    for n in ex["notes"]:
        L.append(f"{indent}  ! {n}")
    return "\n".join(L)


def combination_text(rec, tokens):
    toks = [t for t in tokens if t]
    return ".".join([rec["mnemonic"]] + toks) if toks else rec["mnemonic"]


def combination_status(rec, tokens):
    """Legality from Layer 0 membership: legal_when has no predicate language, so a miss is a
    measured ILLEGAL."""
    text = combination_text(rec, tokens)
    entry = alias_map(rec).get(text)
    return {
        "alias": text,
        "legal": entry is not None,
        "encodings": entry["n"] if entry else 0,
        "canonical_window_value": entry["w"] if entry else None,
        "classes": (["ALIAS"] if entry and entry["n"] > 1 else
                    ([] if entry else ["ILLEGAL"])),
    }


def axis_options(rec, chosen):
    """Per-axis token options with a legality verdict for swapping just that token; `chosen`
    parallels rec["axes"]."""
    amap = alias_map(rec)
    sel = [t or None for t in chosen]
    sel += [None] * (len(rec["axes"]) - len(sel))
    coupling = _coupling_rows(rec)
    # Elision is tail-only, so nothing past the first empty slot is assignable: a token there would
    # land in an earlier slot.
    first_gap = next((i for i, t in enumerate(sel) if t is None), len(sel))
    out = []
    for i, ax in enumerate(rec["axes"]):
        if i > first_gap:
            out.append({
                "index": i, "name": ax["name"], "slot": ax["slot"],
                "kind": ax["kind"], "bits": ax["bits"], "selected": sel[i],
                "coupled_with": coupling.get(i, []), "options": [],
                "blocked": True,
                "blocked_reason": (
                    f"slot{first_gap} elides, and elision is tail-only — set it "
                    "before this one"),
            })
            continue
        opts = []
        for tok in list(ax["tokens"]) + [None]:
            trial = list(sel)
            trial[i] = tok
            text = combination_text(rec, trial)
            entry = amap.get(text)
            opts.append({
                "token": tok,
                "elided": tok is None,
                "legal": entry is not None,
                "alias": text,
                "encodings": entry["n"] if entry else 0,
            })
        out.append({
            "index": i,
            "name": ax["name"],
            "slot": ax["slot"],
            "kind": ax["kind"],
            "bits": ax["bits"],
            "selected": sel[i],
            "coupled_with": coupling.get(i, []),
            "options": opts,
            "blocked": False,
        })
    return out


def family_summary(idx):
    out = []
    for key in sorted(idx.variants):
        rec = idx.variants[key]
        out.append({
            "variant": key,
            "mnemonic": rec["mnemonic"],
            "opcode": rec["opcode"],
            "aliases": len(rec["aliases"]),
            "legal": rec["legal"],
            "domain": rec["domain_size"],
            "axes": len(rec["axes"]),
            "coupled_pairs": len(rec.get("coupled", [])),
            "map_included": rec.get("map_included", False),
        })
    return out
