"""Per-architecture timing results for the viewer."""
from __future__ import annotations

import functools
import json
import os
import re
import sys
import threading
from collections.abc import Mapping

import schema_decode as SD
import viewerstore as VS
from viewer.server import config as VC
from viewer.server import evidence as EV
from viewer.server.cache import LRU, PER_ARCH, file_identity
from viewer.server.http import _qs

# Cadence (solo cy/op) is not a pipe peak. Stale legacy keys lose cadence; pipe may rekey only 1:1.
# Encoded records bind by their exact 128-bit word.
MEASURED_FILES = ("throughput.json", "pipeline.json", "latency.jsonl.gz",
                  "manifest.summary.json")
_THR_KEEP = ("variant", "base", "text", "mode", "cyop", "occ_cyop_agg", "occ_ops_per_cy")
_PIPE_KEEP = ("variant", "base", "attributed", "attributed_ports", "multi_pipe", "fallback")
_PIPE_CLASSIFY_KEEP = ("primary_pipe", "status")
_LAT_KEEP = ("arch", "producer_op", "consumer_class", "latency_cy")


def _pick(rec: dict, keys) -> dict:
    return {k: rec[k] for k in keys if rec.get(k) is not None}


def _wiki_isa_data_root(app) -> "str | None":
    """Census data root (measured/data/isa): WIKI_ISA_DATA, then the sibling walk-up, then None."""
    env = app.cfg.wiki_isa_data
    if env:
        p = os.path.expanduser(env)
        return p if os.path.isdir(p) else None
    d = app.viewer_dir
    for _ in range(8):
        cand = os.path.join(d, "measured", "data", "isa")
        if os.path.isdir(cand):
            return cand
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return None


def measured_dir(app, arch: str) -> "str | None":
    root = _wiki_isa_data_root(app)
    if not root:
        return None
    p = os.path.join(root, arch)
    return p if os.path.isdir(p) else None


def _measured_identity(dirpath: str) -> tuple:
    return tuple(file_identity(os.path.join(dirpath, f))
                 for f in MEASURED_FILES)


def _load_json_or_none(path: str, what: str, arch: str, *, detail: bool = True):
    """The JSON at `path`, or None. `detail=False` names the error by its type only, because its
    message names the file, which a request chose."""
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as e:
        print(f"measured[{arch}]: {what} unreadable ({e if detail else type(e).__name__}) — "
              "treating as absent", file=sys.stderr)
        return None


def _measured_build(app, arch: str, dirpath: str) -> dict:
    """Read one arch's census into the served view; a broken file drops only its own axis."""
    summary = _load_json_or_none(
        os.path.join(dirpath, "manifest.summary.json"), "manifest summary",
        arch) or {}
    schema_path = app.arch_paths.get(arch)
    want_sha = summary.get("schema_sha")
    vk_stale = None
    if schema_path and isinstance(want_sha, str) and want_sha:
        vk_stale = EV._legality_schema_sha_reason(schema_path, want_sha)
    elif schema_path:
        vk_stale = "census declares no schema hash"

    by_vk: dict = {}
    by_base: dict = {}
    # Encoded or unbound records never enter the legacy key index.
    enc_records: list = []
    enc_refused: list = []

    def base_ent(base: str) -> dict:
        return by_base.setdefault(str(base), {"pipe": [], "latency": [],
                                              "vks": []})

    def encoded(rec: dict, picked: dict, kind: str, slot: str, vk) -> bool:
        """False for a legacy record; True once filed as encoded or refused."""
        ident, state, why = _encoding_identity(rec, arch)
        if state == "legacy":
            return False
        row = {"kind": kind, "slot": slot, "census_vk": vk,
               "unit": rec.get("unit"), "text": str(rec.get("text") or ""),
               "base": rec.get("base") if isinstance(rec.get("base"), str)
               else None}
        if ident is None:
            enc_refused.append(dict(row, state=state, reason=why,
                                    encoding=_encoding_excerpt(rec)))
        else:
            enc_records.append(dict(row, ident=ident, rec=picked))
        return True

    thr = _load_json_or_none(os.path.join(dirpath, "throughput.json"),
                             "throughput", arch)
    n_thr = 0
    if isinstance(thr, list):
        for rec in thr:
            if not isinstance(rec, dict):
                continue
            vk = rec.get("variant")
            if not isinstance(vk, str) or not vk:
                continue
            if rec.get("superseded_by"):
                continue
            n_thr += 1
            slot = "saturated" if rec.get("mode") != "solo" else "throughput"
            picked = _pick(rec, _THR_KEEP)
            if encoded(rec, picked, "throughput", slot, vk):
                continue
            ent = by_vk.setdefault(vk, {})
            ent[slot] = picked
            ent.setdefault(slot + "_by_text", {})[
                str(rec.get("text") or "")] = picked
            b = rec.get("base")
            if isinstance(b, str):
                e = base_ent(b)
                if vk not in e["vks"]:
                    e["vks"].append(vk)

    pipe = _load_json_or_none(os.path.join(dirpath, "pipeline.json"),
                              "pipeline", arch)
    n_pipe = 0
    if isinstance(pipe, list):
        for rec in pipe:
            if not isinstance(rec, dict):
                continue
            b = rec.get("base")
            if not isinstance(b, str) or b == "HARNESS-BASELINE":
                continue          # the calibration kernel, not an instruction
            # A record with `superseded_by` is withdrawn.
            if rec.get("superseded_by"):
                continue
            out = _pick(rec, _PIPE_KEEP)
            cl = rec.get("classify")
            if isinstance(cl, dict):
                out["classify"] = _pick(cl, _PIPE_CLASSIFY_KEEP)
            n_pipe += 1
            vk = rec.get("variant")
            if encoded(rec, out, "pipe", "pipe",
                       vk if isinstance(vk, str) and vk else None):
                continue
            base_ent(b)["pipe"].append(out)
            if isinstance(vk, str) and vk:
                by_vk.setdefault(vk, {})["pipe"] = out

    lat_path = os.path.join(dirpath, "latency.jsonl.gz")
    n_lat = 0
    if os.path.exists(lat_path):
        try:
            import gzip
            with gzip.open(lat_path, "rt") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        continue
                    out = _pick(rec, _LAT_KEEP)
                    op = rec.get("producer_op", "")
                    n_lat += 1
                    base_ent(str(op).split(".")[0])["latency"].append(out)
        except (OSError, json.JSONDecodeError, EOFError) as e:
            print(f"measured[{arch}]: latency unreadable ({e}) — absent",
                  file=sys.stderr)

    meta = {"schema_sha": want_sha}
    # Stale legacy pipe stays for verified rekeying, never cadence.
    pipe_by_census_vk = ({vk: v["pipe"] for vk, v in by_vk.items()
                          if isinstance(v, dict) and v.get("pipe")}
                         if vk_stale else {})
    return {"meta": meta,
            "by_vk": {} if vk_stale else by_vk,
            "pipe_by_census_vk": pipe_by_census_vk,
            "by_base": by_base,
            "vk_stale": vk_stale,
            "enc_records": enc_records,
            "enc_refused": enc_refused,
            "counts": {"throughput_records": 0 if vk_stale else n_thr,
                       "variants": 0 if vk_stale else len(by_vk),
                       "pipe_units": n_pipe, "latency_pairs": n_lat,
                       "encoded_records": len(enc_records),
                       "encoding_refused": len(enc_refused)}}


def census_view(app, arch: str) -> "dict | None":
    """The arch's census view, lazy and identity-cached; None without a census."""
    with app.measured.reg.lock:
        dirpath = measured_dir(app, arch)
        identity = _measured_identity(dirpath) if dirpath else None
        schema_identity = file_identity(app.arch_paths.get(arch))
        cached = app.measured.reg.store.get(arch)
        if (cached is not None and cached["identity"] == identity
                and cached["schema_identity"] == schema_identity):
            return cached["value"] or None
        value: object = False
        if dirpath and any(i is not None for i in (identity or ())):
            built = _measured_build(app, arch, dirpath)
            if any(built["counts"].values()):
                value = built
        app.measured.reg.store[arch] = {"identity": identity,
                           "schema_identity": schema_identity, "value": value}
        app.measured.reg.version += 1
        return app.measured.reg.store[arch]["value"] or None


# Encoded measurements need exact word routing and gate-text equality; encoding_unbound refuses;
# only records with neither marker are legacy.
_ENC_SCHEMA = "isacensus-encoding@1"

_ENC_BINDING_STATES = {
    "bound": "routed under the served schema; our decode equals the gate "
             "text (whitespace / trailing ';' ignored). Not a re-measurement.",
    "decode_mismatch": "routed, but the served schema decodes the word to "
                       "different text",
    "gate_missing": "record carries no gate_sass to compare",
    "unroutable": "no variant of the served schema routes the word",
    "router_unavailable": "served schema or decode engine unavailable; "
                          "retried on the next request",
    "unbound": "producer stamped no word for the measured spelling",
    "malformed": "encoding block rejected (word, scope, text, arch or "
                 "schema identity)",
    "pending": "not routed yet: the matrix never loads a sibling schema; a "
               "per-variant or per-opcode request for the arch binds it",
}

# Cached per registry object; census/schema changes rebuild, sibling evictions do not.
_ENC_REFUSED_MAX = 40         # refusal diagnostics served per entry

_ENC_EXCERPT_KEYS = ("schema", "scope", "arch", "schema_sha256", "schema_sha",
                     "ic_hex", "ic_raw", "gate_vk", "text")

_HEX = frozenset("0123456789abcdef")

_ROUTE_CHUNK = 512            # words per engine round trip


def _is_hex(s, n=None) -> bool:
    return (isinstance(s, str) and bool(s) and (n is None or len(s) == n)
            and set(s.lower()) <= _HEX)


def _ic_strict(value) -> int:
    """128-bit word from an int or 32-hex string; never masks."""
    if isinstance(value, bool):
        raise ValueError("word is a bool")
    if isinstance(value, int):
        if value < 0 or value >> 128:
            raise ValueError(f"word outside 128 bits: {value}")
        return value
    if isinstance(value, str):
        s = value.strip().lower()
        s = s[2:] if s.startswith("0x") else s
        if not _is_hex(s, 32):
            raise ValueError(f"word is not 32 hex digits: {value!r}")
        return int(s, 16)
    raise ValueError(f"word has type {type(value).__name__}")


def _encoding_excerpt(rec: dict) -> dict:
    block = rec.get("encoding")
    if not isinstance(block, dict):
        return {"type": type(block).__name__}
    return {k: str(block.get(k))[:80] for k in _ENC_EXCERPT_KEYS
            if k in block}


def _encoding_fault(rec: dict, block, arch: str) -> "str | None":
    """Why `block` cannot identify `rec`'s measurement, or None."""
    if not isinstance(block, dict):
        return "encoding is not an object"
    if block.get("schema") != _ENC_SCHEMA:
        return f"unknown encoding schema {block.get('schema')!r}"
    if block.get("scope") != "gate-word":
        return f"unsupported encoding scope {block.get('scope')!r}"
    a = block.get("arch")
    if not isinstance(a, str) or VC.canonical_arch(a) != arch:
        return f"encoding stamped for {a!r}, served registry is {arch}"
    ra = rec.get("arch")
    if isinstance(ra, str) and ra and VC.canonical_arch(ra) != arch:
        return f"record arch {ra} contradicts registry arch {arch}"
    full = block.get("schema_sha256")
    if not _is_hex(full, 64):
        return "encoding schema_sha256 is not 64 hex digits"
    # Legacy 16-hex prefixes compare as prefixes.
    for who, short in (("encoding", block.get("schema_sha")),
                       ("record", rec.get("schema_sha"))):
        if short is not None and not (
                _is_hex(short) and 8 <= len(short) <= 64
                and full.lower().startswith(short.lower())):
            return f"{who} schema_sha is not a prefix of schema_sha256"
    text = block.get("text")
    if not isinstance(text, str) or not text.strip():
        return "encoding names no text"
    if str(rec.get("text") or "").strip() != text.strip():
        return "encoding text differs from the record text"
    try:
        ic = _ic_strict(block.get("ic_hex"))
        if "ic_raw" in block and _ic_strict(block["ic_raw"]) != ic:
            return "ic_raw contradicts ic_hex"
    except ValueError as e:
        return f"word: {e}"
    if not isinstance(block.get("gate_vk"), str) or not block["gate_vk"]:
        return "encoding names no gate_vk"
    gs = block.get("gate_sass")
    if gs is not None and not isinstance(gs, str):
        return "gate_sass is not a string"
    return None


def _encoding_identity(rec: dict, arch: str) -> tuple:
    """`(identity | None, state, reason)`; state is "ok", "legacy",
    "unbound" or "malformed"."""
    if "encoding" not in rec and "encoding_unbound" not in rec:
        return None, "legacy", None
    block = rec.get("encoding")
    if "encoding_unbound" in rec:
        if block is not None:
            return None, "malformed", "record carries both encoding and " \
                                      "encoding_unbound"
        return None, "unbound", str(rec.get("encoding_unbound")
                                    or _ENC_BINDING_STATES["unbound"])
    why = _encoding_fault(rec, block, arch)
    if why:
        return None, "malformed", why
    ic = _ic_strict(block["ic_hex"])
    gs = block.get("gate_sass")
    return {"ic": ic, "ic_hex": f"{ic:032x}",
            "schema_sha256": block["schema_sha256"].lower(),
            "gate_vk": block["gate_vk"],
            "gate_sass": gs if isinstance(gs, str) and gs.strip() else None,
            }, "ok", None


def _sass_gate_key(text) -> str:
    """Our decode vs the producer's gate text: trailing `;` dropped, whitespace and comma spacing
    normalised; any other difference counts.
    """
    s = str(text or "").strip()
    while s.endswith(";"):
        s = s[:-1].rstrip()
    s = re.sub(r"\s*,\s*", ", ", s)
    return re.sub(r"\s+", " ", s).strip()


def _served_schema(app, arch: str) -> tuple:
    """(schema, sha256) this process decodes `arch` with; raises like `_arch_ctx`."""
    ctx = app.arch_ctx(arch)
    return (app.schema, app.schema_sha256) if ctx is None else (ctx["schema"],
                                                        ctx["sha256"])


def _route_words(schema: dict, ics: list) -> tuple:
    """({ic: (vk, sass)}, error): one batched route, then batched decodes. Any failure or miscount
    is ({}, error): partial is not a result."""
    try:
        vks = SD.find_variant_keys(schema, ics)
        if len(vks) != len(ics):
            raise RuntimeError(f"routed {len(vks)} of {len(ics)} words")
        by_vk: dict = {}
        for ic, vk in zip(ics, vks):
            by_vk.setdefault(vk, []).append(ic)
        out = {ic: (None, None) for ic in by_vk.pop(None, ())}
        for vk, words in by_vk.items():
            v = schema["variants"][vk]
            for i in range(0, len(words), _ROUTE_CHUNK):
                chunk = words[i:i + _ROUTE_CHUNK]
                for ic, sass in zip(chunk, SD.decode_ics(v, chunk)):
                    out[ic] = (vk, sass)
    except Exception as exc:
        return {}, f"router failed: {type(exc).__name__}: {exc}"
    return out, None


def _empty_binding() -> dict:
    return {"by_vk": {}, "by_base": {}, "refused": {}, "router_error": None,
            "counts": {}, "served_schema_sha256": None}


def _encoding_bind(app, reg: dict, arch: str,
                   resident_only: bool = False) -> "dict | None":
    """`reg`'s encoded records routed under _served_schema, cached per registry object unless any
    record was router_unavailable. `resident_only` (the matrix) returns None (pending) rather
    than load a sibling context."""
    if not reg.get("enc_records"):
        return _empty_binding()
    with app.measured.enc_bind_lock:
        hit = app.measured.enc_bind.get(arch)
        if hit is not None and hit["reg"] is reg:
            return hit["value"]
    if resident_only and arch != app.arch:
        return None
    error = None
    try:
        schema, served_sha = _served_schema(app, arch)
    except Exception as exc:
        schema, served_sha, error = None, None, f"served schema: {exc}"
    records = reg["enc_records"]
    routed: dict = {}
    if not error:
        routed, error = _route_words(
            schema, sorted({e["ident"]["ic"] for e in records}))
    value = _empty_binding()
    value.update(served_schema_sha256=served_sha, router_error=error)
    counts: dict = {}
    for e in records:
        ident = e["ident"]
        vk, sass = routed.get(ident["ic"], (None, None))
        binding = {"by": "encoding", "ic_hex": ident["ic_hex"],
                   "census_vk": e["census_vk"], "gate_vk": ident["gate_vk"],
                   "routed_vk": vk,
                   "measured_schema_sha256": ident["schema_sha256"],
                   "served_schema_sha256": served_sha}
        if ident["ic"] not in routed:
            state, reason = "router_unavailable", error or "no routing result"
        elif vk is None:
            state, reason = "unroutable", _ENC_BINDING_STATES["unroutable"]
        elif ident["gate_sass"] is None:
            state, reason = "gate_missing", _ENC_BINDING_STATES["gate_missing"]
        elif sass is None:
            state, reason = "router_unavailable", "no decode for this word"
        else:
            same = _sass_gate_key(sass) == _sass_gate_key(ident["gate_sass"])
            binding.update(gate_sass=ident["gate_sass"], decode_here=sass,
                           decode_match=same)
            state, reason = (("bound", None) if same else
                             ("decode_mismatch",
                              _ENC_BINDING_STATES["decode_mismatch"]))
        binding["state"] = state
        counts[state] = counts.get(state, 0) + 1
        if state != "bound":
            diag = {k: e[k] for k in ("kind", "slot", "census_vk", "unit",
                                      "text", "base")}
            diag.update(state=state, reason=reason, binding=binding)
            keys = {k for k in (e["census_vk"], vk) if k}
            for k in keys or {""}:
                value["refused"].setdefault(k, []).append(diag)
            continue
        binding["rekeyed"] = vk != e["census_vk"]
        rec = dict(e["rec"], binding=binding)
        ent = value["by_vk"].setdefault(vk, {})
        ent[e["slot"]] = rec
        if e["kind"] == "throughput":
            ent.setdefault(e["slot"] + "_by_text", {})[
                f"{e['text']} @{ident['ic_hex']}"] = rec
        if e["base"]:
            b = value["by_base"].setdefault(e["base"], {"pipe": [],
                                                        "vks": []})
            if e["kind"] == "pipe":
                b["pipe"].append(rec)
            elif vk not in b["vks"]:
                b["vks"].append(vk)
    value["counts"] = counts
    if error or counts.get("router_unavailable"):
        app.measured.reg.version += 1  # Transient: no memoized matrix either.
        if arch not in app.measured.enc_bind_down:  # One line per outage.
            app.measured.enc_bind_down.add(arch)
            print(f"encoding bind {arch}: router unavailable — "
                  f"{error or 'incomplete answer'}", file=sys.stderr)
        return value
    with app.measured.enc_bind_lock:
        app.measured.enc_bind[arch] = {"reg": reg, "value": value}
    app.measured.enc_bind_down.discard(arch)
    app.measured.reg.version += 1  # A matrix memoized as pending is stale.
    print(f"encoding bind {arch}: {json.dumps(counts, sort_keys=True)} of "
          f"{len(records)} encoded records under schema {served_sha[:16]}",
          file=sys.stderr)
    return value


# Legacy pipe carries only through oracle-render-equivalent merges with no collision (tagged
# rekeyed_from); cadence needs remeasurement.
_MERGE_VERDICT_OK = "oracle-render-equivalent"


def _schema_merge_view(app, arch: str) -> "tuple[set, dict] | None":
    """(live variant keys, merge log) from a resident parse, else the file; never a new sibling
    context."""
    try:
        if not arch or arch == app.arch:
            schema = app.schema
        else:
            with app.siblings_lock:
                ctx = app.siblings.get(arch)
                schema = ctx.get("schema") if isinstance(ctx, dict) else None
            if schema is None:
                path = app.arch_paths.get(arch)
                if not path:
                    return None
                schema = VS.open_schema(path)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(f"pipe re-key: cannot read {arch} schema: {exc}", file=sys.stderr)
        return None
    variants = schema.get("variants") if isinstance(schema, Mapping) else None
    if not isinstance(variants, Mapping):
        return None
    merged = schema.get("_merged_variants") if isinstance(schema, Mapping) else None
    return set(variants), (merged if isinstance(merged, dict) else {})


def _resolve_merged(vk: str, live: set, merged: dict) -> tuple:
    """Follow a census key to the live variant that absorbed it -> (target, verdict) or (None,
    reason); cycle-guarded, the merge log being producer data."""
    if vk in live:
        return vk, None                    # same key space; nothing to re-key
    seen, cur, verdict = {vk}, vk, None
    while cur in merged:
        rec = merged[cur] if isinstance(merged[cur], dict) else {}
        nxt = rec.get("into")
        if not isinstance(nxt, str) or not nxt:
            return None, "tombstone names no target"
        if rec.get("verified") != _MERGE_VERDICT_OK:
            return None, f"merge not oracle-verified ({rec.get('verified')!r})"
        if nxt in seen:
            return None, "merge cycle"
        seen.add(nxt)
        verdict, cur = rec.get("verified"), nxt
        if cur in live:
            return cur, verdict
    return None, "no tombstone for this census variant key"


def _pipe_rekey(app, arch: str) -> dict:
    """{"map": {live_vk: record}, "refused": reason|None, ...}; map empty when the arch cannot carry
    cleanly."""
    reg = census_view(app, arch)
    if not reg or not reg.get("vk_stale"):
        return {"map": {}, "refused": None}
    census = reg.get("pipe_by_census_vk") or {}
    if not census:
        return {"map": {}, "refused": None}
    with app.measured.pipe_rekey_lock:
        hit = app.measured.pipe_rekey.get(arch)
        if hit is not None and hit.get("reg") is reg:
            return hit["value"]
    view = _schema_merge_view(app, arch)
    if view is None:
        value = {"map": {}, "refused": "the served schema could not be read"}
    else:
        live, merged = view
        mapped: dict = {}
        collided: dict = {}
        skipped: dict = {}
        for cvk, rec in census.items():
            tgt, why = _resolve_merged(cvk, live, merged)
            if tgt is None:
                skipped[cvk] = why
                continue
            if tgt in mapped:
                collided.setdefault(tgt, [mapped[tgt]["rekeyed_from"]]).append(cvk)
                continue
            out = dict(rec)
            out["rekeyed_from"] = cvk
            out["rekey_verified"] = why or "same key"
            out["rekey_census_sha"] = (reg.get("meta") or {}).get("schema_sha")
            mapped[tgt] = out
        if collided:
            names = "; ".join(f"{t} <- {', '.join(s)}"
                              for t, s in list(collided.items())[:3])
            value = {"map": {}, "refused":
                     f"{len(collided)} live variant(s) would receive more than "
                     f"one measured pipe ({names}) — the merge structure here "
                     f"is not 1:1, so no row is carried across"}
        else:
            value = {"map": mapped, "refused": None,
                     "carried": len(mapped), "census_rows": len(census),
                     "not_carried": skipped}
        if value.get("map"):
            print(f"pipe re-key {arch}: carried {len(mapped)}/{len(census)} NCU "
                  f"attributions across the schema generation "
                  f"({len(skipped)} without a verified tombstone)",
                  file=sys.stderr)
        elif value.get("refused"):
            print(f"pipe re-key {arch}: REFUSED — {value['refused']}",
                  file=sys.stderr)
    with app.measured.pipe_rekey_lock:
        app.measured.pipe_rekey[arch] = {"reg": reg, "value": value}
    return value


def _measured_entry(app, arch: str, vk: str, base: str) -> dict:
    """Return only timings for the requested variant or opcode."""
    reg = census_view(app, arch)
    if reg is None:
        return {"available": False}
    out = {"available": True}
    if vk:
        linked = _encoding_bind(app, reg, arch)["by_vk"].get(vk, {})
        current = reg["by_vk"].get(vk, {})
        for slot in ("throughput", "saturated", "pipe"):
            rec = linked.get(slot) or current.get(slot)
            if not rec and slot == "pipe" and reg.get("vk_stale"):
                rec = _pipe_rekey(app, arch)["map"].get(vk)
            if not rec or base and rec.get("base") != base:
                continue
            if slot == "pipe":
                item = _pick(rec, _PIPE_KEEP)
                item["classify"] = _pick(rec.get("classify", {}), _PIPE_CLASSIFY_KEEP)
                item["variant"] = vk
                out[slot] = item
            else:
                recs = dict(current.get(slot + "_by_text") or {})
                recs.update(linked.get(slot + "_by_text") or {})
                selected = [_pick(row, _THR_KEEP) for row in recs.values()
                            if not base or row.get("base") == base]
                if len(selected) > 1:
                    out[slot + "_records"] = selected
                else:
                    out[slot] = _pick(rec, _THR_KEEP)
    pairs = reg["by_base"].get(base, {}).get("latency")
    if pairs:
        out["latency_pairs"] = pairs
    out["has_any"] = len(out) > 1
    return out


def api_measured(app, query_string: str) -> dict:
    """Final per-variant cadence and pipeline, or per-opcode latency."""
    q = _qs(query_string)
    vk, base = EV._q1(q, "vk"), EV._q1(q, "base")
    arch_q, archs, err = EV._axis_archs(app, q)
    if err:
        return err
    if not vk and not base:
        return {"ok": False, "error": "pass vk= and/or base="}
    if len(vk) > 256 or len(base) > 64:
        return {"ok": False, "error": "query too long"}
    if base and not re.fullmatch(r"[A-Za-z0-9_.]+", base):
        return {"ok": False, "error": "bad base"}
    if not base and vk and "." in vk:
        base = (vk.split(".", 1)[1] if "." in vk else vk).split("_", 1)[0]
    out = EV._axis_unavailable(
        app.measured.reg, functools.partial(census_view, app), archs,
        {"ok": True, "available": False, "reason": "no measured-census data "
         "for " + (arch_q or "any known arch")})
    if out:
        return out
    per_arch = {a: _measured_entry(app, a, vk, base) for a in archs}
    return {"ok": True, "available": True, "vk": vk or None, "base": base or None,
            "per_arch": per_arch}


class State:
    def __init__(self, app):
        self.reg = EV._EvidenceRegistry(app, suppresses=False)
        self.enc_bind = LRU(PER_ARCH)
        self.enc_bind_lock = threading.Lock()
        self.enc_bind_down: set = set()
        self.pipe_rekey = LRU(PER_ARCH)
        self.pipe_rekey_lock = threading.Lock()
