"""The viewer's proof and attest acceptance rules, as pure functions.

One copy, shared by the viewer (`viewer/serve.py` `_arch_proof`) and the
deploy gate (`check_served_evidence.py`), so the gate cannot pass evidence
the viewer rejects. Stdlib only: the gate runs under the system python3.
"""
from __future__ import annotations

import re

PROOF_FORMAT = "viewer-arch-proof-v1"
_HEX64 = re.compile(r"[0-9a-f]{64}")


def _is_count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _hex64(v) -> bool:
    return isinstance(v, str) and _HEX64.fullmatch(v) is not None


def proof_problem(doc, arch: str, schema_sha: "str | None" = None,
                  engine_sha: "str | None" = None,
                  schema_available: bool = True) -> "str | None":
    """Why the viewer would reject `doc` as `arch`'s proof.json, or None; None shas check only that
    the proof names one."""
    if not isinstance(doc, dict):
        return "proof root is not an object"
    if doc.get("format") != PROOF_FORMAT:
        return "unsupported proof format"
    if str(doc.get("arch") or "").strip().lower() != arch:
        return "proof architecture does not match"
    if bool(doc.get("schema_available")) != schema_available:
        return "proof schema availability does not match deployment"
    if schema_available:
        want = doc.get("schema_sha256")
        if not _hex64(want):
            return "proof schema hash is missing"
        if schema_sha is not None and want != schema_sha:
            return (f"proof binds schema {want[:12]}, served schema is "
                    f"{schema_sha[:12]}")
        evidence = doc.get("evidence")
        engine = (evidence if isinstance(evidence, dict) else {}).get(
            "assembler_binary_sha256")
        if not _hex64(engine):
            return "proof assembler hash is missing"
        if engine_sha is not None and engine != engine_sha:
            return "proof does not bind the selected assembler binary"
    if str(doc.get("status") or "").strip().lower() == "exact":
        for claim in ("audit", "roundtrip"):
            record = doc.get(claim)
            if not isinstance(record, dict):
                return f"exact proof lacks {claim}"
            total = record.get("total")
            if (not _is_count(total) or total <= 0
                    or record.get("ok") != total
                    or record.get("failures") != 0):
                return f"exact proof has invalid {claim} totals"
    return None


# proof.json keeps the earning machine's paths (rebind reads evidence.cache), but served they leak
# the layout, so the viewer serves public_proof and public_paths (docs/DATA.md "Served paths").
CONTENT_ID = "sha256:"
LOCAL = "local:"
# POSIX absolute, home-relative, Windows drive or UNC; applied only to path-holding fields.
_LOCAL_PATH = re.compile(r"(?:/|~/|[A-Za-z]:[\\/]|\\\\)\S")


def is_local_path(v) -> bool:
    """An absolute, home-relative or Windows absolute path string."""
    return (isinstance(v, str) and _LOCAL_PATH.match(v) is not None
            and "\n" not in v)


def public_paths(x, content_ids: "dict | None" = None, _at: "tuple | None" = ()):
    """A copy of `x` with machine-local paths replaced by `sha256:<hex>` (when `content_ids` maps
    the key path) or `local:<file name>`; path-free values come back equal."""
    if isinstance(x, dict):
        return {k: public_paths(v, content_ids, None if _at is None else _at + (k,))
                for k, v in x.items()}
    if isinstance(x, list):
        return [public_paths(v, content_ids, None) for v in x]
    if not is_local_path(x):
        return x
    sha = (content_ids or {}).get(_at) if _at is not None else None
    if _hex64(sha):
        return CONTENT_ID + sha
    name = re.split(r"[\\/]", x.rstrip("/\\"))[-1]
    return LOCAL + (name if name not in ("~", "") and not name.endswith(":") else "")


def public_proof(doc):
    """A proof as served: evidence.schema and .cache become their content ids, other paths `local:`;
    the rest as stored. A non-dict gets `local:` everywhere."""
    if not isinstance(doc, dict):
        return public_paths(doc)
    ev = doc.get("evidence")
    if not isinstance(ev, dict):
        return doc
    return {**doc, "evidence": public_paths(
        ev, {("schema",): doc.get("schema_sha256"),
             ("cache",): ev.get("cache_sha256")})}


def attest_problem(meta) -> "str | None":
    """Why corpus_attest `_meta` is no strict 100% headline, or None: the viewer's preconditions
    plus rows_ok == rows_total."""
    if not isinstance(meta, dict):
        return "attest has no _meta"
    total = meta.get("rows_total")
    if not _is_count(total) or total <= 0:
        return f"attest rows_total {total!r} is not a positive count"
    for key in ("rows_decoded", "rows_ok"):
        if not _is_count(meta.get(key)):
            return f"attest {key} {meta.get(key)!r} is not a count"
    if not 0 <= meta["rows_decoded"] <= total:
        return (f"attest rows_decoded {meta['rows_decoded']} is outside "
                f"0..rows_total {total}")
    if meta["rows_ok"] != total:
        return (f"attest rows_ok {meta['rows_ok']} != rows_total {total} "
                f"(not 100%)")
    return None
