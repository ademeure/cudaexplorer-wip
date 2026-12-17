"""Per-arch assets and the /api/archs capability manifest (VIEWER plan P3). An asset is one
tools/served_assets.py row under schemas/<arch>/, served only for its own arch (no fallback),
plus arch-neutral viewer-root copies. /api/archs says which capabilities are validated and usable
now, and why a present artifact is withheld."""
from __future__ import annotations

import gzip
import json
import os
import re

import arch_diff_projection as ADP
import served_assets
import viewerstore as VS
from rsi_core import distribution
from viewer.server import corpus as C, decode as DEC, disasm as D, evidence as EV, witness as W
from viewer.server.cache import file_identity

_ARCH_NAME_RE = re.compile(r"sm_[0-9]+[a-z]?\Z")

_VIEWER_ROOT_EXTRA: frozenset = frozenset()

# Registry rows own asset routes; schema and witnesses route separately.
_ARCH_ASSET_NAMES = frozenset(
    a.name.removesuffix(".gz") for a in served_assets.rows("arch")
    if a.served is True and a.name != "schema.json") | _VIEWER_ROOT_EXTRA


def _arch_diff_projection_bytes(path: str) -> bytes:
    schema, _sha256 = VS.load_schema(path)   # one variant parsed at a time
    return json.dumps(ADP.arch_diff_projection(schema),
                      separators=(",", ":")).encode()


def _arch_asset_path(app, arch: str, name: str) -> str | None:
    """Exactly `schemas/<arch>/<name>`, or None: attributing one arch's evidence to another is a
    lie."""
    if name not in _ARCH_ASSET_NAMES:
        return None
    if not _ARCH_NAME_RE.fullmatch(arch or ""):
        return None
    path = os.path.join(app.schemas_dir, arch, name)
    concrete = _concrete_asset(path)
    if concrete is None:
        return None
    # A symlink must not escape into a sibling arch.
    owner = _path_location_arch(app, concrete)
    if owner is not None and owner != arch:
        return None
    return path


_META_SCHEMA_REF_RE = re.compile(r"schemas/(sm_[0-9]+[a-z]?)/schema\.json")

# The only arch-neutral asset.
_ARCH_NEUTRAL_ASSETS = frozenset({"descriptions.json"})


def _concrete_asset(path: str) -> "str | None":
    if os.path.isfile(path):
        return path
    gz = path + ".gz"
    return gz if os.path.isfile(gz) else None


def _path_location_arch(app, path: str) -> "str | None":
    """The arch a path belongs to by location after realpath
    (``schemas/<arch>/<file>``); None outside the schemas tree."""
    try:
        rel = os.path.relpath(os.path.realpath(path),
                              os.path.realpath(app.schemas_dir))
    except (OSError, ValueError):
        return None
    parts = rel.split(os.sep)
    if len(parts) == 2 and _ARCH_NAME_RE.fullmatch(parts[0]):
        return parts[0]
    return None


def _artifact_metadata(app, path: str) -> "dict | None":
    concrete = _concrete_asset(path)
    identity = file_identity(concrete)
    if identity is None:
        return None
    with app.evidence.artifact_stamp_lock:
        cached = app.evidence.artifact_stamp.get(concrete)
        if cached is not None and cached[0] == identity:
            return cached[1]
    try:
        opener = gzip.open if concrete.endswith(".gz") else open
        with opener(concrete, "rt", encoding="utf-8") as fh:
            root = json.load(fh)
        meta = root.get("_meta") if isinstance(root, dict) else None
    except (OSError, UnicodeError, ValueError, RecursionError, MemoryError):
        meta = None
    if file_identity(concrete) != identity:
        return None
    meta = meta if isinstance(meta, dict) else None
    with app.evidence.artifact_stamp_lock:
        app.evidence.artifact_stamp[concrete] = (identity, meta)
    return meta


def _artifact_arch_stamp(app, path: str) -> "str | None":
    concrete = _concrete_asset(path)
    if concrete is None:
        return None
    located = _path_location_arch(app, concrete)
    if located is not None:
        return located
    meta = _artifact_metadata(app, path) or {}
    claimed = str(meta.get("arch") or "").strip().lower()
    if _ARCH_NAME_RE.fullmatch(claimed):
        return claimed
    ref = _META_SCHEMA_REF_RE.fullmatch(str(meta.get("schema") or "").strip())
    return ref.group(1) if ref else None


def _schema_aux_reason(app, arch: str, path: str, source_key: str,
                       source_path: str) -> "str | None":
    meta = _artifact_metadata(app, path) or {}
    if meta.get("arch") != arch:
        return "artifact architecture missing or mismatched"
    schema_sha = EV._schema_file_sha(app, arch)
    if not schema_sha or meta.get("schema_sha256") != schema_sha:
        return "artifact schema hash missing, unavailable or stale"
    source_sha = EV._file_sha(app, source_path)
    if not source_sha or meta.get(source_key) != source_sha:
        return f"artifact {source_key} missing, unavailable or stale"
    return None


def _viewer_root_asset(app, name: str, arch: str) -> "str | None":
    """An arch-neutral viewer-root copy, unless it names another arch."""
    if name not in _ARCH_NEUTRAL_ASSETS:
        return None
    path = os.path.join(app.viewer_dir, name)
    if _concrete_asset(path) is None:
        return None
    stamp = _artifact_arch_stamp(app, path)
    return path if stamp in (None, arch) else None


def _primary_flat_asset(app, name: str) -> "str | None":
    """A flat viewer-root asset URL for ARCH: its own row; an arch-neutral name viewer-root first.
    A flat viewer-root asset URL for ARCH: its own row; an arch-neutral name viewer-root first."""
    return _viewer_root_asset(app, name, app.arch) or _arch_asset_path(app, app.arch, name)


_ARCH_CAVEATS = {
}

_MANIFEST_ASSETS = (
    ("coverage", "coverage_by_variant.json"), ("coverage_rollup", "coverage.json"),
    ("pipes", "pipes.json"), ("proof", "proof.json"), ("samples", "samples.json"),
    ("descriptions", "descriptions.json"), ("modifier_names", "modifier_names.json"),
    ("modifier_order", "api/modifier_order?arch={}"),
    ("sample_lines", "api/sample_lines?arch={}"),
    ("unverified", "unverified.json"), ("orphan_variants", "orphan_variants.json"),
    ("ptx_correlation", "ptx_correlation.json"),
    ("tileir_correlation", "tileir_correlation.json"),
    ("variant_pipes", "variant_pipes.json"), ("rw_annotations", "rw_annotations.json"),
    ("factored_groups", "factored_groups.json"))
_SCHEMA_CAPS = ("schema", "browse", "decode", "assemble", "isa_search",
                "modifier_order", "sample_lines")
_ASSET_CAPS = ("samples", "descriptions", "orphan_variants", "tileir_correlation",
               "variant_pipes", "rw_annotations")
# The base's key order, so /api/archs stays byte-identical.
_CAPABILITY_ORDER = (
    "schema", "browse", "decode", "assemble", "disasm", "isa_search",
    "corpus_search", "kernel", "ptx", "source", "coverage", "coverage_rollup",
    "pipes", "attestation", "legality", "witnesses", "variant_sample",
    "modifier_order", "sample_lines", "samples", "descriptions", "modifier_names",
    "unverified", "orphan_variants", "ptx_correlation", "tileir_correlation",
    "variant_pipes", "rw_annotations", "proof", "f2fp_layers", "factored_groups")


def _f2fp_available(app, arch: str) -> bool:
    """The packager already loaded these exact bytes with this index reader.

    Avoid retaining every SM's expanded alias tables on first visit. A local
    override, rebuild or different format gets the usual full validation.
    """
    expected = distribution.F2FP_INDEX_SHA256.get(arch)
    layers = DEC._f2fp_mod()
    if expected and layers is not None and layers.INDEX_KIND == "f2fp-ui-index@1":
        path = layers.resolve_index_file(layers.default_index_path(arch))
        if path and path.endswith(".gz") and EV._file_sha(app, path) == expected:
            return True
    return DEC._f2fp_index(arch) is not None


def api_archs(app, _q: str = "") -> dict:
    """Capability manifest over the schema registry and loaded corpus ownership (data-only arches
    stay searchable)."""
    warming = not app.warm_done.is_set()
    # The example library needs only its small summary to advertise search.
    # Hiding it during the unrelated schema audit discards a first-visit
    # search URL as unavailable, before the next capabilities poll.
    search_ready = not warming or getattr(app.corpus.index, "gallery", False)
    stats = C._corpus_arch_stats(app) if search_ready else {}
    entries = []
    for a in C._known_archs(app):
        schema_path = app.arch_paths.get(a)
        has_schema = bool(schema_path and os.path.isfile(schema_path))
        owner = C._corpus_owner(app, app.corpus.index, a) if search_ready else None
        search = bool(
            owner is not None
            and (getattr(owner, "packed", False)
                 or (app.corpus.rg_bin and os.path.exists(app.corpus.rg_bin))))
        counts = dict(stats.get(a) or {})
        joined = {k: bool(int(counts.get(f"{k}_kernels") or 0)
                          or int(counts.get(f"{k}_join_kernels") or 0))
                  for k in ("ptx", "source")}

        def asset(name: str) -> str | None:
            path = _arch_asset_path(app, a, name)
            # Mount-relative: root-absolute URLs 404 behind a prefix.
            return f"schemas/{a}/{name}" if path is not None else None

        assets = {"schema": f"schemas/{a}/schema.json" if has_schema else None}
        for key, name in _MANIFEST_ASSETS:
            assets[key] = (asset(name) if not name.startswith("api/")
                           else name.format(a) if has_schema else None)
        witness_source = W.witness_source(app, a)
        witness_file = witness_source[0] if witness_source else None
        # Validated and usable now, not merely present.
        fresh_coverage = bool(
            not warming and has_schema and assets["coverage"]
            and EV._load_coverage_by_variant(app, a))
        attest_obj = EV._attest(app, a) if (not warming and has_schema) else None
        fresh_attestation = attest_obj is not None
        fresh_legality = bool(
            not warming and has_schema and EV._legality(app, a) is not None)
        suppressed = {}
        if not warming and has_schema:
            for key, r in (
                    ("coverage", EV._coverage_suppressed_reason(app, a)),
                    ("attestation", not fresh_attestation
                     and app.evidence.attest.suppressed_reason(a)),
                    ("legality", not fresh_legality
                     and app.evidence.legality.suppressed_reason(a))):
                if r:
                    suppressed[key] = r
        if a == app.arch and EV._primary_schema_changed(app):
            suppressed["schema"] = EV._PRIMARY_SCHEMA_CHANGED
        corr_state = EV._ptx_corr_capability_state(app, a, kick=not warming)
        if corr_state == "empty":
            suppressed["ptx_correlation"] = (
                "artifact present but carries no records (empty maps) — "
                "regenerate it; zero records is not evidence about ptxas")
        elif corr_state == "unreadable":
            suppressed["ptx_correlation"] = (
                "artifact present but unparseable — a format problem, "
                "not a data one")
        proof = EV._arch_proof(app, a)
        fresh_aux = {}
        for key, name, source_key, source_path, source_fresh in (
                ("coverage_rollup", "coverage.json", "coverage_sha256",
                 EV._coverage_path(app, a), fresh_coverage),
                ("modifier_names", "modifier_names.json", "attestation_sha256",
                 EV._attest_path(app, a), fresh_attestation),
                ("unverified", "unverified.json", "attestation_sha256",
                 EV._attest_path(app, a), fresh_attestation)):
            path = _arch_asset_path(app, a, name)
            reason = (_schema_aux_reason(app, a, path, source_key, source_path)
                      if path and not warming else None)
            if path and not reason and not source_fresh and not warming:
                reason = "source evidence unavailable or stale"
            fresh_aux[key] = bool(path and not reason and source_fresh)
            if reason:
                suppressed[key] = reason
        capabilities = {
            **dict.fromkeys(_SCHEMA_CAPS, has_schema),
            **{k: bool(assets[k]) for k in _ASSET_CAPS},
            **fresh_aux,
            # Needs only an arch token.
            "disasm": True,
            "corpus_search": search,
            "kernel": search,
            "ptx": search and joined["ptx"],
            "source": search and joined["source"],
            "coverage": fresh_coverage,
            "pipes": bool(has_schema and assets["pipes"]),
            "attestation": fresh_attestation,
            "legality": fresh_legality,
            "witnesses": bool(
                has_schema and W._witness_declares_arch(witness_file, a)),
            "variant_sample": bool(has_schema and search),
            "ptx_correlation": bool(
                assets["ptx_correlation"]
                and corr_state in ("data", "unchecked")),
            "proof": bool(proof.get("available")),
            "f2fp_layers": _f2fp_available(app, a),
            # Must bind the exact served schema.
            "factored_groups": bool(assets["factored_groups"])
                               and DEC._factored_groups_fresh(app, a),
        }
        if getattr(app, "reference_note", None):
            local = bool(getattr(app, "local_assembly", False) and has_schema)
            capabilities.update(decode=local, assemble=local, disasm=False, witnesses=False, variant_sample=False)
        capabilities = {k: capabilities[k] for k in _CAPABILITY_ORDER}
        variants = None
        # One .get(): an eviction between `in` and [] would KeyError.
        sib_ctx = app.siblings.get(a) if a != app.arch else None
        if a == app.arch:
            variants = len(app.schema.get("variants") or {})
        elif sib_ctx is not None:
            variants = len(sib_ctx["schema"].get("variants") or {})
        try:
            schema_bytes = os.path.getsize(schema_path) if has_schema else 0
        except OSError:
            schema_bytes = 0
            has_schema = False
        counts.update({
            "schema_bytes": schema_bytes,
            "variants": variants,
        })
        _mem_err = (None if warming else
                    (getattr(app.corpus.index, "member_error_arches", None) or {})
                    .get(a))
        entries.append({
            "arch": a,
            "primary": a == app.arch,
            "loaded": a == app.arch or sib_ctx is not None,
            **({"corpus_member_error": _mem_err} if _mem_err else {}),
            "bytes": counts["schema_bytes"],
            "url": assets["schema"],
            "schema_url": assets["schema"],
            # What the decoder loaded, so sidecars bind to it.
            "schema_sha256": app.schema_sha256 if a == app.arch else EV._schema_file_sha(app, a),
            "coverage_sha256": (EV._file_sha(app, EV._coverage_path(app, a))
                                if fresh_aux["coverage_rollup"] else None),
            "attestation_sha256": (EV._file_sha(app, EV._attest_path(app, a))
                                   if fresh_aux["modifier_names"] or fresh_aux["unverified"] else None),
            "capabilities": capabilities,
            "features": dict(capabilities),
            "counts": counts,
            "assets": assets,
            "suppressed": suppressed,
            "status": proof.get("status"),
            # corpus_checked: this host re-hashed the corpus.
            "attestation": (
                dict(headline, corpus_checked=EV._attest_corpus_checked(app, a))
                if (headline := EV._arch_attest_headline(attest_obj)) else None),
            **({"caveats": _ARCH_CAVEATS[a]} if a in _ARCH_CAVEATS else {}),
        })
    payload = {"ok": True, "current": app.arch, "archs": entries,
               "corpus_warming": warming,
               "f2fp": DEC._f2fp_status(app)}
    if distribution.CUDA_ONLY_SMS:
        payload["cuda_only"] = {str(sm): distribution.advanced_refusal(sm)
                                for sm in distribution.CUDA_ONLY_SMS}
    # A shared studio (VIEWER_SHARED) runs no nvdisasm and no Followed-by search, and the page says
    # so in these sentences, which it keeps no copy of; a checkout's manifest stays byte-identical.
    # A public install (VIEWER_PUBLIC) asks the page to show no corpus-audit headline and no stale-artifact
    # warning; a checkout's manifest stays byte-identical.
    if app.cfg.public:
        payload["public"] = True
    if getattr(app, "reference_note", None):
        payload["reference_only"] = app.reference_note
        if getattr(app, "local_assembly", False):
            payload["local_assembly"] = True
    if app.cfg.shared:
        payload["shared"] = True
        payload["shared_sentences"] = {"nvdisasm": D.NVDISASM_OFF, "followed_by": D.FOLLOWED_BY_OFF}
    # A rejected federation is not warming: it needs a repair and restart.
    if not warming and getattr(app.corpus.index, "_ok", None) is False:
        error = getattr(app.corpus.index, "error", None)
        if app.cfg.public or getattr(app.corpus.index, "absent", False):
            payload["corpus_absent"] = True
            if app.cfg.public and error:
                payload["corpus_error"] = error
            elif not app.cfg.corpus_expected:
                payload["corpus_expected"] = False
        else:
            payload["corpus_error"] = error or "corpus index unavailable"
    index = app.corpus.index
    if not warming and app.cfg.public and getattr(index, "refusals", None) and not index.absent:
        # Permanent refusals need no poll. When every member was refused, corpus_error already lists them.
        payload["corpus_refusals"] = list(index.refusals)
    if not warming and getattr(index, "member_errors", None):
        errors = dict(index.member_errors)
        payload["corpus_degraded"] = {
            "members": {index.member_label(r): e for r, e in errors.items()} if app.cfg.public else errors,
            "arches": dict(getattr(app.corpus.index, "member_error_arches", {}) or {}),
            "retrying": bool(getattr(app.corpus.index, "_retry_started", False)),
        }
    return payload
