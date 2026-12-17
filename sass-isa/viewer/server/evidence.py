"""The evidence axes: attestation, silicon legality, proof, coverage (VIEWER plan P3).

Each axis binds a producer artifact under schemas/<arch>/ to the schema this
server serves and withholds it, with a named reason, when the binding fails
(fail closed; only the explicit JDI preview serves stale evidence). Routes:
/api/attest[_matrix], /api/legality[_matrix], /api/ptx_presence,
/api/pipeline_reference, /api/xarch_verdicts, /api/xarch_adjudication and
/api/modifier_xarch_evidence. The measured census is its own module
(measured.py); the arch assets and the /api/archs manifest are in assets.py.
State lives on `app.evidence` (State below).
"""
from __future__ import annotations
import os as _w3f_os, sys as _w3f_sys  # noqa: E401  FACTORY F1/F2 mover: the modules below moved
_w3f_sys.path[:0] = [_w3f_os.path.normpath(_w3f_os.path.join(_w3f_os.path.dirname(_w3f_os.path.abspath(__file__)), "../../tools"))]

import functools
import gzip
import hashlib
import json
import os
import re
import sys
import threading
from collections.abc import Mapping
from urllib.parse import parse_qs

import rowcache_io as RC
import sass_assemble as SA
import schema_decode as SD
import viewer_evidence_rules as VER
import viewerstore as VS
import pinned_engine as PE
import ruler
from rsi_core import distribution
from rsi_core.arches import DROPPED_ARCHS
from rsi_core.io import sha256_file
from viewer.server import config as VC
from viewer.server import assets as AS, corpus as C, memory as MEM, search as S
from viewer.server.cache import LRU, PER_ARCH, FileMemo, file_identity, path_identity
from viewer.server.http import _qs


def _read_evidence_artifact(path: str, label: str, arch: str) -> tuple:
    """Atomically read one evidence artifact -> (value, identity, suppress_reasons); value False
    when unreadable."""
    while True:
        before = file_identity(path)
        try:
            with open(path) as f:
                value = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"{label}[{arch}]: unreadable ({e}) — treating as absent",
                  file=sys.stderr)
            return (False, file_identity(path),
                    [f"artifact unreadable ({e})"])
        after = file_identity(path)
        if before == after:
            break
    if value and not isinstance(value, dict):
        print(f"{label}[{arch}]: root is not an object — treating as absent",
              file=sys.stderr)
        return False, after, ["artifact root is not an object"]
    return value, after, []


_LEGALITY_RANK = {"untested": 0, "legal": 1, "oracle-rejected": 2,
                  "mixed": 3, "sm-illegal": 4}


def _legality_text_key(text) -> str:
    """Canonical text for the text-keyed lookup: no `;` or comment tail, normalized commas and
    spaces, upper-cased."""
    s = str(text or "").split("//", 1)[0].strip()
    while s.endswith(";"):
        s = s[:-1].rstrip()
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s+", " ", s)
    return s.upper()


def _legality_index(value: dict) -> dict:
    """{"meta", "verdicts", "by_text"}; text claimed by two variant keys is flagged `ambiguous`, not
    resolved."""
    verdicts = value.get("verdicts")
    meta = value.get("_meta")
    out_v: dict = {}
    by_text: dict = {}
    if isinstance(verdicts, dict):
        for vk, rec in verdicts.items():
            if not isinstance(rec, dict):
                continue
            vk = str(vk)
            out_v[vk] = rec
            texts = []
            if isinstance(rec.get("text"), str):
                texts.append((rec["text"], None))
            settings = rec.get("settings")
            if isinstance(settings, list):
                for s in settings:
                    if not isinstance(s, dict):
                        continue
                    if isinstance(s.get("text"), str):
                        texts.append((s["text"], s))
                    if isinstance(s.get("decoded_text"), str):
                        texts.append((s["decoded_text"], s))
            for txt, setting in texts:
                key = _legality_text_key(txt)
                if not key:
                    continue
                ent = by_text.get(key)
                if ent is None:
                    ent = by_text[key] = {"vk": vk, "settings": []}
                elif ent["vk"] != vk:
                    ent["ambiguous"] = True
                if setting is not None:
                    ent["settings"].append(setting)
    return {"meta": meta if isinstance(meta, dict) else {},
            "verdicts": out_v, "by_text": by_text}


def _pct_floor4(num: int, den: int) -> "float | None":
    """num/den as a percentage truncated at four decimals: rounding would print 100.0000 for an arch
    missing one row."""
    if not isinstance(num, int) or not isinstance(den, int) or den <= 0:
        return None
    if num < 0 or num > den:
        return None
    return (num * 1_000_000 // den) / 10_000


def _arch_attest_headline(att: "dict | None") -> "dict | None":
    """Arch-level corpus-decode headline; `complete` comes from counts, so rounding cannot promote
    an arch."""
    meta = (att or {}).get("_meta")
    if not isinstance(meta, dict):
        return None
    total = meta.get("rows_total")
    decoded = meta.get("rows_decoded")
    if not isinstance(total, int) or not isinstance(decoded, int):
        return None
    if total <= 0 or decoded < 0 or decoded > total:
        return None
    # rows_ok is decode text matching nvdisasm, the tile's claim; rows_decoded is weaker (basis
    # "routed").
    ok = meta.get("rows_ok")
    strict = isinstance(ok, int) and 0 <= ok <= total
    agree = ok if strict else decoded
    refused = meta.get("rows_refused_agreed")
    unrouted = meta.get("rows_unrouted")
    return {
        "rows_total": total,
        "rows_decoded": decoded,
        "rows_agree": agree,
        "rows_undecoded": total - agree,
        "rows_unrouted": unrouted if isinstance(unrouted, int) else None,
        "rows_refused_agreed": (refused if strict and isinstance(refused, int)
                                else None),
        "basis": "identical" if strict else "routed",
        "complete": agree == total,
        "pct": _pct_floor4(agree, total),
        # Only compiler-emitted rows on this arch are real-native.
        "source_class": (meta.get("source_class")
                         if isinstance(meta.get("source_class"), str)
                         else None),
        "cache": meta.get("cache") if isinstance(meta.get("cache"), str)
                 else None,
    }


def _attest_ins_key(vk: str) -> str:
    _, _, rest = vk.partition(".")
    return rest or vk


def _attest_vk_rows(art: dict, vk: str) -> tuple:
    """(rows, matched_by, matched_vks): exact vk, then ins_key siblings (flagged: ins_key can
    collide)."""
    variants = art.get("variants") or {}
    ent = variants.get(vk)
    if ent is not None:
        return int(ent.get("rows") or 0), "vk", [vk]
    ik = _attest_ins_key(vk)
    sibs = [(k, v) for k, v in variants.items()
            if (v.get("ins_key") or _attest_ins_key(k)) == ik]
    if not sibs:
        return 0, None, []
    rows = sum(int(v.get("rows") or 0) for _, v in sibs)
    return rows, "ins_key", sorted(k for k, _ in sibs)


def _attest_summary(per_arch: dict) -> dict:
    """Corpus-safe if rows > 0 on any arch; `unseen` = arches whose schema has it but corpus never
    emitted it."""
    seen = [a for a, e in per_arch.items() if e.get("rows", 0) > 0]
    unseen = [a for a, e in per_arch.items()
              if e.get("in_schema") and not e.get("rows", 0)]
    verdict = ("corpus-safe" if seen else
               "oracle-only" if unseen else "not-in-schema")
    return {"verdict": verdict, "seen": seen, "unseen": unseen}


def _legality_status(rec: dict) -> str:
    s = str((rec or {}).get("status") or "").strip().lower()
    return s or "untested"


def _legality_rank(status: str) -> int:
    return _LEGALITY_RANK.get(status, 0)


def _legality_entry(reg: dict, vk: str) -> dict:
    rec = (reg.get("verdicts") or {}).get(vk)
    if rec is None:
        return {"available": True, "in_artifact": False, "status": "untested"}
    out = {"available": True, "in_artifact": True,
           "status": _legality_status(rec)}
    # Repin annotations keep the measured status and name the changed bytes or assembly.
    if rec.get("byte_drift_at_repin"):
        out["stale_at_repin"] = "byte-drift"
        out["repin_current_ic_hex"] = rec["byte_drift_at_repin"]
    elif rec.get("unassemblable_at_repin"):
        out["stale_at_repin"] = "unassemblable"
    for k in ("n_tested", "n_illegal"):
        v = rec.get(k)
        if isinstance(v, int):
            out[k] = v
    for k in ("error_class", "text", "ic_hex"):
        if rec.get(k) is not None:
            out[k] = rec[k]
    settings = rec.get("settings")
    if isinstance(settings, list) and settings:
        out["settings"] = [s for s in settings if isinstance(s, dict)]
        out["settings_illegal"] = sum(
            1 for s in out["settings"]
            if _legality_status(s) in ("sm-illegal", "oracle-rejected"))
    return out


def _legality_meta(reg: dict) -> dict:
    m = reg.get("meta") or {}
    keep = ("arch", "gpu", "silicon", "date", "method", "driver", "schema_sha")
    return {k: m[k] for k in keep if m.get(k) is not None}


def _legality_summary(per_arch: dict) -> dict:
    """`status` is the worst arch verdict (sm-illegal > mixed > oracle-rejected > legal > untested).
    `status` is the worst arch verdict (sm-illegal > mixed > oracle-rejected > legal > untested)."""
    buckets: dict = {}
    worst, rank = "untested", -1
    for a, e in per_arch.items():
        if not e.get("available", True):
            continue
        st = e.get("status") or "untested"
        buckets.setdefault(st, []).append(a)
        if _legality_rank(st) > rank:
            worst, rank = st, _legality_rank(st)
    return {"status": worst if rank >= 0 else "unknown", "by_status": buckets,
            "illegal_on": buckets.get("sm-illegal", []),
            "legal_on": buckets.get("legal", []),
            "untested_on": buckets.get("untested", [])}


# Loader refusal order and freshness bindings differ by axis: a wrong-SM attestation is absent even
# in JDI.
class _EvidenceRegistry:
    """Per-arch store and matrix memo of one evidence axis."""

    def __init__(self, app, suppresses: bool = True):
        self.app = app
        self.store: dict = {}
        self.lock = threading.Lock()
        self.matrix = LRU(1)
        self.matrix_lock = threading.Lock()
        self.version = 0
        self.suppresses = suppresses

    def suppressed_reason(self, arch: str) -> "str | None":
        """Why the arch's present evidence is withheld, or None. Call the axis loader first; the
        lock is not reentrant."""
        with self.lock:
            ent = self.store.get(arch)
            if not ent or ent.get("value"):
                return None
            return "; ".join(ent.get("stale_reasons") or ()) or None

    def unavail_entry(self, arch: str) -> dict:
        e: dict = {"available": False}
        r = self.suppressed_reason(arch)
        if r:
            e["reason"] = r
        return e

    def matrix_payload(self, load, build) -> dict:
        """Shared *_matrix skeleton: `load(arch)` loads, `build(archs, regs)` builds; memo and
        suppression shared."""
        with self.matrix_lock:
            archs = _attest_archs(self.app)
            # Probe identities before the cache: the loader bumps `version`.
            regs = {a: load(a) for a in archs}
            version = self.version
            cached = self.matrix.lookup(version)
            if cached is not None:
                return cached
            # The UI says why a column is gone.
            suppressed = ({a: r for a in archs if regs[a] is None
                           and (r := self.suppressed_reason(a))}
                          if self.suppresses else {})
            if not any(regs.values()):
                out = {"ok": True, "available": False}
                if suppressed:
                    out["suppressed"] = suppressed
                    out["reason"] = "; ".join(
                        f"{a}: {r}" for a, r in sorted(suppressed.items()))
                return out
            payload = build(archs, regs)
            if suppressed:
                payload["suppressed"] = suppressed
            return self.matrix.put(version, payload)


def _evidence_is_stale(app, label: str, arch: str, reasons: list,
                       rebuild: str, jdi: "bool | None" = None) -> bool:
    """True to suppress a stale artifact; only JDI serves one (`jdi`: the verdict the caller
    keeps with its answer, computed here when not given)."""
    if not reasons:
        return False
    if _preview_allows_stale_evidence(app, arch) if jdi is None else jdi:
        print(f"JDI {label}[{arch}]: {'; '.join(reasons)} — serving explicitly "
              "unsafe preview evidence", file=sys.stderr)
        return False
    print(f"STALE {label}[{arch}]: {'; '.join(reasons)} — suppressing stale "
          f"evidence; rebuild via {rebuild}", file=sys.stderr)
    return True


def _attest_path(app, arch: str) -> str:
    return os.path.join(app.schemas_dir, arch, "corpus_attest.json")


def _attest_cache_path(app, arch: str, ref: str,
                       base_override: "str | None" = None) -> str:
    """Resolve portable refs with the raw-then-.zst fallback, roots as tools/corpus_attest.py; a
    wrong base is stale."""
    ref = os.path.expanduser(ref or "")
    if os.path.isabs(ref):
        logical = ref
    else:
        base = (base_override
                or app.cfg.corpus_build_dir
                or os.path.expanduser("~/corpus_build"))
        if ref:
            parts = ref.split("/")
            candidates = []
            if len(parts) == 1:
                candidates.extend([
                    os.path.join(base, arch, ref),
                    os.path.join(base, VC.nvdisasm_arch(arch), ref),
                ])
            candidates.append(os.path.join(base, *parts))
        else:
            candidates = [
                os.path.join(base, arch, "row_cache.bin"),
                os.path.join(base, VC.nvdisasm_arch(arch), "row_cache.bin"),
            ]
        logical = candidates[-1]
        for candidate in candidates:
            resolved = os.fspath(RC.resolved_bin_path(candidate))
            if os.path.isfile(resolved):
                logical = candidate
                break
    return os.fspath(RC.resolved_bin_path(logical))


def _attest_repo_path(app, ref: "str | None",
                      arch: "str | None" = None) -> "str | None":
    if not isinstance(ref, str) or not ref:
        return None
    if os.path.isabs(ref):
        return os.path.expanduser(ref)
    parts = ref.split("/")
    if arch and len(parts) == 1:
        scoped = os.path.join(app.schemas_dir, arch, ref)
        if os.path.isfile(scoped):
            return scoped
    return os.path.join(app.repo_dir, *parts)


# verify_raw_sha's bound on rowcache_io's dated sha256 memo: a verify trusts an entry only while its
# full hash began at most a day ago, and after that it hashes the raw corpus in full and refreshes
# the entry, while a restart on unchanged caches within that day reads none of them.
# Nothing schedules a hash: a viewer that stays up keeps its in-process verdict
# (coverage_freshness), as before this memo.
_RAW_SHA_MEMO_MAX_AGE_S = 86_400


def _rowcache_stale_reasons(path: str, *, want_bytes, want_sha,
                            storage, noun: str,
                            verify_raw_sha: bool = False) -> list[str]:
    """Raw caches by size and, with verify_raw_sha, by sha256 (a full hash that began within
    _RAW_SHA_MEMO_MAX_AGE_S is served from rowcache_io's dated memo while the file's stat is the
    same); compressed wrappers by decompressed sha, length and wrapper identity."""
    try:
        key = path_identity(path)
        compressed = RC.is_zstd(path)
    except OSError as exc:
        return [f"{noun} unreadable ({exc})"]

    if not compressed:
        reasons = []
        if want_bytes != key[2]:
            reasons.append(f"{noun} size changed")
        if storage is not None:
            reasons.append(f"{noun} storage wrapper changed")
        # A size change proves staleness without rehashing a multi-GB cache.
        if verify_raw_sha and want_bytes == key[2]:
            try:
                actual_sha, key = RC.physical_sha256_stable(
                    path, expected_key=key, label=noun,
                    memo_max_age_s=_RAW_SHA_MEMO_MAX_AGE_S)
            except (OSError, RuntimeError) as exc:
                reasons.append(f"{noun} unreadable ({exc})")
            else:
                if actual_sha != want_sha:
                    reasons.append(f"{noun} sha256 changed")
        if file_identity(path) != key:
            reasons.append(f"{noun} changed during freshness check")
        return reasons

    reasons = []
    try:
        logical_sha, logical_bytes, key, physical = RC.logical_sha256_stable(
            path, expected_key=key, label=noun)
    except (OSError, RuntimeError) as exc:
        return [f"{noun} unreadable ({exc})"]
    if logical_bytes != want_bytes:
        reasons.append(f"{noun} logical size changed")
    if logical_sha != want_sha:
        reasons.append(f"{noun} logical sha256 changed")

    if storage is not None:
        if not isinstance(storage, dict):
            reasons.append(f"{noun} storage provenance malformed")
        else:
            expected_file = storage.get("file")
            if (not isinstance(expected_file, str)
                    or expected_file != os.path.basename(os.fspath(physical))):
                reasons.append(f"{noun} storage file changed")
            expected_sha = storage.get("sha256")
            if storage.get("bytes") != key[2]:
                reasons.append(f"{noun} storage size changed")
            else:
                try:
                    storage_sha, key = RC.physical_sha256_stable(
                        physical, expected_key=key,
                        label=f"{noun} storage")
                except (OSError, RuntimeError) as exc:
                    reasons.append(f"{noun} storage unreadable ({exc})")
                else:
                    if storage_sha != expected_sha:
                        reasons.append(f"{noun} storage sha256 changed")

    if file_identity(path) != key:
        reasons.append(f"{noun} changed during freshness check")
    return reasons


def _attest_cache_stale_reasons(path: str, meta: dict) -> list[str]:
    return _rowcache_stale_reasons(
        path, want_bytes=meta.get("cache_bytes"),
        want_sha=meta.get("cache_sha256"),
        storage=meta.get("cache_storage"), noun="cache")


def _attest(app, arch: str) -> "dict | None":
    """The arch's attestation, lazy and cached; None when absent, unreadable or stale. An answer
    that had stale reasons holds the JDI preview's verdict too (proof.json), which decided
    whether it was served; one without them does not depend on it, so proof.json is read only
    for the first kind."""
    with app.evidence.attest.lock:
        path = _attest_path(app, arch)
        artifact_identity = file_identity(path)
        schema_path = app.arch_paths.get(arch)
        schema_identity = file_identity(schema_path)
        cached = app.evidence.attest.store.get(arch)
        if cached is not None:
            cached_ref = cached.get("cache_ref")
            current_cache_path = (
                _attest_cache_path(app, arch, cached_ref,
                                   base_override=cached.get("cache_base"))
                if isinstance(cached_ref, str) else None)
            current_modifier_path = _attest_repo_path(app,
                cached.get("modifier_ref"), arch)
            cache_identity = file_identity(current_cache_path)
            if (cached["artifact_identity"] == artifact_identity
                    and cached["schema_identity"] == schema_identity
                    and cached.get("cache_path") == current_cache_path
                    and cached["cache_identity"] == cache_identity
                    and cached.get("modifier_path") == current_modifier_path
                    and cached.get("modifier_identity")
                    == file_identity(current_modifier_path)
                    and (cached.get("jdi") is None
                         or cached["jdi"] == _preview_allows_stale_evidence(app, arch))):
                return cached["value"] or None

        value = False
        jdi = None          # the JDI verdict, read only when stale reasons make it matter
        cache_ref = None
        cache_base = None
        cache_path = None
        modifier_ref = None
        modifier_path = None
        suppress_reasons: list = []
        if artifact_identity is not None:
            value, artifact_identity, suppress_reasons = (
                _read_evidence_artifact(path, "corpus_attest", arch))
            # Arch identity first, treated as absent: JDI serves stale sidecars, and a wrong-SM one
            # would lie.
            if value:
                _m = value.get("_meta")
                claimed = str(
                    (_m.get("arch") if isinstance(_m, dict) else "")
                    or "").strip().lower()
                if claimed and claimed != arch:
                    print(f"corpus_attest[{arch}]: artifact is stamped "
                          f"{claimed} — treating as absent", file=sys.stderr)
                    value = False
                    suppress_reasons = [
                        f"attestation belongs to {claimed}, not {arch}"]
            if value:
                stale_reasons = []
                meta = value.get("_meta")
                if not isinstance(meta, dict):
                    stale_reasons.append("metadata is not an object")
                    meta = {}
                cache_ref = meta.get("cache") or ""
                if not isinstance(cache_ref, str):
                    stale_reasons.append("cache reference malformed")
                    cache_ref = ""
                cache_root = meta.get("cache_root")
                cache_base = (cache_root if isinstance(cache_root, str)
                              and os.path.isdir(os.path.expanduser(cache_root))
                              else None)
                cache_path = _attest_cache_path(app, arch, cache_ref,
                                                base_override=cache_base)
                if file_identity(cache_path) is not None:
                    stale_reasons.extend(
                        _attest_cache_stale_reasons(cache_path, meta))
                want_schema = meta.get("schema_sha256")
                if schema_path and not isinstance(want_schema, str):
                    stale_reasons.append("schema hash missing")
                elif schema_path:
                    reason = _stable_sha_reason(
                        schema_path, want_schema, "schema")
                    if reason:
                        stale_reasons.append(reason)
                modifier_ref = meta.get("modifier_order")
                modifier_path = _attest_repo_path(app, modifier_ref, arch)
                want_modifier = meta.get("modifier_order_sha256")
                if modifier_ref is not None and modifier_path is None:
                    stale_reasons.append("modifier-order reference malformed")
                elif modifier_path and not isinstance(want_modifier, str):
                    stale_reasons.append("modifier-order hash missing")
                elif modifier_path and want_modifier:
                    reason = _stable_sha_reason(
                        modifier_path, want_modifier, "modifier-order")
                    if reason:
                        stale_reasons.append(reason)
                elif want_modifier is not None:
                    stale_reasons.append("modifier-order reference missing")
                jdi = _preview_allows_stale_evidence(app, arch) if stale_reasons else None
                if _evidence_is_stale(app, "corpus_attest", arch, stale_reasons,
                                      "tools/corpus_attest.py build", jdi):
                    value = False
                    suppress_reasons = stale_reasons
        cache_identity = file_identity(cache_path)
        modifier_identity = file_identity(modifier_path)
        app.evidence.attest.store[arch] = {
            "artifact_identity": artifact_identity,
            "schema_identity": schema_identity,
            "jdi": jdi,
            "cache_identity": cache_identity,
            "cache_ref": cache_ref,
            "cache_base": cache_base,
            "cache_path": cache_path,
            "modifier_ref": modifier_ref,
            "modifier_path": modifier_path,
            "modifier_identity": modifier_identity,
            "stale_reasons": suppress_reasons,
            "value": value,
        }
        app.evidence.attest.version += 1
        return value or None


def _attest_corpus_checked(app, arch: str) -> "bool | None":
    """Whether the corpus was re-hashed here. False: it is absent, so the attestation is served on
    its schema and modifier-order bindings alone (V-RW3 decision). None: nothing served. Call
    _attest first."""
    with app.evidence.attest.lock:
        entry = app.evidence.attest.store.get(arch)
        if not entry or not entry.get("value"):
            return None
        return entry.get("cache_identity") is not None


# Mixed is modifier-dependent; stale is withheld, absent is unknown. Roll-ups rank SM refusal
# highest.
LEGALITY_STATUSES = ("legal", "sm-illegal", "oracle-rejected",
                     "mixed", "untested")


def _legality_path(app, arch: str) -> str:
    if (app.cfg.silicon_legality or "") and arch == app.arch:
        return os.path.expanduser((app.cfg.silicon_legality or ""))
    return os.path.join(app.schemas_dir, arch, "silicon_legality.json")


# When and how each arch's legality was measured (date, method, driver). The shipped
# silicon_legality.json is pinned by its arch's MANIFEST.json without them, so this sidecar holds
# them, each entry bound to the SHA-256 of the file it describes and ignored once that file changes.
LEGALITY_EVIDENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "legality_evidence.json")


def _legality_evidence(path: str, arch: str) -> dict:
    try:
        with open(LEGALITY_EVIDENCE) as f:
            rec = json.load(f)["archs"][arch]
        if rec["silicon_legality_sha256"] != sha256_file(path):
            return {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {k: rec[k] for k in ("date", "method", "driver") if rec.get(k)}


def _legality(app, arch: str) -> "dict | None":
    """The arch's legality view; None when absent, unreadable or stale. Must declare this arch and
    the 16-hex schema_sha prefix, since variant keys are schema-local. An answer that had stale
    reasons holds the JDI preview's verdict too (proof.json), as _attest's does."""
    with app.evidence.legality.lock:
        path = _legality_path(app, arch)
        artifact_identity = file_identity(path)
        schema_path = app.arch_paths.get(arch)
        schema_identity = file_identity(schema_path)
        # the sidecar's measurement words go into the answer, so a corrected or removed sidecar is a miss too
        sidecar_identity = file_identity(LEGALITY_EVIDENCE)
        cached = app.evidence.legality.store.get(arch)
        if (cached is not None
                and cached["artifact_identity"] == artifact_identity
                and cached["schema_identity"] == schema_identity
                and cached["sidecar_identity"] == sidecar_identity
                and (cached.get("jdi") is None
                     or cached["jdi"] == _preview_allows_stale_evidence(app, arch))):
            return cached["value"] or None

        value = False
        jdi = None
        suppress_reasons: list = []
        if artifact_identity is not None:
            value, artifact_identity, suppress_reasons = (
                _read_evidence_artifact(path, "silicon_legality", arch))
            if value:
                stale_reasons = []
                meta = value.get("_meta")
                if not isinstance(meta, dict):
                    stale_reasons.append("metadata is not an object")
                    meta = {}
                if not isinstance(value.get("verdicts"), dict):
                    stale_reasons.append("verdicts map missing")
                declared = meta.get("arch")
                if isinstance(declared, str) and declared != arch:
                    stale_reasons.append(
                        f"artifact declares arch {declared!r}, served as {arch}")
                want_schema = meta.get("schema_sha")
                if schema_path and not isinstance(want_schema, str):
                    stale_reasons.append("schema hash missing")
                elif schema_path and want_schema:
                    reason = _legality_schema_sha_reason(
                        schema_path, want_schema)
                    if reason:
                        stale_reasons.append(reason)
                jdi = _preview_allows_stale_evidence(app, arch) if stale_reasons else None
                if _evidence_is_stale(app, "silicon_legality", arch, stale_reasons,
                                      "measured/tools/isacensus/legality.py", jdi):
                    value = False
                    suppress_reasons = stale_reasons
            if value:
                value["_meta"] = {**_legality_evidence(path, arch), **meta}
        app.evidence.legality.store[arch] = {
            "artifact_identity": artifact_identity,
            "schema_identity": schema_identity,
            "sidecar_identity": sidecar_identity,
            "jdi": jdi,
            "stale_reasons": suppress_reasons,
            "value": _legality_index(value) if value else False,
        }
        app.evidence.legality.version += 1
        return app.evidence.legality.store[arch]["value"] or None


def _legality_schema_sha_reason(path: str, want: str) -> "str | None":
    """_stable_sha_reason for the producer's sha256(schema.json)[:16]."""
    want = str(want).strip().lower()
    if not (8 <= len(want) <= 64) or any(c not in "0123456789abcdef" for c in want):
        return "schema hash malformed"
    return _stable_sha_reason(path, want, "schema", prefix=True)


# Absence classes: impossible (no work), pending (named task), unknown (default); invalid means
# present but unbound.
_ABSENCE_REASONS: dict[tuple[str, str | None], dict] = {}

_ABSENCE_STATES = ("impossible", "pending", "unknown")


def _validate_absence_table() -> None:
    """Refuse a malformed classification at import."""
    for (name, arch), rec in _ABSENCE_REASONS.items():
        where = f"_ABSENCE_REASONS[{name!r}, {arch!r}]"
        state = rec.get("state")
        if state not in _ABSENCE_STATES:
            raise RuntimeError(f"{where}: state {state!r} not in {_ABSENCE_STATES}")
        if not str(rec.get("reason") or "").strip():
            raise RuntimeError(f"{where}: every entry must give a reason")
        unblocks = str(rec.get("unblocks_when") or "").strip()
        because = str(rec.get("because") or "").strip()
        if state == "pending" and not unblocks:
            raise RuntimeError(
                f"{where}: 'pending' must name what unblocks it, else it is "
                f"'unknown' with a friendlier word")
        if state == "impossible":
            if unblocks:
                raise RuntimeError(
                    f"{where}: 'impossible' names an unblocking task "
                    f"({unblocks!r}) -- if something unblocks it, it is 'pending'")
            if not because:
                raise RuntimeError(
                    f"{where}: 'impossible' is a permanent claim and must carry "
                    f"its evidence in 'because'")
        if state == "unknown":
            raise RuntimeError(
                f"{where}: 'unknown' is the default for unclassified artifacts "
                f"and must not be written explicitly")


_validate_absence_table()


def _absence(name: str, arch: str | None = None) -> dict:
    """Why an artifact is absent, never claiming more than is known."""
    got = (_ABSENCE_REASONS.get((name, arch))
           or _ABSENCE_REASONS.get((name, None)))
    if not got:
        return {
            "state": "unknown",
            "reason": f"{name} is not present for this architecture.",
            "because": "",
            "unblocks_when": "",
        }
    return dict(got)


def _arch_proof(app, arch: str) -> dict:
    """Bind proof metadata to the live schema and the assembler binary."""
    if getattr(app, "reference_note", None):
        return {"available": False, "status": "unavailable",
                "label": "Reference only", "absence": app.reference_note}
    path = AS._arch_asset_path(app, arch, "proof.json")
    proof_identity = file_identity(path) if path else None
    schema_path = app.arch_paths.get(arch)
    schema_identity = file_identity(schema_path)
    engine_path = os.fspath(SA.SASS_BIN)
    engine_identity = file_identity(engine_path)
    identity = (proof_identity, schema_identity, engine_path, engine_identity)
    with app.evidence.proof_lock:
        cached = app.evidence.proof.get(arch)
        if cached is not None and cached[0] == identity:
            return dict(cached[1])
        _absent = _absence("proof.json", arch)
        default = {
            "available": False,
            "status": "unavailable",
            "label": "No proof metadata",
            "absence": _absent,
        }
        unbound: dict = {}
        inherited = None
        if not path or proof_identity is None:
            value = default
        else:
            try:
                with open(path) as fh:
                    got = json.load(fh)
                has_schema = schema_identity is not None
                problem = VER.proof_problem(
                    got, arch, schema_available=has_schema)
                if problem:
                    raise ValueError(problem)
                if has_schema:
                    reason = _stable_sha_reason(
                        schema_path, got["schema_sha256"], "proof schema")
                    if reason:
                        unbound = {"unbound": "schema"}
                        raise ValueError(reason)
                    bound = got["evidence"]["assembler_binary_sha256"]
                    reason = _stable_sha_reason(engine_path, bound, "proof assembler")
                    inherited = _inherited_proof(reason, engine_path, bound, arch)
                    reason = None if inherited else reason
                    if reason and " sha mismatch: " in reason:
                        # Only a confirmed different hash names a mismatch.
                        unbound = {"unbound": "assembler", "bound_sha256": bound}
                        if engine_identity is not None:
                            try:
                                unbound["served_sha256"] = sha256_file(engine_path)
                                # "unpinned engine (<sha12>): evidence not earned" for a build no pin names
                                unbound["engine"] = PE.engine_label(unbound["served_sha256"])
                            except OSError:
                                pass
                        hint = PE.fix_hint(str(bound), served=True)
                        if hint:
                            unbound["fix"] = hint
                        reason = (f"{reason} ({_served_binary_path(engine_path)})"
                                  + (f"; {hint}" if hint else ""))
                    if reason:
                        raise ValueError(reason)
                value = {**VER.public_proof(got), "available": True}
                value.pop("inherited", None)    # only this server says what inherits; a file never does
                if inherited:
                    value["inherited"] = inherited
                if not isinstance(value.get("status"), str):
                    value["status"] = "unknown"
            except (OSError, UnicodeError, ValueError) as exc:
                value = {
                    **default,
                    "status": "invalid",
                    "label": "Invalid proof metadata",
                    "error": str(exc),
                    **unbound,
                }
                value.pop("absence", None)
        app.evidence.proof[arch] = (identity, value)
        return dict(value)


def _inherited_proof(reason, engine_path: str, bound: str, arch: str) -> "dict | None":
    """The proof's `inherited` record when the served sass is not the proof's engine but an ACCEPTED
    engine that inherits its evidence for `arch` (tools/ruler.py inheritance), else None. Only a
    confirmed hash mismatch is looked at, and the engine is hashed again only while its file stays
    the same one; a malformed `inherits` record makes the proof invalid with its reason."""
    if not reason or " sha mismatch: " not in reason:
        return None
    try:
        before = path_identity(engine_path)
        served = sha256_file(engine_path)
        if path_identity(engine_path) != before:
            return None
        got = ruler.inheritance(bound, served, arch=arch)
    except OSError:
        return None
    except ruler.RulerError as exc:
        raise ValueError(str(exc)) from exc
    if not got:
        return None
    rec = got["inherits"]
    return {"engine": got["engine"], "from": got["from"], "tier": rec["tier"],
            "rows": rec["rows"].get(arch, 0), "probes": rec["probes"]}


def _served_binary_path(path) -> str:
    """Use a checkout-relative path or just the local executable name."""
    real = os.path.realpath(os.fspath(path))
    root = os.path.realpath(os.fspath(PE.SASS_ISA))
    if os.path.commonpath([real, root]) != root:
        return VER.public_paths(real)
    return "sass-isa/" + os.path.relpath(real, root).replace(os.sep, "/")


def _stable_sha_reason(path: str, want: str, noun: str,
                       prefix: bool = False) -> "str | None":
    """Why `path` does not hash to `want` (`prefix`: truncated), or None."""
    try:
        before = path_identity(path)
        actual = sha256_file(path)
        after = path_identity(path)
    except OSError as exc:
        return f"{noun} unavailable ({exc})"
    if before != after:
        return f"{noun} changed during freshness check"
    if (actual[:len(want)] if prefix else actual) != want:
        return (f"{noun} sha mismatch: artifact built for {str(want)[:12]}, "
                f"{noun} is {actual[:12]}")
    return None


def _preview_allows_stale_evidence(app, arch: str) -> bool:
    """Stale schema-bound sidecars only in the explicit JDI preview."""
    try:
        proof = _arch_proof(app, arch)
    except Exception:
        return False
    just_do_it = proof.get("just_do_it") if isinstance(proof, dict) else None
    return bool(isinstance(just_do_it, dict)
                and just_do_it.get("enabled") is True
                and just_do_it.get("non_default") is True)


def _attest_corpus_root(app, arch: str) -> "tuple[str, str] | None":
    """(root, sha256) of the corpus a valid attestation names; coverage records only a bare ref, and
    its own sha256 check still decides."""
    attest = _attest(app, arch)
    meta = attest.get("_meta") if isinstance(attest, dict) else None
    if not isinstance(meta, dict):
        return None
    root, sha = meta.get("cache_root"), meta.get("cache_sha256")
    if (isinstance(root, str) and isinstance(sha, str)
            and os.path.isdir(os.path.expanduser(root))):
        return os.path.expanduser(root), sha
    return None


def _read_fresh_coverage(app, path: str, arch: str, schema_path: str
                         ) -> tuple[dict | None, bytes | None,
                                    tuple | None, list[str]]:
    """Read one coverage artifact and cache its freshness decision. A corpus missing here leaves
    coverage unverified, which is withheld, never served on its bindings alone."""
    # Before taking the coverage lock.
    attest_root = _attest_corpus_root(app, arch)
    with app.evidence.coverage_freshness_lock:
        try:
            before = path_identity(path)
            with open(path, "rb") as fh:
                raw = fh.read()
            after = path_identity(path)
            if before != after:
                return None, None, after, ["coverage changed while reading"]
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError,
                RecursionError) as exc:
            return (None, None, file_identity(path),
                    [f"coverage unreadable ({exc})"])
        if not isinstance(data, dict) or not isinstance(data.get("_meta"), dict):
            return None, None, after, ["coverage root/meta is not an object"]

        meta = data["_meta"]
        modifier_ref = meta.get("modifier_order")
        modifier_path = _attest_repo_path(app, modifier_ref, arch)
        corpus_ref = meta.get("corpus")
        if attest_root is not None and attest_root[1] == meta.get(
                "corpus_sha256"):
            corpus_base, base_source = attest_root[0], (
                "the attestation's _meta.cache_root")
        elif app.cfg.corpus_build_dir:
            corpus_base, base_source = (app.cfg.corpus_build_dir,
                                        "$CORPUS_BUILD_DIR")
        else:
            corpus_base, base_source = (os.path.expanduser("~/corpus_build"),
                                        "the default ~/corpus_build")

        def freshness_key():
            corpus_path = (_attest_cache_path(app, arch, corpus_ref,
                                              base_override=corpus_base)
                           if isinstance(corpus_ref, str) and corpus_ref
                           else None)
            return (
                arch, path, file_identity(path),
                schema_path, file_identity(schema_path),
                modifier_path, file_identity(modifier_path),
                corpus_path, file_identity(corpus_path),
            )

        key = freshness_key()
        cached = app.evidence.coverage_freshness.get(path)
        # JDI preview state can change while identities do not.
        if (cached is not None and cached["key"] == key
                and (cached["jdi"] is None
                     or cached["jdi"] == _preview_allows_stale_evidence(app, arch))):
            return cached["result"]

        reasons = []
        schema_ref = meta.get("schema")
        want_schema = meta.get("schema_sha256")
        if not isinstance(schema_ref, str) or not schema_ref:
            reasons.append("coverage schema reference missing")
        if not isinstance(want_schema, str):
            reasons.append("coverage schema hash missing")
        else:
            reason = _stable_sha_reason(
                schema_path, want_schema, "coverage schema")
            if reason:
                reasons.append(reason)

        want_modifier = meta.get("modifier_order_sha256")
        if modifier_path is None:
            reasons.append("coverage modifier-order reference missing")
        elif not isinstance(want_modifier, str):
            reasons.append("coverage modifier-order hash missing")
        else:
            reason = _stable_sha_reason(
                modifier_path, want_modifier, "coverage modifier-order")
            if reason:
                reasons.append(reason)

        want_corpus = meta.get("corpus_sha256")
        want_bytes = meta.get("corpus_bytes")
        if not isinstance(corpus_ref, str) or not corpus_ref:
            reasons.append("coverage corpus reference missing")
        if not isinstance(want_corpus, str):
            reasons.append("coverage corpus hash missing")
        if not isinstance(want_bytes, int) or isinstance(want_bytes, bool):
            reasons.append("coverage corpus byte count missing")
        corpus_path = key[-2]
        if not reasons and key[-1] is None and app.cfg.public:
            reasons.append("The coverage corpus was not found, so its SHA-256 is unverified.")
        elif not reasons and key[-1] is None:
            where = (corpus_ref if os.path.isabs(os.path.expanduser(corpus_ref))
                     else f"{corpus_ref} under {corpus_base} ({base_source})")
            reasons.append(f"coverage corpus {where} not found; its sha256 "
                           "is unverified")
        elif not reasons and corpus_path:
            reasons.extend(_rowcache_stale_reasons(
                corpus_path, want_bytes=want_bytes, want_sha=want_corpus,
                storage=meta.get("corpus_storage"), noun="coverage corpus",
                verify_raw_sha=True))

        final_key = freshness_key()
        if final_key != key:
            reasons.append("coverage inputs changed during freshness check")
        jdi = _preview_allows_stale_evidence(app, arch) if reasons else None
        if jdi:
            result = (data, raw, after, reasons)
        else:
            result = ((data, raw, after, []) if not reasons
                      else (None, None, after, reasons))
        if final_key == key:
            app.evidence.coverage_freshness[path] = {"key": key, "result": result,
                                         "jdi": jdi}
        return result


def _coverage_path(app, arch: str) -> str:
    return os.path.join(app.schemas_dir, arch, "coverage_by_variant.json")


# Lazy: hashing the row cache must not block import or bind.
def _load_coverage_by_variant(app, arch: "str | None" = None) -> dict:
    arch = app.arch if arch is None else arch
    schema_path = app.arch_paths.get(arch)
    if schema_path is None:
        return {}
    path = _coverage_path(app, arch)
    data, _raw, _checked_identity, reasons = _read_fresh_coverage(app,
        path, arch, schema_path)
    if reasons and file_identity(path) is not None:
        disposition = ("serving explicitly unsafe JDI preview evidence"
                       if data is not None else
                       "suppressing stale or unverifiable evidence; fix "
                       "the corpus root or rebuild via "
                       "tools/build_coverage_by_variant.py")
        print("STALE coverage_by_variant: " + "; ".join(reasons)
              + " — " + disposition, file=sys.stderr)
    return data or {}


def _coverage_message(app, reasons: list[str]) -> str:
    """Omit filesystem exception details from public replies."""
    if app.cfg.public:
        reasons = [reason.partition(" (")[0] for reason in reasons]
    return "; ".join(reasons)


def _coverage_suppressed_reason(app, arch: "str | None" = None) -> "str | None":
    """Why present coverage is withheld as stale, else None."""
    arch = app.arch if arch is None else arch
    schema_path = app.arch_paths.get(arch)
    if schema_path is None:
        return None
    path = _coverage_path(app, arch)
    if file_identity(path) is None:
        return None
    data, _raw, _ident, reasons = _read_fresh_coverage(app, path, arch, schema_path)
    if data is not None or not reasons:
        return None
    return _coverage_message(app, reasons)


def _attest_archs(app) -> list:
    """Known arches in numeric order, minus DROPPED_ARCHS so a patched registry cannot resurrect
    one."""
    def key(a):
        m = re.search(r"(\d+)", a)
        return (int(m.group(1)) if m else 0, a)
    dropped = set(DROPPED_ARCHS)
    return sorted((a for a in app.arch_paths if a not in dropped), key=key)


def _q1(q: dict, key: str, default: str = "") -> str:
    return q.get(key, [default])[0].strip()


def _axis_archs(app, q: dict) -> tuple:
    arch_q = _q1(q, "arch").lower()
    if arch_q and arch_q not in app.arch_paths:
        return arch_q, [], {"ok": False, "error": app.schema_request_error(arch_q)}
    return arch_q, ([arch_q] if arch_q else _attest_archs(app)), None


def _axis_unavailable(reg, load, archs: list, out: dict,
                      named: "str | None" = None) -> "dict | None":
    """None when an arch has this axis's evidence, else `out` naming each withheld artifact and why.
    None when an arch has this axis's evidence, else `out` naming each withheld artifact and why."""
    if any(load(a) for a in archs):
        return None
    suppressed = ({a: r for a in archs if (r := reg.suppressed_reason(a))}
                  if reg.suppresses else {})
    if suppressed:
        out["suppressed"] = suppressed
        out["reason"] = suppressed.get(named) or "; ".join(
            f"{a}: {r}" for a, r in sorted(suppressed.items()))
    return out


def _verified_variant_names(app, arch: str) -> "dict | None":
    """Use a complete attestation name index only for its exact schema and file bytes.

    Walking the evidence table must not evict the reader's active sibling
    assembler just to recover two fields the exporter has already compared.
    The primary remains the server's startup snapshot.
    """
    expected = distribution.ATTEST_VARIANTS_SHA256.get(arch)
    if not expected or arch == app.arch:
        return None
    path = _attest_path(app, arch)
    schema = app.arch_paths.get(arch)
    before = file_identity(path), file_identity(schema)
    if None in before:
        return None
    art = _attest(app, arch)
    if not art or _file_sha(app, path) != expected:
        return None
    schema_sha = art["_meta"]["schema_sha256"]
    if (schema_sha and _schema_file_sha(app, arch) == schema_sha
            and before == (file_identity(path), file_identity(schema))):
        return art["variants"]
    return None


def _schema_variants(app, arch: str) -> "dict | None":
    """Each variant's base_name and ins_key, or None if the context cannot load."""
    names = _verified_variant_names(app, arch)
    if names is not None:
        return names
    path = app.arch_paths.get(arch)
    ident = path_identity(path) if path else None
    if ident is not None and app.evidence.attest_schema_bad.get(arch) == ident:
        return None
    try:
        # held for this read only: the attest routes walk every arch, and the variants need no engine
        with MEM.request(app):
            ctx = app.arch_ctx(arch)
    except Exception as e:
        app.evidence.attest_schema_bad[arch] = ident
        print(f"attest[{arch}]: schema context unavailable "
              f"({type(e).__name__}: {e}) — reporting attestation "
              "unavailable for this arch", file=sys.stderr)
        return None
    app.evidence.attest_schema_bad.pop(arch, None)
    return ((ctx["schema"] if ctx else app.schema).get("variants")) or {}


def _attest_ins_keys(variants) -> set:
    """Each variant's ins_key, or the one its key implies, where it is a str (only a str equals a
    vk's, and a list would not hash): what `_attest_vk_arch` finds a vk's among. viewerstore.memo
    keeps it per native schema, which cannot change."""
    keys = ((own or _attest_ins_key(k)) for k, own in VS.field_items(variants, "ins_key"))
    return {key for key in keys if isinstance(key, str)}


def _base_names(variants) -> set:
    """Each variant's base_name ("" for none) that is a str, as above."""
    names = ((b or "") for _vk, b in VS.field_items(variants, "base_name"))
    return {name for name in names if isinstance(name, str)}


def _attest_vk_arch(app, arch: str, vk: str) -> dict:
    art = _attest(app, arch)
    if art is None:
        return app.evidence.attest.unavail_entry(arch)
    variants = _schema_variants(app, arch)
    if variants is None:
        return {"available": False,
                "reason": "schema context unavailable for this arch"}
    in_schema = vk in variants or _attest_ins_key(vk) in VS.memo(
        variants, "attest_ins_keys", lambda: _attest_ins_keys(variants))
    if not in_schema:
        return {"in_schema": False, "verdict": "not-in-schema"}
    rows, matched_by, matched_vks = _attest_vk_rows(art, vk)
    out = {"in_schema": True, "rows": rows,
           "verdict": "corpus-safe" if rows > 0 else "oracle-only"}
    if rows > 0:
        out["matched_by"] = matched_by
        if matched_by != "vk":
            out["matched_vks"] = matched_vks
        if len(matched_vks) == 1:
            gv = (art.get("group_values") or {}).get(matched_vks[0])
            if gv:
                out["groups"] = gv
        combos: dict = {}
        for k in matched_vks:
            for combo, n in ((art.get("head_combos") or {}).get(k) or {}).items():
                combos[combo] = combos.get(combo, 0) + int(n or 0)
        if combos:
            out["head_combos"] = combos
    return out


def _api_attest_vk(app, vk: str, archs: list) -> dict:
    if len(vk) > 256:
        return {"ok": False, "error": "vk too long"}
    per_arch = {a: _attest_vk_arch(app, a, vk) for a in archs}
    base_names = {
        a: S._vk_base_name(app, vk, {"variants": _schema_variants(app, a) or {}})
        for a in archs
    }
    distinct = {name for name in base_names.values() if name}
    out = {
        "ok": True, "available": True, "vk": vk,
        "base_name": next(iter(distinct)) if len(distinct) == 1 else None,
        "ins_key": _attest_ins_key(vk),
        "per_arch": per_arch, "summary": _attest_summary(per_arch),
    }
    if len(distinct) > 1:
        out["base_names"] = base_names
    return out


def _api_attest_hex(app, hex_in: str, arch_q: str, archs: list,
                    order: str = "") -> dict:
    """Route + decode + attest for the bit editor: decoded SASS, head combo verdict and per-group
    tokens. `order`: ic/be (one number), nsight (lo||hi), le (memory order)."""
    hex_str = hex_in.lower().replace("0x", "").replace(" ", "")
    if len(hex_str) != 32 or not all(c in "0123456789abcdef" for c in hex_str):
        return {"ok": False, "error": "expected 32 hex chars"}
    ctx = app.arch_ctx(arch_q) if arch_q else None
    schema = ctx["schema"] if ctx else app.schema
    try:
        if order in ("ic", "be"):
            ic = int(hex_str, 16)
            v = SD.find_variant(schema, ic)
        elif order == "nsight":
            ic = SD.parse_cuobjdump_hex(hex_str)
            v = SD.find_variant(schema, ic)
        elif order == "le":
            ic = int.from_bytes(bytes.fromhex(hex_str), "little")
            v = SD.find_variant(schema, ic)
        elif order:
            return {"ok": False,
                    "error": "unknown order (expected ic|be|nsight|le)"}
        else:
            ic, v = SD.parse_hex_routed(schema, hex_str)
    except Exception as e:
        return {"ok": False, "error": f"routing fail: {type(e).__name__}: {e}"}
    try:   # the word routes to v again: its key, by the router that routed it
        rvk = SD.find_variant_key(schema, ic) if v is not None else None
    except Exception as e:
        return {"ok": False, "error": f"routing fail: {type(e).__name__}: {e}"}
    if v is None or rvk is None:
        return {"ok": True, "available": True, "matched": False, "sass": None,
                "vk": None, "reason": "no variant routes this encoding"}
    out = _api_attest_vk(app, rvk, archs)
    if not out.get("ok"):
        return out
    try:
        sass = SD.decode_ic(v, ic)
    except Exception:
        sass = None
    combo = None
    if sass:
        toks = sass.split()
        head = (toks[1] if toks[0].startswith("@") and len(toks) > 1
                else toks[0]).rstrip(";")
        combo = ".".join(head.split(".")[1:])
    out.update({"matched": True, "ic_hex": f"0x{ic:032x}",
                "sass": sass, "head_combo": combo})
    if combo is not None:
        combo_per_arch = {}
        for a in archs:
            e = out["per_arch"].get(a) or {}
            if e.get("available") is False:
                combo_per_arch[a] = {"available": False}
            elif not e.get("in_schema"):
                combo_per_arch[a] = {"verdict": "not-in-schema"}
            else:
                rows = int((e.get("head_combos") or {}).get(combo) or 0)
                combo_per_arch[a] = {
                    "rows": rows,
                    "verdict": "corpus-safe" if rows > 0 else "oracle-only"}
        out["combo_per_arch"] = combo_per_arch
    groups_current = []
    for i, g in enumerate(v.get("modifier_groups") or []):
        try:
            val = SD.group_value(g, ic)
        except Exception:
            continue
        token = (g.get("values") or {}).get(str(val)) or ""
        rows_per_arch = {}
        for a in archs:
            art = _attest(app, a)
            if art is None:
                continue  # Unknown, not zero.
            n = 0
            _rows, _by, mvks = _attest_vk_rows(art, rvk)
            if len(mvks) == 1:
                gv = (art.get("group_values") or {}).get(mvks[0]) or []
                if i < len(gv) and token in (gv[i].get("tokens") or {}):
                    n = gv[i]["tokens"][token]
                else:  # The token is the arch-stable join key.
                    for ge in gv:
                        if token in (ge.get("tokens") or {}):
                            n = ge["tokens"][token]
                            break
            rows_per_arch[a] = int(n or 0)
        groups_current.append({
            "bits": ",".join(f"{w[0]}+{w[1]}" for w in VS.grp_bits(g)),
            "token": token, "value": val, "rows_per_arch": rows_per_arch})
    out["groups_current"] = groups_current
    return out


def _api_attest_mnemonic(app, name: str, tokens: str, archs: list,
                         per_token: bool = False) -> dict:
    """Mnemonic roll-up; `tokens` filters head combos by subset, `per_token` adds
    token_rows/token_vks."""
    if len(name) > 64:
        return {"ok": False, "error": "mnemonic too long"}
    name = name.upper()
    want = {t.upper() for t in tokens.split(".") if t} if tokens else None
    per_arch = {}
    for a in archs:
        art = _attest(app, a)
        if art is None:
            per_arch[a] = app.evidence.attest.unavail_entry(a)
            continue
        sv = _schema_variants(app, a)
        if sv is None:
            per_arch[a] = {"available": False,
                           "reason": "schema context unavailable for this arch"}
            continue
        if name not in VS.memo(sv, "base_names", lambda: _base_names(sv)):
            per_arch[a] = {"in_schema": False, "verdict": "not-in-schema"}
            continue
        rows = int((art.get("mnemonics") or {}).get(name) or 0)
        e = {"in_schema": True, "rows": rows,
             "verdict": "corpus-safe" if rows > 0 else "oracle-only"}
        if want is not None:
            m_rows = m_combos = 0
            m_vks = []
            for k, ent in (art.get("variants") or {}).items():
                if (ent.get("base_name") or "") != name:
                    continue
                hit = False
                for combo, n in ((art.get("head_combos") or {}).get(k) or {}).items():
                    if want <= set(combo.split(".")):
                        m_rows += int(n or 0)
                        m_combos += 1
                        hit = True
                if hit:
                    m_vks.append(k)
            e["tokens_match"] = {"rows": m_rows, "combos": m_combos,
                                 "vks": sorted(m_vks)}
        if per_token:
            tok_rows: dict = {}
            tok_vks: dict = {}
            contract = art.get("_token_evidence") or {}
            by_variant = art.get("token_rows") or {}
            complete = (
                contract.get("format") == "schema-active-token-carriers-v1"
                and contract.get("complete") is True
                and isinstance(by_variant, dict)
            )
            for k, ent in (art.get("variants") or {}).items():
                if (ent.get("base_name") or "") != name:
                    continue
                if complete:
                    for tok, n in (by_variant.get(k) or {}).items():
                        n = int(n or 0)
                        if n <= 0:
                            continue
                        tok_rows[tok] = tok_rows.get(tok, 0) + n
                        tok_vks.setdefault(tok, set()).add(k)
                else:
                    for combo, n in ((art.get("head_combos") or {}).get(k) or {}).items():
                        for tok in combo.split("."):
                            if not tok:
                                continue
                            tok_rows[tok] = tok_rows.get(tok, 0) + int(n or 0)
                            tok_vks.setdefault(tok, set()).add(k)
            e["token_rows"] = tok_rows
            e["token_vks"] = {t: sorted(s) for t, s in tok_vks.items()}
            e["token_evidence"] = {
                "format": contract.get("format", "head-combos-v1"),
                "scope": "all-schema-carriers" if complete else "mnemonic-head-only",
                "complete": complete,
            }
        per_arch[a] = e
    return {"ok": True, "available": True, "base_name": name,
            "per_arch": per_arch, "summary": _attest_summary(per_arch)}


def api_attest(app, query_string: str) -> dict:
    """Attestation for vk=, hex= (with order=) or mnemonic= (with tokens=); arch= narrows."""
    q = _qs(query_string)
    vk, hex_in, mnemonic = _q1(q, "vk"), _q1(q, "hex"), _q1(q, "mnemonic")
    if sum(1 for x in (vk, hex_in, mnemonic) if x) != 1:
        return {"ok": False,
                "error": "exactly one of vk= | hex= | mnemonic= is required"}
    arch_q, archs, err = _axis_archs(app, q)
    out = err or _axis_unavailable(
        app.evidence.attest, functools.partial(_attest, app), archs,
        {"ok": True, "available": False}, named=arch_q)
    if out:
        return out
    if hex_in:
        return _api_attest_hex(app, hex_in, arch_q, archs, _q1(q, "order").lower())
    if mnemonic:
        return _api_attest_mnemonic(app, mnemonic, _q1(q, "tokens"), archs,
                                    _q1(q, "per_token") in ("1", "true"))
    return _api_attest_vk(app, vk, archs)


def api_attest_matrix(app, query_string: str = "") -> dict:
    """Bulk UI feed: vks across all arches with per-arch row counts (null = no artifact, unknown not
    zero)."""
    def build(archs: list, arts: dict) -> dict:
        exact: dict = {}
        by_ik: dict = {}
        for a in archs:
            variants = (arts[a] or {}).get("variants") or {}
            exact[a] = {k: int(v.get("rows") or 0) for k, v in variants.items()}
            ik: dict = {}
            for k, v in variants.items():
                kk = v.get("ins_key") or _attest_ins_key(k)
                ik[kk] = ik.get(kk, 0) + int(v.get("rows") or 0)
            by_ik[a] = ik
        out_variants: dict = {}
        ins_key_matched: dict = {}
        for k in sorted(set().union(*exact.values())):
            row = []
            for a in archs:
                if arts[a] is None:
                    row.append(None)
                    continue
                n = exact[a].get(k)
                if n is None:
                    n = by_ik[a].get(_attest_ins_key(k))
                    if n is None:
                        n = 0
                    else:
                        ins_key_matched.setdefault(k, []).append(a)
                row.append(n)
            out_variants[k] = row
        return {"ok": True, "available": True, "archs": archs,
                "available_archs": [a for a in archs if arts[a] is not None],
                "variants": out_variants,
                "ins_key_matched": ins_key_matched}

    return app.evidence.attest.matrix_payload(functools.partial(_attest, app), build)


def _api_legality_vk(app, vk: str, archs: list) -> dict:
    if len(vk) > 256:
        return {"ok": False, "error": "vk too long"}
    per_arch = {a: (_legality_entry(r, vk) if (r := _legality(app, a)) is not None
                    else app.evidence.legality.unavail_entry(a)) for a in archs}
    return {"ok": True, "available": True, "vk": vk, "matched_by": "vk",
            "per_arch": per_arch, "summary": _legality_summary(per_arch),
            "meta": {a: _legality_meta(r) for a in archs
                     if (r := _legality(app, a)) is not None}}


def _vk_base_map(app, arch: str) -> "dict | None":
    """Variant key to base name for the current schema, or None without a schema."""
    key = (arch, None if arch == app.arch else file_identity(app.arch_paths.get(arch)))
    with app.evidence.vk_base_maps_lock:
        got = app.evidence.vk_base_maps.get(key)
    if got is not None:
        return got
    # held for this read only: /api/legality?base= walks every arch, and the map needs no engine
    with MEM.request(app):
        variants = _verified_variant_names(app, arch)
        if variants is None:
            ctx = app.arch_ctx(arch)
            schema = ctx["schema"] if ctx else (app.schema if arch == app.arch else None)
            if not isinstance(schema, Mapping):
                return None
            variants = schema.get("variants") or {}
        m = {}
        for vk, b in VS.field_items(variants, "base_name", or_empty=True):
            if isinstance(b, str) and b:
                m[vk] = b
    with app.evidence.vk_base_maps_lock:
        app.evidence.vk_base_maps[key] = m
    return m


def _api_legality_base(app, base: str, archs: list) -> dict:
    """Every verdict for this mnemonic, per arch."""
    if len(base) > 64 or not re.fullmatch(r"[A-Za-z0-9._]+", base):
        return {"ok": False, "error": "bad base"}
    want = base.upper()
    per_arch: dict = {}
    for a in archs:
        reg = _legality(app, a)
        if reg is None:
            per_arch[a] = app.evidence.legality.unavail_entry(a)
            continue
        rows: dict = {}
        counts: dict = {}
        verdicts = reg.get("verdicts") or {}
        names = (_vk_base_map(app, a) or {}) if verdicts else {}
        for vk in verdicts:
            if (names.get(vk) or vk.split(".", 1)[-1].split("_", 1)[0]) != want:
                continue
            ent = _legality_entry(reg, vk)
            ent.pop("settings", None)
            rows[vk] = ent
            st = ent.get("status") or "untested"
            counts[st] = counts.get(st, 0) + 1
        per_arch[a] = {"available": True, "variants": rows, "counts": counts,
                       "n_verdicts": len(rows)}
    return {"ok": True, "available": True, "base": want, "matched_by": "base",
            "per_arch": per_arch,
            "meta": {a: _legality_meta(r) for a in archs
                     if (r := _legality(app, a)) is not None}}


def _api_legality_text(app, text: str, archs: list) -> dict:
    """Each arch resolves the text through its own index and names the vk it matched."""
    if len(text) > 512:
        return {"ok": False, "error": "text too long"}
    key = _legality_text_key(text)
    if not key:
        return {"ok": False, "error": "empty text"}
    per_arch: dict = {}
    matched_vks: dict = {}
    for a in archs:
        reg = _legality(app, a)
        if reg is None:
            per_arch[a] = app.evidence.legality.unavail_entry(a)
            continue
        hit = (reg.get("by_text") or {}).get(key)
        if hit is None:
            per_arch[a] = {"available": True, "in_artifact": False,
                           "status": "untested", "matched": False}
            continue
        ent = _legality_entry(reg, hit["vk"])
        ent["matched"] = True
        ent["vk"] = hit["vk"]
        if hit.get("ambiguous"):
            ent["ambiguous_text"] = True
        if hit.get("settings"):
            ent["matched_settings"] = hit["settings"]
            sts = {_legality_status(s) for s in hit["settings"]}
            if len(sts) == 1:
                ent["status"] = next(iter(sts))
        per_arch[a] = ent
        matched_vks[a] = hit["vk"]
    return {"ok": True, "available": True, "text": text, "text_key": key,
            "matched_by": "text", "matched_vks": matched_vks,
            "per_arch": per_arch, "summary": _legality_summary(per_arch),
            "meta": {a: _legality_meta(r) for a in archs
                     if (r := _legality(app, a)) is not None}}


def api_legality(app, query_string: str) -> dict:
    """Legality for vk=, text= or base=; arch= narrows. Per-arch verdicts plus the worst-case
    summary."""
    q = _qs(query_string)
    vk, text, base = _q1(q, "vk"), _q1(q, "text"), _q1(q, "base")
    arch_q, archs, err = _axis_archs(app, q)
    if err:
        return err
    if sum(1 for x in (vk, text, base) if x) != 1:
        return {"ok": False, "error": "pass exactly one of vk=, text= or base="}
    out = _axis_unavailable(
        app.evidence.legality, functools.partial(_legality, app), archs,
        {"ok": True, "available": False, "reason": "no silicon-legality "
         "artifact for " + (arch_q or "any known arch")})
    if out:
        return out
    if vk:
        return _api_legality_vk(app, vk, archs)
    if base:
        return _api_legality_base(app, base, archs)
    return _api_legality_text(app, text, archs)


def api_legality_matrix(app, query_string: str = "") -> dict:
    """The /api/attest_matrix twin: per-arch status (null = no artifact, unknown not legal), counts,
    provenance."""
    def build(archs: list, regs: dict) -> dict:
        statuses = {a: {k: _legality_status(v)
                        for k, v in ((regs[a] or {}).get("verdicts")
                                     or {}).items()}
                    for a in archs}
        counts: dict = {}
        for a in archs:
            if regs[a] is None:
                continue
            c: dict = {}
            for st in statuses[a].values():
                c[st] = c.get(st, 0) + 1
            counts[a] = c
        out_variants: dict = {}
        for k in sorted(set().union(*(set(s) for s in statuses.values()))):
            out_variants[k] = [statuses[a].get(k) if regs[a] is not None
                               else None for a in archs]
        return {
            "ok": True, "available": True, "archs": archs,
            "available_archs": [a for a in archs if regs[a] is not None],
            "statuses": list(LEGALITY_STATUSES),
            "variants": out_variants, "counts": counts,
            "meta": {a: _legality_meta(regs[a]) for a in archs
                     if regs[a] is not None},
        }

    return app.evidence.legality.matrix_payload(functools.partial(_legality, app), build)


def api_pipeline_reference(app, query_string: str) -> dict:
    """Arch-local catalog classifications, not measurements; never export its retired latency/peak
    estimates."""
    arch = parse_qs(query_string).get("arch", [""])[0]
    if arch not in C._known_archs(app):
        return {"ok": False, "error": "unknown architecture"}
    root = app.cfg.pipeline_reference_dir or os.path.join(app.repo_dir, "schemas")
    path = os.path.join(root, arch, "pipes.json")
    concrete = AS._concrete_asset(path)
    if not concrete or AS._path_location_arch(app, concrete) not in (None, arch):
        return {"ok": False, "error": "pipeline reference catalog unavailable"}
    try:
        with open(concrete, "rb") as f:
            raw = f.read()
        catalog = json.loads(raw)
        rows = {key: {k: r[k] for k in ("pipe", "subpipe", "status", "ncu_no_issue") if k in r}
                for key, r in catalog.items() if isinstance(r, dict) and (r.get("pipe") or r.get("ncu_no_issue"))}
        return {"ok": True, "kind": "isa-pipeline-reference@1", "arch": arch,
                "basis": "historical-reference", "sha256": hashlib.sha256(raw).hexdigest(), "rows": rows}
    except (OSError, ValueError):
        return {"ok": False, "error": "pipeline reference catalog unavailable"}


# Cache PTX presence by every contributor identity; per-arch verdicts feed api_archs.
def _ptx_corr_classify_async(app) -> None:
    try:
        ptx_presence(app)
    finally:
        app.evidence.ptx_corr_kick.clear()


def _ptx_corr_capability_state(app, arch: str, kick: bool = True) -> str:
    """'data'|'empty'|'unreadable'|'missing'|'unchecked'."""
    path = _ptx_corr_path(app, arch)
    if path is None:
        return "missing"
    ident = (path, file_identity(path))
    if ident[1] is None:
        return "missing"
    rec = app.evidence.ptx_corr.get(arch)
    if rec and rec[0] == ident:
        return rec[1]
    if kick and not app.evidence.ptx_corr_kick.is_set():
        app.evidence.ptx_corr_kick.set()
        threading.Thread(target=_ptx_corr_classify_async, args=(app,), daemon=True).start()
    return "unchecked"


def _ptx_oracle_evidence_heads(oracle: object,
                               arch: "str | None" = None) -> dict[str, list[str]]:
    """Heads with at least one record per side, plus oracle.printed for `arch` (every head a probe
    prints, which the capped maps never hold)."""
    out: dict[str, list[str]] = {}
    printed = oracle.get("printed") if isinstance(oracle, dict) and arch else None
    printed = printed.get(arch) if isinstance(printed, dict) else None
    for side, plain in (("ptx_to_sass", "ptx"), ("sass_to_ptx", "sass")):
        heads = oracle.get(side) if isinstance(oracle, dict) else None
        out[side] = ([head for head, recs in heads.items()
                      if isinstance(recs, list) and recs]
                     if isinstance(heads, dict) else [])
        extra = printed.get(plain) if isinstance(printed, dict) else None
        if isinstance(extra, list):
            listed = set(out[side])
            for h in extra:
                if isinstance(h, str) and h and h not in listed:
                    listed.add(h)
                    out[side].append(h)
    return out


def _ptx_oracle_has_evidence(oracle: dict) -> bool:
    """An empty artifact counted as covered would make every head read absent."""
    heads = _ptx_oracle_evidence_heads(oracle)
    return any(heads[side] for side in ("ptx_to_sass", "sass_to_ptx"))


def ptx_presence_sources(app) -> list[tuple[str, str]]:
    """(arch, artifact path incl. .gz) per arch carrying the asset."""
    return [(arch, path) for arch in sorted(app.arch_paths, key=C._arch_sort_key)
            if (path := _ptx_corr_path(app, arch))]


def _ptx_corr_path(app, arch: str) -> "str | None":
    base = AS._arch_asset_path(app, arch, "ptx_correlation.json")
    return AS._concrete_asset(base) if base else None


def api_ptx_presence(app, _q: str = "") -> dict:
    return ptx_presence(app)


def ptx_presence(app) -> dict:
    """Cross-SM PTX-oracle presence with missing, empty and unreadable arches named, so unmeasured
    is not negative."""
    known = sorted(app.arch_paths, key=C._arch_sort_key)
    sources = ptx_presence_sources(app)
    if not sources:
        return {"ok": True, "available": False, "archs": [],
                "covered_archs": [], "empty_archs": [], "unreadable_archs": [],
                "missing_archs": known, "ptx": {}, "sass": {}}
    # the full stat: a float mtime and the size miss a same-size rewrite within a tick
    identity = tuple((arch, path, file_identity(path)) for arch, path in sources)
    with app.evidence.ptx_presence_lock:
        if identity in app.evidence.ptx_presence:
            return app.evidence.ptx_presence.lookup(identity)
        archs = [arch for arch, _ in sources]
        ptx: dict[str, list[int]] = {}
        sass: dict[str, list[int]] = {}
        used: list[str] = []
        empty: list[str] = []
        unreadable: list[str] = []
        transient = False           # a read that failed: answered, but nothing is kept
        for idx, (arch, path) in enumerate(sources):
            try:
                opener = gzip.open if path.endswith(".gz") else open
                with opener(path, "rt") as fh:
                    art = json.load(fh) or {}
                if not isinstance(art, dict):  # A JSON list or scalar is no artifact.
                    raise ValueError(f"top level is a {type(art).__name__}, not an object")
            except Exception as exc:  # An unreadable artifact is not an endpoint failure.
                print(f"ptx_presence: skipping {path}: {exc}", file=sys.stderr)
                unreadable.append(arch)
                if isinstance(exc, OSError) and not isinstance(exc, gzip.BadGzipFile):
                    transient = True
                else:               # a verdict on the bytes: kept with their identity
                    app.evidence.ptx_corr[arch] = (identity[idx][1:], "unreadable")
                continue
            oracle = art.get("oracle") or {}
            heads = _ptx_oracle_evidence_heads(oracle, arch)
            stat_evidence = any(
                isinstance(m, dict) and any(m.values())
                for side in ("ptx_to_sass", "sass_to_ptx")
                for m in (art.get(side) or {}).values())
            has_oracle = bool(heads["ptx_to_sass"] or heads["sass_to_ptx"])
            app.evidence.ptx_corr[arch] = (
                identity[idx][1:],
                "data" if (stat_evidence or has_oracle) else "empty")
            if not has_oracle:
                empty.append(arch)
                continue
            used.append(arch)
            for side, dest in (("ptx_to_sass", ptx), ("sass_to_ptx", sass)):
                for head in heads[side]:
                    dest.setdefault(head, []).append(idx)
        present = set(archs)  # Has an artifact; not the same as covered.
        payload = {"ok": True, "available": bool(used), "archs": archs,
                   "covered_archs": used, "empty_archs": empty,
                   "unreadable_archs": unreadable,
                   "missing_archs": [a for a in known if a not in present],
                   "ptx": ptx, "sass": sass}
        if transient:
            return payload
        return app.evidence.ptx_presence.put(identity, payload)


def _file_sha(app, path: "str | None") -> "str | None":
    """SHA256 cached by file identity; None for an unstable read."""
    if not path:
        return None

    def stable_sha(path):
        ident = path_identity(path)
        digest = sha256_file(path)
        if path_identity(path) != ident:
            raise OSError("changed while hashed")
        return digest
    try:
        return app.evidence.file_sha.get(path, stable_sha)
    except OSError:
        return None


def _schema_file_sha(app, arch: str) -> "str | None":
    return _file_sha(app, app.arch_paths.get(arch))


def _served_sha(app, arch: str) -> "str | None":
    """The sha of the schema the server answers with for arch: the primary's startup snapshot (None
    once the file on disk has changed, since the page then indexes other bytes), else the file's."""
    if arch == app.arch:
        return None if _primary_schema_changed(app) else app.schema_sha256
    return _schema_file_sha(app, arch)


_PRIMARY_SCHEMA_CHANGED = ("primary schema changed on disk since the server "
                           "started; restart the viewer")


def _primary_schema_changed(app) -> bool:
    """The primary never hot-reloads, so different bytes on disk mean the page indexes another
    schema."""
    sha = _schema_file_sha(app, app.arch)
    return sha is not None and sha != app.schema_sha256


def _unavailable(e: Exception) -> str:
    """Why an optional evidence file is not used, without the server's paths."""
    if isinstance(e, FileNotFoundError):
        return "not published on this server"
    return f"unreadable ({type(e).__name__})" if isinstance(e, OSError) else str(e)


def api_xarch_adjudication(app, _q: str = "") -> dict:
    """Oracle adjudication of the ISA SM Versions differences (xarch_vocab_adjudicate.py
    --artifact); arches whose schema changed since are reported in `stale`."""
    try:
        identity = path_identity(os.path.join(app.schemas_dir, "xarch_adjudication.json"))
    except OSError as e:
        return {"available": False, "error": _unavailable(e)}
    with app.evidence.xarch_adj_lock:
        if identity not in app.evidence.xarch_adj:
            try:
                with open(os.path.join(app.schemas_dir, "xarch_adjudication.json")) as f:
                    payload = json.load(f)
            except (OSError, ValueError) as e:
                return {"available": False, "error": _unavailable(e)}
            app.evidence.xarch_adj.put(identity, payload)
        payload = app.evidence.xarch_adj.lookup(identity)
    meta = payload.get("_meta") if isinstance(payload, dict) else None
    shas = (meta or {}).get("schema_sha256") or {}
    stale = {}
    for arch, sha in shas.items():
        cur = _served_sha(app, arch)
        stale[arch] = (cur is None) or (cur != sha)
    rows, dropped = [], 0
    for r in payload.get("rows") or []:
        rs = r.get("schema_sha256") if isinstance(r, dict) else None
        if not isinstance(rs, dict) or not rs:
            dropped += 1
            continue
        # An absence claim binds both present and missing arches.
        need = set(r.get("have") or []) | ({r.get("missing")} if r.get("missing") else set())
        if not need or any(a not in rs for a in need):
            dropped += 1
            continue
        fresh = True
        for arch, sha in rs.items():
            cur = _served_sha(app, arch)
            if cur is None or cur != sha:
                fresh = False
                break
        if fresh:
            rows.append(r)
        else:
            dropped += 1
    return {"available": True, "_meta": meta or {}, "stale": stale,
            "rows": rows, "dropped_stale_rows": dropped}


def api_xarch_verdicts(app, _q: str = "") -> dict:
    """Oracle-confirmed reading of schema arch absences: a real refusal or rename vs an unprobed
    hole."""
    try:
        with open(os.path.join(app.schemas_dir, "xarch_verdicts.json")) as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError("cross-architecture verdict artifact is not an object")
        meta = payload.get("_meta") or {}
        if not isinstance(meta, dict) or not isinstance(meta.get("arches", []), list) \
                or any(not isinstance(a, str) for a in meta.get("arches", [])):
            raise ValueError("cross-architecture verdict metadata is malformed")
        shas = meta.get("schema_sha256") or {}
        mnemonics = payload.get("mnemonics")
        if not isinstance(shas, dict) or not isinstance(mnemonics, dict):
            raise ValueError("cross-architecture verdict artifact has no schema bindings")
        required = set(meta.get("arches") or []) | set(shas)
        for cells in mnemonics.values():
            if not isinstance(cells, dict):
                raise ValueError("cross-architecture verdict cells are malformed")
            required.update(cells)
        stale = {a: not isinstance(shas.get(a), str) or len(shas[a]) != 64
                 or _served_sha(app, a) != shas[a] for a in sorted(required)}
        # Cells have no per-row bindings, so any source/target change invalidates the bundle.
        if not required or any(stale.values()):
            return {"available": False, "stale": stale,
                    "error": "cross-architecture verdicts do not bind the served schemas"}
        return {**payload, "available": True}
    except (OSError, ValueError) as e:
        return {"available": False, "error": _unavailable(e)}


def api_modifier_xarch_evidence(app, _q: str = "") -> dict:
    """The published modifier witness file (schemas/modifier_xarch_evidence.json), when a deployment
    ships one; the page then shows its unproven claims too. Without it, witnesses are checked live."""
    try:
        with open(os.path.join(app.schemas_dir, "modifier_xarch_evidence.json")) as f:
            payload = json.load(f)
        meta = payload.get("_meta") if isinstance(payload, dict) else None
        meta = meta if isinstance(meta, dict) else {}
        shas = meta.get("schema_sha256") if isinstance(meta.get("schema_sha256"), dict) else {}
        if not shas or any(_served_sha(app, a) != sha for a, sha in shas.items()):
            return {"available": False, "error": "the published modifier witnesses do not bind the served schemas"}
        label = meta.get("publication")
        label = label if isinstance(label, dict) else None
        counts = {
            field: (label or meta).get(field)
            for field in ("verified", "rejected", "inconclusive")
        }
        counts.update(claims=meta.get("claims"), failed=meta.get("failed"))
        return {
            **payload,
            "available": True,
            "incomplete": meta.get("status") == "incomplete",
            "publication": label,
            "counts": counts,
        }
    except (OSError, TypeError, ValueError) as e:
        return {"available": False, "error": _unavailable(e)}


class State:
    def __init__(self, app):
        self.attest = _EvidenceRegistry(app)
        self.legality = _EvidenceRegistry(app)
        self.artifact_stamp = LRU(1024)
        self.artifact_stamp_lock = threading.Lock()
        self.proof = LRU(PER_ARCH)
        self.proof_lock = threading.Lock()
        self.coverage_freshness = LRU(256)
        self.coverage_freshness_lock = threading.Lock()
        self.attest_schema_bad = LRU(PER_ARCH)
        self.vk_base_maps = LRU(PER_ARCH)
        self.vk_base_maps_lock = threading.Lock()
        self.ptx_presence = LRU(1)
        self.ptx_presence_lock = threading.Lock()
        self.ptx_corr: dict = {}
        self.ptx_corr_kick = threading.Event()
        self.xarch_adj = LRU(1)
        self.xarch_adj_lock = threading.Lock()
        self.file_sha = FileMemo(1024)
