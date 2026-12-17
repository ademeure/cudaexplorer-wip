"""Witnesses: real or searched encodings that exercise one variant (VIEWER plan P3): the per-arch
witness index (witnesses.json from viewer/build.py) and its live overlay, /api/variant_sample,
/api/witness search and certification, modifier witnesses, the sampleable list and certified
defaults. State lives on `app.witness`. Offline tools use tool_app, base_witness_ic, search,
oracle_batch, load_ctx, modifier_witness_one and pin_modifier_order (end of file).
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import io
import itertools
import json
import os
import re
import sys
import threading
import time

import schema_decode as SD
import witness_contract as WC
import witness_search as WS
from rsi_core.sass_text import squash_ws
from viewer.server import config as VC
from viewer.server import corpus as C, decode as DEC, disasm as D, evidence as EV
from viewer.server import memory as MEM, search as S
from viewer.server.cache import LRU, PER_ARCH, FileMemo
from viewer.server.http import _json_object, _qs, carry_context


# Witness files keep member-local corpus rows and bare row-cache ICs; missing indexes fall back to
# live scans.

# How long a witness index whose defaults the oracle could not re-check (no nvdisasm, a timeout, a
# spawn failure) is kept before a request reads the file and asks the oracle again. Before, such an
# index was kept for no request, so every request read the whole file again. The retry
# does not hang on the oracle's identity, because nvdisasm can run where its identity
# cannot be read.
_RECHECK_RETRY_S = 60.0


def _cached_witnesses(app, arch: str, key) -> "dict | None":
    """The witness index stored for `arch` under `key`, while it may still be served."""
    cached = app.witness.witnesses.get(arch)
    if cached is None or cached["key"] != key:
        return None
    retry_at = cached.get("retry_at")
    if retry_at is not None and time.monotonic() >= retry_at:
        return None
    return cached["vks"]


def _witness_file_key(path: str):
    try:
        st = os.stat(path)
        return (os.path.abspath(path), st.st_dev, st.st_ino, st.st_size,
                st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return None


def _nvdisasm_sha256() -> "str | None":
    """The sha256 of the nvdisasm this server certifies with, or None. It is read from the binary's
    bytes without running it (rsi_core.nvdisasm.binary_sha256), so a shared studio, which starts no
    nvdisasm, still serves the defaults this host's nvdisasm certified."""
    try:
        return D.nvd.binary_sha256()
    except (D.nvd.Unavailable, OSError):
        return None


def _defaults_this_oracle_agrees_with(app, arch: str, got: dict) -> "set | None":
    """The variant keys whose certified default this server's nvdisasm renders exactly as the
    file's certifying nvdisasm did (one batch), or None when it cannot answer. A certificate names
    the oracle that made it, so one made by another nvdisasm holds only where this one agrees."""
    items = [(vk, w["default"]) for vk, w in got.items()
             if isinstance(w, dict) and isinstance(w.get("default"), dict)
             and isinstance(w["default"].get("ic_hex"), str)]
    try:
        ics = [int(d["ic_hex"], 16) for _vk, d in items]
        texts = _witness_oracle_batch(app, ics, arch)
    except D.nvd.Unavailable:
        # a host with no nvdisasm, an offline download among them (its ./start runs under env -i, so the
        # exception's own advice to export NVDISASM would not reach it)
        print(f"Witness index: there is no nvdisasm here, so the {arch} defaults another nvdisasm "
              "certified are not shown", file=sys.stderr)
        return None
    except Exception as exc:  # the oracle failed: nothing can be re-certified
        print(f"Witness index: cannot re-check {arch} defaults with this nvdisasm: {exc}",
              file=sys.stderr)
        return None
    if len(texts) != len(items):
        return None
    return {vk for (vk, d), text in zip(items, texts)
            if text is not None and text == d.get("oracle_sass")}


# The most of a witness file read to find its `_meta`. The CUDA 13.5 witnesses of sm_75 and sm_80 hold
# over 1 MiB of `rerouted_retained_words` there.
_META_READ_CAP = 64 << 20


def _witness_declares_arch(path: str | None, arch: str) -> bool:
    """Bounded manifest check of an external witness file: `_meta` precedes `vks`, so decode only
    that, from a prefix that doubles from 1 MiB until `_meta` decodes (at most _META_READ_CAP)."""
    if not path or not os.path.isfile(path):
        return False
    try:
        with open(path, encoding="utf-8") as fh:
            prefix, want = "", 1 << 20
            while True:
                chunk = fh.read(want - len(prefix))
                prefix += chunk
                match = re.search(r'"_meta"\s*:\s*', prefix)
                if not match:
                    return False
                try:
                    meta, _end = json.JSONDecoder().raw_decode(prefix, match.end())
                    break
                except ValueError:          # `_meta` runs past the prefix: read more, or give up
                    if not chunk or want >= _META_READ_CAP:
                        return False
                    want *= 2
        return (isinstance(meta, dict)
                and str(meta.get("arch") or "").strip().lower() == arch)
    except (OSError, UnicodeError, ValueError, RecursionError):
        return False


def kernel_mapping_fingerprint(corpus) -> "list | None":
    """Historical global-corpus witness identity (records only, v1)."""
    if not corpus.ok:
        return None
    import hashlib
    m = corpus.meta or {}
    digest = hashlib.sha256()
    for rec in corpus.kernels:
        digest.update(json.dumps(rec, sort_keys=True,
                                 separators=(",", ":")).encode())
        digest.update(b"\n")
    return ["kernels-json-v1", m.get("corpus"), digest.hexdigest()]


def _legacy_core_fingerprint(corpus) -> "list | None":
    """Content identity of an unpacked v1 index: the flat index and SASS shards with logical path
    labels."""
    import hashlib
    try:
        paths = [("index.tsv", corpus.index_tsv)]
        shards = sorted({
            int(rec["shard"]) for rec in corpus.kernels if rec is not None
        })
        paths.extend((
            f"sass/{shard:02d}.txt",
            os.path.join(corpus.root, "sass", f"{shard:02d}.txt"),
        ) for shard in shards)
        digest = hashlib.sha256()
        for label, path in paths:
            digest.update(label.encode())
            digest.update(b"\0")
            digest.update(EV.sha256_file(path).encode())
            digest.update(b"\n")
        return ["legacy-search-core-v1", digest.hexdigest()]
    except (KeyError, OSError, TypeError, ValueError):
        return None


def corpus_fingerprint(corpus) -> "list | None":
    """Member-local kernel mapping plus search-content identity: records miss an in-place packed
    rebuild that changes SASS, so packed members add manifest hashes, legacy ones a content hash."""
    mapping = kernel_mapping_fingerprint(corpus)
    if mapping is None:
        return None
    core = None
    packed = getattr(corpus, "_packed", None)
    manifest = getattr(packed, "manifest", None)
    if getattr(corpus, "packed", False) and isinstance(manifest, dict):
        index_sha = manifest.get("index_sha256")
        sass_sha = manifest.get("logical_sass_sha256")
        if isinstance(index_sha, str) and isinstance(sass_sha, str):
            core = [
                "packed-search-core-v1",
                manifest.get("format"),
                manifest.get("version"),
                index_sha,
                sass_sha,
            ]
    if core is None:
        core = _legacy_core_fingerprint(corpus)
    if core is None:
        return None
    return ["corpus-witness-v2", mapping, core]


def witness_source(app, arch: str):
    """(path, global_offset, owning member) for one arch; grouped members need an arch suffix.
    VIEWER_WITNESSES_MAP and VIEWER_WITNESSES override.
    """
    arch = (arch or app.arch).strip().lower()
    explicit = app.cfg.witnesses_map.get(arch)
    if getattr(app.corpus.index, "gallery", False):
        # Existing certificates refer to a different corpus. Retain only
        # standalone encodings and never bind those kernel IDs to examples.
        path = explicit or app.cfg.witnesses
        return (path, 0, None) if path else None
    if app.cfg.witnesses and explicit is None:
        # Explicit pre-federation files use global ids; never block on the lazy corpus.
        if not app.corpus_ready():
            return (app.cfg.witnesses, 0, None)
        return (app.cfg.witnesses, 0, app.corpus.index if app.corpus.index.ok else None)
    if not app.corpus_ready():
        # A warming member is transient; id(member) invalidates the cache.
        return (explicit, 0, None) if explicit else None
    if not app.corpus.index.ok:
        return (explicit, 0, None) if explicit else None
    try:
        if isinstance(app.corpus.index, C.CorpusFederation):
            owner = app.corpus.index._arch_members.get(arch)
            if owner is None:
                return (explicit, 0, None) if explicit else None
            offset, member = owner
        else:
            member = app.corpus.index
            arches = C.CorpusFederation._arches(member)
            if arch not in arches:
                return (explicit, 0, None) if explicit else None
            offset = 0
        arches = C.CorpusFederation._arches(member)
        name = ("witnesses.json" if len(arches) == 1
                else f"witnesses.{arch}.json")
        path = explicit or os.path.join(member.root, name)
    except (AttributeError, KeyError, TypeError, ValueError):
        # Bad member arch metadata disables witnesses, not the request.
        return None
    return path, offset, member


def _witnesses(app, arch: str | None = None) -> dict:
    """The owning member's witness file by file identity, ids made global; a fingerprint mismatch
    drops only kernel-linked rows (row-cache encodings stay, re-routed live)."""
    arch = (arch or app.arch).strip().lower()
    source = witness_source(app, arch)
    if source is None:
        return {}
    path, offset, member = source
    legacy_override = bool(
        app.cfg.witnesses
        and os.path.abspath(path) == os.path.abspath(app.cfg.witnesses))
    # The certified defaults hold only for the checked binaries. The current binary's sha256 is read
    # from the file, never by running it, so a shared studio notices a replaced binary too. With no witness
    # file there are no defaults, and nothing is hashed.
    file_key = _witness_file_key(path)
    oracle = _nvdisasm_sha256() if file_key is not None else None
    lookup_key = (path, offset, id(member), getattr(member, "generation", None), file_key, oracle)
    cached = _cached_witnesses(app, arch, lookup_key)
    if cached is not None:
        return cached
    with app.witness.witnesses_lock:
        file_key = _witness_file_key(path)
        if file_key is not None and oracle is None:
            oracle = _nvdisasm_sha256()
        lookup_key = (path, offset, id(member),
                      getattr(member, "generation", None),
                      file_key, oracle)
        cached = _cached_witnesses(app, arch, lookup_key)
        if cached is not None:
            return cached
        vks: dict = {}
        status = "missing"
        failed = False      # an oracle that could not answer: this answer is kept _RECHECK_RETRY_S
        if file_key is not None:
            try:
                with open(path) as fh:
                    before = os.fstat(fh.fileno())
                    file_key = (
                        os.path.abspath(path), before.st_dev, before.st_ino,
                        before.st_size, before.st_mtime_ns, before.st_ctime_ns,
                    )
                    data = json.load(fh)
                    after = os.fstat(fh.fileno())
                if ((before.st_dev, before.st_ino, before.st_size,
                     before.st_mtime_ns, before.st_ctime_ns)
                        != (after.st_dev, after.st_ino, after.st_size,
                            after.st_mtime_ns, after.st_ctime_ns)):
                    raise ValueError("witness file changed while reading")
                meta = data.get("_meta") if isinstance(data, dict) else None
                meta_arch = (meta.get("arch", "").strip().lower()
                             if isinstance(meta, dict)
                             and isinstance(meta.get("arch"), str) else "")
                if meta_arch != arch:
                    raise ValueError(
                        f"witness metadata arch is {meta_arch or 'missing'}, "
                        f"expected {arch}")
                cert = (meta.get("witness_certification")
                        if isinstance(meta, dict) else None)
                schema_path = app.arch_paths.get(arch)
                certified_defaults = bool(
                    isinstance(cert, dict)
                    and cert.get("contract") == WC.FORMAT
                    and schema_path and os.path.isfile(schema_path)
                    and meta.get("schema_sha256") == EV.sha256_file(schema_path)
                )
                status = ("certified" if certified_defaults
                          else "stale-schema" if isinstance(cert, dict)
                          else "legacy-no-defaults")
                if isinstance(cert, dict) and not certified_defaults:
                    print(f"Witness index: suppressing certified defaults for "
                          f"{arch} (contract/schema identity mismatch)",
                          file=sys.stderr)
                got = data.get("vks") if isinstance(data, dict) else None
                # Generated examples are an independent channel. They never count
                # as evidence of an observed instruction or a corpus hit.
                secondary = None
                if certified_defaults and isinstance(got, dict) and meta.get("generator") == "schema-examples@1":
                    secondary = WC.generated_oracle(meta, got)
                    if secondary is None:
                        certified_defaults, status = False, "stale-schema"
                agreed = None
                if (certified_defaults and isinstance(got, dict)
                        and (oracle is None or oracle not in (meta.get("nvdisasm_sha256"), secondary))):
                    # A shared studio runs no nvdisasm, so it serves no default another nvdisasm
                    # certified; the row-cache and corpus witnesses stay. Status "off" lets the page
                    # say so as information (app/fields.js witnessChannelNotice).
                    if app.cfg.shared:
                        certified_defaults, status = False, "off"
                        print(f"Witness index: {arch} defaults were certified by another nvdisasm, "
                              "and this shared studio keeps nvdisasm off, so they are not shown",
                              file=sys.stderr)
                    else:
                        agreed = _defaults_this_oracle_agrees_with(app, arch, got)
                        if agreed is None:
                            certified_defaults, status, failed = False, "stale-nvdisasm", True
                        else:
                            print(f"Witness index: {arch} defaults were certified by another "
                                  f"nvdisasm; {len(agreed)} re-checked equal with this one",
                                  file=sys.stderr)
                if isinstance(got, dict):
                    for vk, witness in got.items():
                        if not isinstance(witness, dict):
                            continue
                        ent = {}
                        corpus = witness.get("corpus")
                        generated = witness.get("generated")
                        if secondary and isinstance(generated, list) and generated:
                            ent["generated"] = generated
                        rowcache = witness.get("rowcache")
                        default = witness.get("default")
                        if isinstance(rowcache, list) and rowcache:
                            ent["rowcache"] = rowcache
                        if (certified_defaults and isinstance(default, dict)
                                and (agreed is None or vk in agreed)
                                and default.get("contract") == WC.FORMAT
                                and default.get("vk") == vk
                                and isinstance(default.get("ic_hex"), str)
                                and default.get("schema_sass")
                                == default.get("oracle_sass")):
                            ent["default"] = default
                        if (member is not None
                                and isinstance(corpus, list) and corpus):
                            translated = []
                            for row in corpus:
                                if not isinstance(row, list) or len(row) < 3:
                                    continue
                                try:
                                    local_kid = int(row[0])
                                    rec = member.get(local_kid)
                                except (IndexError, TypeError, ValueError):
                                    continue
                                if (rec is None
                                        or (not legacy_override
                                            and rec.get("arch") != arch)):
                                    continue
                                translated.append(
                                    [offset + local_kid, *list(row[1:])])
                            if translated:
                                ent["corpus"] = translated
                        if ent:
                            vks[vk] = ent
                snap = meta.get("corpus_fingerprint")
                expected = (
                    kernel_mapping_fingerprint(member)
                    if legacy_override and member is not None
                    else corpus_fingerprint(member)
                    if member is not None else None
                )
                if expected is None or snap != expected:
                    n = sum(1 for w in vks.values()
                            if isinstance(w, dict) and w.get("corpus"))
                    for w in vks.values():
                        if isinstance(w, dict):
                            w.pop("corpus", None)
                    vks = {vk: w for vk, w in vks.items() if w}
                    if n:
                        print(f"Witness index: corpus index changed since the "
                              f"build — dropped kernel-linked witnesses for "
                              f"{n} vks (rowcache encodings kept); rerun "
                              f"serve.py --build-witnesses", file=sys.stderr)
                print(f"Witness index loaded: {len(vks)} variant keys "
                      f"({path}, {arch})", file=sys.stderr)
            except (OSError, UnicodeError, ValueError) as exc:
                print(f"WARNING: rejecting witness index {path}: {exc}",
                      file=sys.stderr)
                vks = {}
                status = "rejected"
        lookup_key = (path, offset, id(member),
                      getattr(member, "generation", None), file_key, oracle)
        # a recheck that failed (no nvdisasm, a timeout, a spawn failure) is served for
        # _RECHECK_RETRY_S, and the first request after that reads the file and asks the oracle
        # again. An answer equal to the one stored keeps the stored object, because the atlas
        # inputs are keyed on its identity and would otherwise be built again after every retry.
        prev = app.witness.witnesses.get(arch)
        if prev is not None and prev["key"] == lookup_key and prev["vks"] == vks:
            vks = prev["vks"]
        app.witness.witnesses[arch] = {
            "key": lookup_key, "vks": vks, "status": status,
            "retry_at": time.monotonic() + _RECHECK_RETRY_S if failed else None}
    return vks


def _witness_sample(app, vk: str, cov_total, arch: str | None = None,
                    schema: dict | None = None) -> "dict | None":
    """O(1) sample from the index, every candidate re-routed live; None means scan."""
    arch = (arch or app.arch).strip().lower()
    if schema is None:
        try:
            ctx = app.arch_ctx(arch)
        except KeyError:
            return None
        schema = ctx["schema"] if ctx else app.schema
    wit = _witnesses(app, arch).get(vk)
    if not isinstance(wit, dict):
        return None
    return _serve_witness_entry(app, wit, vk, cov_total, arch, schema,
                                corpus_source="witness_index",
                                rowcache_source="witness_rowcache",
                                any_arch=bool(app.cfg.witnesses))


def _serve_witness_entry(app, wit: dict, vk: str, cov_total, arch: str,
                         schema: dict, *, corpus_source: str,
                         rowcache_source: str = "witness_rowcache",
                         any_arch: bool = False) -> "dict | None":
    """Serve one witness entry ({corpus, rowcache}) with the live re-route guard; file index and
    overlay share it."""
    import random
    candidates: list = []
    corpus_rows = wit.get("corpus")
    if not isinstance(corpus_rows, list):
        corpus_rows = []
    for e in corpus_rows:
        try:
            kid = int(e[0])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        rec = app.corpus.index.get(kid) if app.corpus.index.ok else None
        if (rec is None
                or (not any_arch and rec.get("arch") != arch)):
            continue
        candidates.append((e, rec))
    random.shuffle(candidates)
    for e, rec in candidates[:6]:
        try:
            icval = int(str(e[2]), 16) & ((1 << 128) - 1)
            addr = int(e[1])
            if SD.find_variant_key(schema, icval) != vk:
                continue
            return {
                "ok": True, "found": True, "vk": vk,
                "arch": arch,
                "ic_hex": f"0x{icval:032x}",
                "addr": addr,
                "n_hits_in_kernel": None,
                "coverage_total": cov_total,
                "source": corpus_source,
                "kernel": C.kernel_ref(app, int(e[0]), rec),
            }
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    rowcache_rows = wit.get("rowcache")
    rows = list(rowcache_rows) if isinstance(rowcache_rows, list) else []
    random.shuffle(rows)
    for hx in rows[:6]:
        try:
            icval = int(str(hx), 16) & ((1 << 128) - 1)
            if SD.find_variant_key(schema, icval) != vk:
                continue
            return {
                "ok": True, "found": True, "vk": vk,
                "arch": arch,
                "ic_hex": f"0x{icval:032x}",
                "addr": None,
                "n_hits_in_kernel": None,
                "coverage_total": cov_total,
                "source": rowcache_source,
                "kernel": None,
            }
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return None


_WITNESS_RUNTIME_MAX = 4096

_WITNESS_RUNTIME_ROWS = 8

_SAMPLE_NEG_MAX = 8192


def _witness_runtime_add(app, arch: str, vk: str, *, corpus_rows=None) -> None:
    with app.witness.runtime.lock:
        per = app.witness.runtime.get(arch)
        if per is None:
            per = app.witness.runtime[arch] = LRU(_WITNESS_RUNTIME_MAX)
        ent = per.setdefault(vk, {})
        if corpus_rows:
            rows = ent.setdefault("corpus", [])
            seen = {(r[0], r[1]) for r in rows}
            for row in corpus_rows:
                if len(rows) >= _WITNESS_RUNTIME_ROWS:
                    break
                if (row[0], row[1]) not in seen:
                    rows.append(list(row))
                    seen.add((row[0], row[1]))
        per.move_to_end(vk)
        per.trim()


def _witness_runtime_get(app, arch: str, vk: str) -> "dict | None":
    with app.witness.runtime.lock:
        per = app.witness.runtime.get(arch)
        ent = per.get(vk) if per else None
        if ent is None:
            return None
        per.move_to_end(vk)
        return {k: list(v) for k, v in ent.items()}


def _runtime_witness_sample(app, vk: str, cov_total, arch: str,
                            schema: dict) -> "dict | None":
    ent = _witness_runtime_get(app, arch, vk)
    if not ent:
        return None
    hit = _serve_witness_entry(app, ent, vk, cov_total, arch, schema,
                               corpus_source="scan_cache")
    if hit is not None:
        hit["provenance"] = "runtime_overlay"
    return hit


def _sample_neg_get(app, arch: str, vk: str) -> float:
    """Seconds until a retry is allowed (0 = no fresh negative result)."""
    if app.cfg.sample_neg_ttl <= 0:
        return 0.0
    now = time.time()
    with app.witness.sample_neg.lock:
        until = app.witness.sample_neg.get((arch, vk))
        if until is None:
            return 0.0
        if until <= now:
            del app.witness.sample_neg[(arch, vk)]
            return 0.0
        return until - now


def _sample_neg_set(app, arch: str, vk: str) -> None:
    if app.cfg.sample_neg_ttl <= 0:
        return
    app.witness.sample_neg.put((arch, vk), time.time() + app.cfg.sample_neg_ttl)


def witness_subseed(seed: int, *parts) -> int:
    """hashlib, not the salted builtin hash()."""
    import hashlib
    text = "\x00".join([str(seed), *map(str, parts)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def api_variant_sample(app, query_string: str) -> dict:
    """Find an observed encoding, or explicitly request a generated illustration.

    The default lookup always uses the original corpus or compiled gallery.
    """
    qs = _qs(query_string)
    vk = (qs.get("vk", [""])[0]).strip()
    if not vk:
        return {"ok": False, "error": "missing variant key (vk=)"}
    if len(vk) > 256:
        return {"ok": False, "error": "vk too long"}
    source = qs.get("source", ["observed"])[0]
    if source not in ("observed", "generated"):
        return {"ok": False, "error": "source must be observed or generated"}
    embedded = getattr(app.corpus.index, "gallery", False)
    if source == "observed" and not embedded and not app.corpus_ready():
        return {"ok": True, "found": False,
                "reason": "corpus index is still loading after a server "
                          "restart — try again in a few minutes"}
    arch = (qs.get("arch", [app.arch])[0] or app.arch).strip().lower()
    ctx, error = app.req_ctx(arch)
    if error:
        return error
    schema = ctx["schema"] if ctx else app.schema
    if source == "generated":
        # Check routing with the active schema exactly as for the observed
        # one-word index. Never fall through to the other sample source.
        if vk not in (schema.get("variants") or {}):
            return {"ok": False, "error": f"unknown variant key for {arch}"}
        words = _witnesses(app, arch).get(vk, {}).get("generated", ())
        hit = _serve_witness_entry(app, {"rowcache": words}, vk, None, arch, schema,
                                   corpus_source="unused", rowcache_source="schema_generated")
        return hit or {"ok": True, "found": False, "arch": arch, "vk": vk, "source": "schema_generated",
                       "reason": "no generated encoding for this variant"}
    if not app.corpus.index.ok:
        return {"ok": False, "error": getattr(app.corpus.index, "error", None)
                or "corpus index not built"}
    if C._corpus_owner(app, app.corpus.index, arch) is None:
        deg = (getattr(app.corpus.index, "member_error_arches", None) or {}).get(arch)
        return {"ok": False,
                "error": (f"corpus member for {arch} is unavailable ({deg}) "
                          f"— retrying in the background" if deg else
                          f"corpus search is unavailable for {arch}")}
    base_name = S._vk_base_name(app, vk, schema)
    if not base_name:
        return {"ok": False, "error": f"cannot derive mnemonic from vk '{vk}'"}
    # A zero from the historical coverage audit says nothing about the
    # separate set of examples. The schema still determines which keys exist.
    if embedded and vk not in (schema.get("variants") or {}):
        return {"ok": False, "error": f"unknown variant key for {arch}"}
    cov = None if embedded else EV._load_coverage_by_variant(app, arch).get(vk)
    cov_total = cov.get("total") if isinstance(cov, dict) else None
    # The witness index precedes the coverage veto so rare committed rows stay reachable.
    t_req = time.time()
    hit = _witness_sample(app, vk, cov_total, arch, schema)
    if hit is None:
        hit = _runtime_witness_sample(app, vk, cov_total, arch, schema)
    if hit is not None:
        hit["elapsed_ms"] = round((time.time() - t_req) * 1000, 1)
        return hit
    if cov_total == 0:
        return {"ok": True, "found": False, "vk": vk, "arch": arch,
                "reason": "variant has no rows in the corpus coverage tally",
                "coverage_total": 0}
    if not embedded and cov is None and EV._load_coverage_by_variant(app, arch):
        # Complete coverage omits this vk: reject the deep link without a scan.
        return {"ok": True, "found": False, "vk": vk, "arch": arch,
                "reason": "unknown variant key for this architecture "
                          "(variant keys differ across SMs) — nothing to "
                          "sample",
                "coverage_total": None}
    retry_in = _sample_neg_get(app, arch, vk)
    if retry_in > 0:
        return {"ok": True, "found": False, "vk": vk, "arch": arch,
                "reason": "a recent bounded scan found no corpus instruction "
                          "routing to this variant; retry later",
                "coverage_total": cov_total,
                "retry_after_s": round(retry_in, 1),
                "source": "scan_negative_cache"}
    # A fresh sample disassembles corpus cubins, which a shared studio keeps off; what is kept above stays.
    if app.cfg.shared:
        return D.off(D.NVDISASM_OFF)
    # Charge one slot for each cold cubin or example read.
    MAX_CUBINS = 16
    CUBIN_BUDGET = app.cfg.sample_cubin_budget
    DEADLINE_S = app.cfg.sample_deadline_s
    MAX_RG_LINES = 200_000
    t_start = time.time()
    budget = {"left": CUBIN_BUDGET}

    def _scan(kids: list[int]) -> dict | None:
        import random
        for kid in kids:
            if budget["left"] <= 0 or (time.time() - t_start) > DEADLINE_S:
                break
            rec = app.corpus.index.get(kid)
            if rec is None or rec.get("arch") != arch:
                continue
            fn = rec.get("function", "")
            cubin = rec.get("cubin", "")
            if not (fn and cubin):
                continue
            resolved = None
            if not embedded:
                with contextlib.suppress(OSError, RuntimeError, ValueError):
                    resolved = D._resolve_cubin(app, cubin)
            if resolved:
                fkey = (os.path.abspath(resolved), fn)
                is_cold = (fkey not in app.disasm.func
                           and fkey not in app.disasm.func_neg)
            else:
                is_cold = True
            if is_cold:
                if budget["left"] <= 0:
                    break
                budget["left"] -= 1
            try:
                fmap = D._disasm_function(app, cubin, fn)
            except C.InvalidGallery:
                raise
            except Exception:  # pragma: no cover - the helper is defensive
                fmap = None
            if not (fmap and fmap.get("ic")):
                continue
            if (time.time() - t_start) > DEADLINE_S:
                break
            items = []
            for addr, ic_hex in fmap["ic"].items():
                try:
                    items.append((addr, ic_hex, int(ic_hex, 16)))
                except (TypeError, ValueError):
                    continue
            routed = SD.find_variant_keys(schema, [it[2] for it in items])
            hits = [(addr, ic_hex)
                    for (addr, ic_hex, _), k in zip(items, routed) if k == vk]
            if hits:
                addr, ic_hex = random.choice(hits)
                # Editor words serialize the IC as 16 little-endian bytes.
                icval = int(ic_hex, 16) & ((1 << 128) - 1)
                return {
                    "kid": kid,
                    "rec": rec,
                    "addr": addr,
                    "ic_hex": f"0x{icval:032x}",
                    "n_hits_in_kernel": len(hits),
                }
        return None

    # One flight per (arch, vk).
    flight_key = (arch, vk)
    with app.witness.sample_flights_lock:
        flight = app.witness.sample_flights.get(flight_key)
        leader = flight is None
        if leader:
            flight = app.witness.sample_flights[flight_key] = threading.Event()
    if not leader:
        flight.wait(timeout=DEADLINE_S + 65)
        outcome = getattr(flight, "outcome", None)
        if outcome == "found":
            hit = _runtime_witness_sample(app, vk, cov_total, arch, schema)
            if hit is not None:
                hit["elapsed_ms"] = round((time.time() - t_req) * 1000, 1)
                return hit
        if outcome == "miss":
            retry_in = _sample_neg_get(app, arch, vk)
            out = {"ok": True, "found": False, "vk": vk,
                   "base_name": base_name, "arch": arch,
                   "reason": "a concurrent scan for this variant found "
                             "nothing within its budget",
                   "coverage_total": cov_total,
                   "source": "scan_negative_cache"}
            if retry_in > 0:
                out["retry_after_s"] = round(retry_in, 1)
            return out
        return {"ok": False, "error": "server busy — retry", "_status": 503}
    try:
        if not app.heavy.acquire(timeout=20):
            return {"ok": False, "error": "server busy — retry",
                    "_status": 503}
        try:
            if not embedded:
                rootres = app.cubin_root()
                if not rootres["usable"]:
                    return {"ok": False,
                            "error": (rootres["detail"] if app.cfg.public else
                                      f"corpus cubin root unavailable ({rootres['detail']}) — set VIEWER_CORPUS_ROOT"),
                            "_status": 503}
            candidates = S._index_candidate_kids(app,
                base_name, MAX_CUBINS, arch, MAX_RG_LINES)
            found = _scan(candidates) if candidates is not None else None
        except C.InvalidGallery as exc:
            return {"ok": False, "error": str(exc), "_status": 503}
        finally:
            app.heavy.release()
        if candidates is None:
            # Outages are not negative evidence; never cached.
            return {"ok": False,
                    "error": "corpus search backend unavailable — retry",
                    "_status": 503}
        if found is None:
            _sample_neg_set(app, arch, vk)
            flight.outcome = "miss"
            return {"ok": True, "found": False, "vk": vk,
                    "base_name": base_name, "arch": arch,
                    "reason": "no corpus instruction routing to this variant "
                              "was found within the scan budget",
                    "coverage_total": cov_total,
                    "elapsed_ms": round((time.time() - t_req) * 1000, 1)}
        rec = found["rec"]
        kid = found["kid"]
        _witness_runtime_add(app,
            arch, vk, corpus_rows=[[kid, found["addr"], found["ic_hex"]]])
        flight.outcome = "found"
        return {
            "ok": True,
            "found": True,
            "arch": arch,
            "vk": vk,
            "base_name": base_name,
            "ic_hex": found["ic_hex"],
            "addr": found["addr"],
            "n_hits_in_kernel": found["n_hits_in_kernel"],
            "coverage_total": cov_total,
            "source": "live_scan",
            "elapsed_ms": round((time.time() - t_req) * 1000, 1),
            "kernel": C.kernel_ref(app, kid, rec),
        }
    finally:
        with app.witness.sample_flights_lock:
            if app.witness.sample_flights.get(flight_key) is flight:
                del app.witness.sample_flights[flight_key]
        flight.set()


def _schema_key(app, schema: dict):
    """Cache key: the schema's on-disk identity (a released dict's id can be reused after a hot
    reload)."""
    if schema is app.schema:
        return "primary"
    with app.siblings_lock:
        for c in app.siblings.values():
            if c is not None and c.get("schema") is schema:
                return c["identity"]
    # A reused id must never answer for another schema.
    return ("orphan", id(schema), next(app.witness.orphan_seq))


def _route_parts(v: dict) -> list:
    """Return the variant's authoritative routing constraints."""
    return v.get("opcode_parts") or ([v["opcode"]] if v.get("opcode") else [])


def base_witness_ic(v: dict) -> int:
    """The client-side seeding witness (witness_contract.build_witness_ic)."""
    return WC.build_witness_ic(v)


def _witness_oracle_batch(app, ics: list[int], arch: str) -> list[str | None]:
    """nvdisasm's answers for default certification; failures raise, a rejection is None."""
    return D.word_texts(ics, VC.nvdisasm_arch(arch)) if ics else []


def certify_witness_candidates(app, schema: dict, arch: str, vk: str,
                                candidates: list[dict]) -> tuple[dict | None,
                                                                 list[dict]]:
    """Certify and clean-rank candidates under the exact live schema."""
    variant = (schema.get("variants") or {}).get(vk)
    if not isinstance(variant, dict):
        return None, []
    by_ic: dict[int, dict] = {}
    for order, row in enumerate(candidates):
        try:
            ic = int(row["ic"]) & ((1 << 128) - 1)
        except (KeyError, TypeError, ValueError):
            continue
        candidate = {
            "ic": ic,
            "source": str(row.get("source") or "schema-search"),
            "priority": int(row.get("priority", 100)),
            "order": int(row.get("order", order)),
        }
        old = by_ic.get(ic)
        if old is None or (candidate["priority"], candidate["order"]) < (
                old["priority"], old["order"]):
            by_ic[ic] = candidate
    ordered = sorted(by_ic.values(), key=lambda row: (
        row["priority"], row["order"], row["ic"]))
    if not ordered:
        return None, []
    ics = [row["ic"] for row in ordered]
    routed = SD.find_variant_keys(schema, ics)
    oracle = _witness_oracle_batch(app, ics, arch)
    if len(routed) != len(ics) or len(oracle) != len(ics):
        raise RuntimeError("witness certifier returned the wrong row count")
    receipts = []
    for row, landed, gold in zip(ordered, routed, oracle):
        ours = None
        if landed == vk:
            try:
                ours = SD.decode_ic(variant, row["ic"])
            except Exception:
                pass
        receipts.append(WC.certify_candidate(
            variant_key=vk, variant=variant, ic=row["ic"],
            routed_key=landed, schema_sass=ours, oracle_sass=gold,
            source=row["source"], source_priority=row["priority"],
            source_order=row["order"],
        ))
    return WC.select_best(receipts), receipts


def api_witness(app, body: bytes) -> dict:
    """POST {vk, arch?} -> a seeding encoding verified to route to vk; a miss is budget exhaustion,
    never proof, and an oracle failure is reported, not published."""
    req, error = _json_object(body)
    if error:
        return error
    vk = str(req.get("vk") or "")
    ctx, error = app.req_ctx(req.get("arch"))
    if error:
        return error
    schema = ctx["schema"] if ctx else app.schema
    asm = ctx["asm"] if ctx else app.asm
    v = (schema.get("variants") or {}).get(vk)
    if not v:
        return {"ok": False, "error": f"unknown variant {vk!r}"}
    # A shared studio certifies no new witness, so this cache stays empty there, and the key's nvdisasm
    # identity is not asked for.
    if not app.cfg.shared:
        ck = (_schema_key(app, schema), vk, D._nvdisasm_tag())   # certified by this nvdisasm
        hit = app.witness.variant_witness.get(ck)
        if hit is not None:
            return dict(hit)
    try:
        requested_arch = str(req.get("arch") or app.arch).strip().lower()
        arch = ctx.get("arch", requested_arch) if ctx else app.arch
        if app.cfg.shared:
            return _shared_witness(app, arch, vk)
        return _api_witness_search(app, schema, asm, arch, vk, v, ck)
    except Exception as e:  # A raised handler drops the connection.
        return {"ok": False, "error": f"witness fail: {type(e).__name__}: {e}"}


def _shared_witness(app, arch, vk) -> dict:
    """A shared studio's /api/witness: certifying a new example runs nvdisasm, which it keeps off, so it
    serves only the default the published witness index certified for this schema, else the sentence."""
    entry = _witnesses(app, arch).get(vk)
    default = entry.get("default") if isinstance(entry, dict) else None
    if not isinstance(default, dict):
        return D.off(D.NVDISASM_OFF)
    return {"ok": True, "matched": True, "vk": vk,
            **{k: default.get(k) for k in ("ic_hex", "landed_vk", "schema_sass", "oracle_sass",
                                           "quality", "contract")},
            "source": "certified-artifact"}


def _api_witness_search(app, schema, asm, arch, vk, v, ck) -> dict:
    base = base_witness_ic(v)
    candidates: list[dict] = []

    def add(ic, source, priority):
        try:
            candidates.append({"ic": int(ic), "source": source,
                               "priority": priority})
        except (TypeError, ValueError):
            pass

    artifact_entry = _witnesses(app, arch).get(vk)
    artifact_default = (artifact_entry.get("default")
                        if isinstance(artifact_entry, dict) else None)
    if isinstance(artifact_default, dict):
        try:
            add(int(str(artifact_default["ic_hex"]), 16),
                "certified-artifact", 0)
        except (KeyError, TypeError, ValueError):
            pass

    keys = tuple(k for k in dict.fromkeys((vk, v.get("source_key"))) if k)
    for key in keys:
        try:
            hit = _witness_sample(app, key, None, arch, schema)
            if hit:
                add(int(hit["ic_hex"], 0), hit.get("source") or "corpus", 10)
        except (KeyError, TypeError, ValueError):
            pass
    if schema is app.schema:
        # Primary sample keys may collide with sibling keys.
        for key in keys:
            raw = (DEC._flag_samples(app).get(key) or {}).get("sample_ic")
            try:
                if raw:
                    add(int(str(raw), 0), "samples.json", 20)
            except (TypeError, ValueError):
                pass
    sample = (v.get("sample_disasm") or "").strip()
    if sample:
        try:
            with app.asm_lock, contextlib.redirect_stdout(io.StringIO()):
                add(int(asm.assemble(sample)["ic"]), "assembled-sample", 30)
        except Exception:
            pass
    add(base, "schema-default", 40)
    # Where none of those lands, a bounded deterministic search of the schema proposes more words;
    # nvdisasm certifies them like the rest.
    seed_ics = [row["ic"] for row in candidates]
    search = WS.search_witness_candidates(schema, vk, seeds=seed_ics)
    known = {row["ic"] for row in candidates}
    for ic in search.witnesses:
        if ic not in known:
            add(ic, "schema-search", 50)
    try:
        selected, receipts = certify_witness_candidates(app,
            schema, arch, vk, candidates)
    except Exception as exc:
        return {"ok": False,
                "error": f"witness oracle unavailable: {type(exc).__name__}: {exc}"}
    rejected: dict[str, int] = {}
    for row in receipts:
        if row.get("certified") is not True:
            reason = str(row.get("reason") or "unknown")
            rejected[reason] = rejected.get(reason, 0) + 1
    res = {
        "ok": True, "matched": selected is not None, "vk": vk,
        "search": {"status": search.status, "probes": search.probes,
                   "budget": search.budget,
                   "route_matches": len(search.witnesses),
                   "certified": sum(row.get("certified") is True
                                    for row in receipts),
                   "rejected": rejected},
    }
    if selected is not None:
        selected = WC.public_receipt(selected)
        res.update({
            "ic_hex": selected["ic_hex"],
            "landed_vk": selected["landed_vk"],
            "schema_sass": selected["schema_sass"],
            "oracle_sass": selected["oracle_sass"],
            "source": selected["source"],
            "quality": selected["quality"],
            "contract": selected["contract"],
        })
        if ck[-1] is not None:
            app.witness.variant_witness[ck] = dict(res)
    return res


def _sass_head(text: str | None) -> str:
    """The upper-cased head token of one SASS line, guard predicate stripped ("" for none)."""
    body = re.sub(r"^@!?U?P(?:T|\d+)\s+", "", (text or "").strip(), flags=re.I)
    return body.split(None, 1)[0].upper() if body else ""


def sass_mnemonic(text: str | None) -> str:
    """The bare opcode mnemonic of one SASS line (predicate stripped)."""
    return _sass_head(text).split(".")[0]


def sass_has_head_token(text: str | None, token: str) -> bool:
    """True when `token` is a contiguous modifier chain in the SASS head."""
    parts = _sass_head(text).split(".")[1:]
    needle = str(token or "").upper().split(".")
    return bool(needle) and any(parts[i:i + len(needle)] == needle for i in range(len(parts) - len(needle) + 1))


def _modifier_source_ic(app, schema: dict, asm, source: dict,
                        base_ic: int | None = None) -> tuple[int, dict] | None:
    """One schema-declared modifier value as an exact routed IC, by dictionary key (SYNTH aliases
    expose only source_key); `base_ic` starts from a known-good encoding (_witness_seeds)."""
    key = str(source.get("schema_key") or "")
    v = (schema.get("variants") or {}).get(key)
    if not isinstance(v, dict):
        return None
    kind = source.get("kind")
    if kind == "group":
        try:
            index = int(source.get("group_index"))
            raw = int(source.get("value"))
            group = (v.get("modifier_groups") or [])[index]
        except (IndexError, TypeError, ValueError):
            return None
        values = group.get("values") or {}
        if str(raw) not in values and raw not in values:
            return None
        ic = base_ic if base_ic is not None else base_witness_ic(v)
        wins = (group.get("bits")
                or ([[group["start"], group["len"]]]
                    if "start" in group and "len" in group else []))
        if not wins:
            return None
        shift = 0
        for start, length in wins:
            ic = DEC._set_field(ic, int(start), int(length),
                            (raw >> shift) & ((1 << int(length)) - 1))
            shift += int(length)
        for rec in _route_parts(v):
            if "value" in rec:
                ic = DEC._set_field(ic, rec["start"], rec["len"], rec["value"])
    elif kind == "constant":
        token = str(source.get("token") or "")
        if token not in {str(value) for value in
                         (v.get("constant_modifiers") or [])}:
            return None
        ic = base_ic if base_ic is not None else base_witness_ic(v)
    elif kind == "flag":
        try:
            bit = int(source.get("bit"))
        except (TypeError, ValueError):
            return None
        if not any(isinstance(f, dict) and f.get("bit") == bit
                   for f in (v.get("flags") or [])):
            return None
        seed = DEC._flag_witness(app, schema, asm, key, v, bit)
        if seed is None:
            return None
        ic = seed | (1 << bit)
    else:
        return None
    try:
        if SD.find_variant_key(schema, ic) != key:
            return None
    except Exception:
        return None
    return ic, v


def _expand_group_sources(schema: dict, sources: list, *,
                          per_source: int = 4, cap: int = 512) -> list:
    """Re-expand group sources to equal-string sibling keys (one string, several keys, some legal):
    the client's key first, then up to per_source-1 siblings."""
    out: list = []
    for source in sources:
        if len(out) >= cap:
            break
        out.append(source)
        if not isinstance(source, dict) or source.get("kind") != "group":
            continue
        try:
            v = (schema.get("variants") or {})[
                str(source.get("schema_key") or "")]
            group = (v.get("modifier_groups") or [])[
                int(source.get("group_index"))]
            values = group.get("values") or {}
            raw = int(source.get("value"))
            want = values.get(str(raw), values.get(raw))
        except (IndexError, KeyError, TypeError, ValueError):
            continue
        if want is None:
            continue
        added = 0
        for k in sorted(values, key=lambda kk: int(kk)):
            if added >= per_source - 1 or len(out) >= cap:
                break
            if int(k) == raw or values[k] != want:
                continue
            out.append({**source, "value": int(k)})
            added += 1
    return out


def _witness_seeds(app, arch: str, key: str) -> list[int]:
    """Up to four known-good encodings of variant `key`: its certified default, then its generated
    examples, from the arch's witness file, which _witnesses serves only while it binds the arch's
    schema."""
    ent = _witnesses(app, arch).get(key) or {}
    default = ent.get("default")
    words = [default.get("ic_hex")] if isinstance(default, dict) and default.get("certified") else []
    seeds: list[int] = []
    for word in words + list(ent.get("generated") or ()):
        try:
            ic = int(str(word), 16)
        except (TypeError, ValueError):
            continue
        if ic not in seeds:
            seeds.append(ic)
    return seeds[:4]


def _modifier_witness_one(app, claim: dict) -> dict:
    arch = str(claim.get("arch") or "").strip().lower()
    token = str(claim.get("token") or "").strip()
    op = str(claim.get("op") or "").strip()
    absent = [str(a).strip().lower() for a in (claim.get("absent_archs") or [])]
    sources = claim.get("sources")
    base = {"arch": arch, "token": token, "op": op}
    if (not arch or not token or not op or not isinstance(sources, list)
            or len(sources) > 256 or len(absent) > 16):
        return {**base, "status": "inconclusive", "error": "bad modifier claim"}
    try:
        ctx = app.arch_ctx(arch)
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        return {**base, "status": "inconclusive",
                "error": f"arch context unavailable ({type(exc).__name__})"}
    schema = ctx["schema"] if ctx else app.schema
    asm = ctx["asm"] if ctx else app.asm
    sources = _expand_group_sources(schema, sources)
    reasons: list[str] = []
    diagnostic: dict = {}
    # Each source starts from its variant's known-good encodings, then from the schema's base word.
    attempts: list[tuple[dict, int | None]] = []
    for source in sources:
        if isinstance(source, dict):
            seeds = _witness_seeds(app, arch, str(source.get("schema_key") or ""))
            attempts += [(source, ic) for ic in seeds] + [(source, None)]
    for source, seed in attempts:
        built = _modifier_source_ic(app, schema, asm, source, base_ic=seed)
        if built is None:
            reasons.append("source does not route to its declaring variant")
            continue
        ic, v = built
        try:
            ours = SD.decode_ic(v, ic)
        except Exception as exc:
            reasons.append(f"schema decode failed: {type(exc).__name__}")
            continue
        owner_oracle = D._cross_disasm_one(app, ic, VC.nvdisasm_arch(arch))
        if "error" in owner_oracle:
            # No nvdisasm here: no source can be checked, and an unchecked claim is not a rejected one.
            return {**base, "status": "inconclusive", "off": True,
                    "error": "nvdisasm is not available on this server, so the claim was not checked"}
        oracle_sass = owner_oracle.get("sass")
        if oracle_sass and sass_mnemonic(oracle_sass) != op.split(".")[0].upper():
            reasons.append("owning-SM oracle prints another mnemonic")
            continue
        if not oracle_sass:
            reasons.append("owning-SM oracle rejects bits")
            diagnostic = {"ic_hex": f"{ic:032x}",
                          "vk": source.get("variant"),
                          "schema_sass": ours, "oracle_sass": None}
            continue
        if squash_ws(ours) != squash_ws(oracle_sass):
            reasons.append("schema decode disagrees with owning-SM oracle")
            diagnostic = {"ic_hex": f"{ic:032x}",
                          "vk": source.get("variant"),
                          "schema_sass": ours, "oracle_sass": oracle_sass}
            continue
        if not sass_has_head_token(oracle_sass, token):
            reasons.append("owning-SM oracle output lacks token")
            diagnostic = {"ic_hex": f"{ic:032x}",
                          "vk": source.get("variant"),
                          "schema_sass": ours, "oracle_sass": oracle_sass}
            continue
        absent_rows = []
        contradicted = False
        operational = False
        for other in absent:
            if other == arch or other not in app.known_archs():
                operational = True
                reasons.append(f"invalid absent architecture {other!r}")
                break
            verdict = D._cross_disasm_one(app, ic, VC.nvdisasm_arch(other))
            row = {"arch": other, **verdict}
            absent_rows.append(row)
            if "error" in verdict:
                operational = True
                reasons.append(f"{other} oracle unavailable")
                break
            other_sass = verdict.get("sass")
            if (other_sass and
                    squash_ws(other_sass) == squash_ws(oracle_sass)):
                contradicted = True
                reasons.append(f"{other} decodes the same bits identically")
                diagnostic = {"ic_hex": f"{ic:032x}",
                              "vk": source.get("variant"),
                              "schema_sass": ours, "oracle_sass": oracle_sass,
                              "absent": absent_rows}
                break
            if other_sass and sass_has_head_token(other_sass, token):
                if (app.cfg.op_identity_probe
                        and sass_mnemonic(other_sass)
                        != sass_mnemonic(oracle_sass)):
                    row["renders_as"] = sass_mnemonic(other_sass)
                    continue
                contradicted = True
                reasons.append(f"{other} still decodes the claimed-absent token")
                diagnostic = {"ic_hex": f"{ic:032x}",
                              "vk": source.get("variant"),
                              "schema_sass": ours, "oracle_sass": oracle_sass,
                              "absent": absent_rows}
                break
        if operational or contradicted:
            continue
        public_vk = str(source.get("variant") or source.get("schema_key") or "")
        return {
            **base, "status": "verified", "ic_hex": f"{ic:032x}",
            "vk": public_vk, "schema_key": source.get("schema_key"),
            "source": source,
            "schema_sass": ours, "oracle_sass": oracle_sass,
            "absent": absent_rows,
        }
    # Unwitnessed claims stay diagnostic and cannot publish.
    return {**base, "status": "rejected" if diagnostic else "inconclusive",
            **diagnostic,
            "error": "; ".join(dict.fromkeys(reasons))[:1024]
                     or "no usable schema source"}




def _modifier_xarch_index(app) -> dict:
    """The verified claims of the published modifier witness file, by (arch, op, token); an unreadable
    file is not cached."""
    def load(path):
        with open(path) as stream:
            payload = json.load(stream)
        rows = payload.get("claims") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise ValueError("no claims list")
        meta = payload.get("_meta") if isinstance(payload.get("_meta"), dict) else {}
        shas = meta.get("schema_sha256") if isinstance(meta.get("schema_sha256"), dict) else {}
        index: dict = {"schema_sha256": shas}
        for row in rows:
            if not isinstance(row, dict) or row.get("status") != "verified":
                continue
            key = (
                str(row.get("arch") or "").lower(),
                str(row.get("op") or ""),
                str(row.get("token") or ""),
            )
            index.setdefault(key, []).append(row)
        return index
    with app.witness.modifier_xarch_lock:
        try:
            return app.witness.modifier_xarch.get(os.path.join(app.schemas_dir, "modifier_xarch_evidence.json"), load) or {}
        except (OSError, ValueError):
            return {}


def _published_modifier_witness(app, claim: dict) -> dict | None:
    arch = str(claim.get("arch") or "").strip().lower()
    op = str(claim.get("op") or "").strip()
    token = str(claim.get("token") or "").strip()
    absent = {
        str(value).strip().lower()
        for value in (claim.get("absent_archs") or [])
    }
    index = _modifier_xarch_index(app)
    # The file's claims hold for the schemas it was published with: every arch the claim names must
    # still be served with those bytes.
    shas = index.get("schema_sha256") or {}
    if any(EV._served_sha(app, a) != shas.get(a) for a in absent | {arch}):
        return None
    for row in index.get((arch, op, token), ()):
        if absent <= set(row.get("absent_archs") or ()):
            return dict(row)
    return None


def api_modifier_witness(app, body: bytes) -> dict:
    """Certify vocabulary differences with cross-SM oracle witnesses: our decode equals nvdisasm on
    the owning SM, carries the token, and the same bits lose it on every arch claimed absent."""
    req, error = _json_object(body)
    if error:
        return error
    claims = req.get("claims")
    if not isinstance(claims, list) or len(claims) > 256:
        return {"ok": False,
                "error": "claims must be a list of at most 256 entries"}
    def check(claim):
        if not isinstance(claim, dict):
            return {"status": "inconclusive", "error": "bad claim"}
        # each claim holds its own arch, for its own check only
        with MEM.request(app):
            published = _published_modifier_witness(app, claim)
            if published is not None:
                published["evidence"] = "published-exhaustive-artifact"
                return published
            # A new witness needs nvdisasm on each arch, which a shared studio keeps off.
            if app.cfg.shared:
                return {"status": "inconclusive", **D.off(D.NVDISASM_OFF)}
            return _modifier_witness_one(app, claim)

    # A fixed parallel frontier keeps large vocabularies from blocking other claims.
    if len(claims) < 2:
        results = [check(c) for c in claims]
    else:
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(16, len(claims)),
                thread_name_prefix="modifier-witness") as executor:
            results = list(executor.map(carry_context(check), claims))
    return {"ok": True, "results": results}



def api_sampleable(app, query_string: str = "") -> dict:
    """Keys the witness index can seed (file and overlay); `arch` picks the member."""
    qs = _qs(query_string)
    arch = (qs.get("arch", [app.arch])[0] or app.arch).strip().lower()
    if arch not in app.arch_paths:
        return {"ok": False, "error": app.schema_request_error(arch)}
    with app.witness.runtime.lock:
        auto = list(app.witness.runtime.get(arch) or ())
    entries = _witnesses(app, arch)
    generated = sorted(vk for vk, ent in entries.items() if isinstance(ent, dict) and ent.get("generated"))
    file_sampleable = [
        vk for vk, ent in entries.items()
        if isinstance(ent, dict) and (ent.get("corpus") or ent.get("rowcache"))
    ]
    return {"ok": True, "arch": arch,
            "vks": sorted(set(file_sampleable) | set(auto)),
            **({"generated": generated} if generated else {}),
            "auto_vks": len(auto)}


def api_witness_defaults(app, query_string: str = "") -> dict:
    """Schema-bound, publication-certified editor defaults; old files give an empty mapping (an
    unchecked shell is not certified)."""
    qs = _qs(query_string)
    arch = (qs.get("arch", [app.arch])[0] or app.arch).strip().lower()
    if arch not in app.arch_paths:
        return {"ok": False, "error": app.schema_request_error(arch)}
    defaults = {
        vk: dict(ent["default"])
        for vk, ent in _witnesses(app, arch).items()
        if isinstance(ent, dict) and isinstance(ent.get("default"), dict)
    }
    if witness_source(app, arch) is None:
        status = "unavailable"
    else:
        status = (app.witness.witnesses.get(arch) or {}).get("status") or "unknown"
    out = {"ok": True, "arch": arch, "contract": WC.FORMAT,
           "schema_sha256": EV.sha256_file(app.arch_paths[arch]),
           "status": status,
           "defaults": defaults, "count": len(defaults)}
    # A shared studio left out defaults another nvdisasm certified (_witnesses): the answer says why itself,
    # so the page needs nothing else to show it (app/fields.js witnessChannelNotice).
    if status == "off":
        out["off_note"] = D.NVDISASM_OFF
    return out


class State:
    def __init__(self, cfg):
        for arch, path in cfg.witnesses_map.items():
            if not os.path.isfile(path):
                raise RuntimeError(
                    f"VIEWER_WITNESSES_MAP path for {arch} is not a file: {path}")
        self.witnesses: "LRU[str, dict]" = LRU(PER_ARCH)
        self.witnesses_lock = threading.Lock()
        self.runtime = LRU(PER_ARCH)
        self.sample_neg = LRU(_SAMPLE_NEG_MAX)
        self.sample_flights: "dict[tuple, threading.Event]" = {}
        self.sample_flights_lock = threading.Lock()
        self.flag_witness = LRU(8192)
        self.variant_witness = LRU(4096)
        self.orphan_seq = itertools.count()
        self.modifier_xarch = FileMemo(PER_ARCH)
        self.modifier_xarch_lock = threading.Lock()


oracle_batch = _witness_oracle_batch
search = _api_witness_search
modifier_witness_one = _modifier_witness_one


def tool_app(environ=None):
    """One App for an offline tool, built like the server's."""
    from viewer.server import app as _app
    return _app.App(VC.load((), os.environ if environ is None else environ))


def pin_modifier_order(schema):
    """Pin every variant to the order `sass decode` renders it with, for tools decoding several
    schemas."""
    return DEC.pin_modifier_order(schema)


def load_ctx(app, arch):
    """The schema context of `arch`: None for the primary, a sibling ctx dict otherwise; KeyError if
    unknown."""
    return app.arch_ctx(arch)
