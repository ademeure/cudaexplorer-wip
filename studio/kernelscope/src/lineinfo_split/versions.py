"""Immutable KernelScope artifact snapshots: ``version`` items, the ``current`` and ``aliases``
heads that name them, and the ``vindex`` view rendered from both.

A version item holds the artifact's canonical bytes, its frozen cubin and, for a version a SASS
patch made, the slice of the patch history that re-adopts that patch (``patch.json``). Its ``meta``
is the version descriptor, whose ``resources`` hold references to those files (``items.ref``), which
a reader opens through :func:`resource_path` (``items.resolve``). The artifact is stored
gzip-encoded under its usual name, so a reader decodes it (``items.read_payload``), and versions
stored plain before that are re-encoded a little at a time by :class:`ArtifactGzip`.

A version item is never shared across kernels. Its ``meta.id`` is the content id ``v_<24 hex>``,
and the first kernel to make those bytes publishes the item under that id; another kernel that makes
the same bytes publishes its own instance ``<content id>.<kernel tag>`` (:func:`instance_id`), so
removing one kernel never takes another's working state. A kernel's rebuild of identical content
reuses its own item.

Version ids in rows and replies are content ids. Every lookup names the kernel it asks for
(:func:`version_item`): a content id names that kernel's own instance, an instance id exactly one,
and nothing falls back to another kernel's copy. A head stores a content id for its own kernel's
instance and the exact instance id for another kernel's (a reference pin on a twin's build), so a
pin reads as unavailable once that kernel is gone. :func:`alias_version_id` and :func:`alias_map`
return what the heads store; only the ``vindex`` view shows a live instance id as its content id,
and no resolver reads that display form back.

Every per-process cache of item content here (the encoded view rows, the parsed catalog, the
proofs) is registered with :func:`items.on_forget_scope`, so they are forgotten with the index.
"""
from __future__ import annotations

import collections
import concurrent.futures
import contextvars
import contextlib
import copy
import errno
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from typing import Any, Iterable, Optional, Tuple, Union

from rsi_core.io import atomic_write_json, sha256_file

from rsi_core import forksafe

from . import items, posted_tree, stages
from .items import lookups, views
from .nofollow import read_bytes_nofollow
from .statkey import stat_key as _stat_key


# A version's descriptor and the content hashes its id is made of.
VERSION_SCHEMA = "lineinfo-split/version@1"
VINDEX_SCHEMA = "lineinfo-split/vindex@1"


def _strict_json(obj: Any):
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if obj == math.inf:
            return "Infinity"
        if obj == -math.inf:
            return "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {str(k): _strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strict_json(v) for v in obj]
    return obj


_KEY_WALK_CAP = 50_000_000


def _all_keys_str(obj: Any) -> bool:
    """Every dict key in obj is a str (iterative walk; the cap sends cyclic documents to the
    recursive path, which raises)."""
    stack = [obj]
    seen = 0
    while stack:
        seen += 1
        if seen > _KEY_WALK_CAP:
            return False
        o = stack.pop()
        if isinstance(o, dict):
            for k, v in o.items():
                if type(k) is not str:
                    return False
                if isinstance(v, (dict, list, tuple)):
                    stack.append(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                if isinstance(v, (dict, list, tuple)):
                    stack.append(v)
    return True


def _canonical(obj: Any) -> bytes:
    """Stable strict-JSON bytes for content identities. ``_strict_json`` copies the document
    (slow on multi-MB artifacts), so when every key is str the direct dump gives the same bytes;
    ``allow_nan=False`` falls back on NaN/inf."""
    if _all_keys_str(obj):
        try:
            return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False,
                              allow_nan=False).encode("utf-8")
        except ValueError:
            pass                      # NaN/inf somewhere: the legacy path
    return json.dumps(_strict_json(obj), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj)).hexdigest()


def _source_sha(art: dict) -> str:
    if art.get("origin") == "import":
        # an imported binary's source is every user file by display path (IMPORT_BINARY.md §6)
        return _sha([[f.get("path"), f.get("orig_source")]
                     for f in (art.get("files") or [])
                     if isinstance(f, dict)])
    src = art.get("orig_source")
    if not isinstance(src, str):
        src = "\n".join(str(f.get("source", ""))
                        for f in (art.get("files") or []))
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def _sass_digest(art: dict) -> str:
    rows = []
    for fn in sorted((art.get("functions") or {})):
        for r in (art["functions"][fn].get("split_insns") or []):
            if "label" not in r:
                rows.append([fn, r.get("addr"), r.get("sass")])
    return _sha(rows)


def _descriptor_stats(art: dict) -> dict:
    """Display-only size facts, outside ``hashes`` (never in the version id; may be absent)."""
    n = 0
    for fn in (art.get("functions") or {}):
        for r in (art["functions"][fn].get("split_insns") or []):
            if "label" not in r:
                n += 1
    src = art.get("orig_source")
    out = {"n_instructions": n}
    if isinstance(src, str) and src:
        out["source_lines"] = src.count("\n") + (0 if src.endswith("\n")
                                                 else 1)
    return out


def version_descriptor(art: dict, *, artifact_file: str,
                       label: Optional[str] = None,
                       index_entry: Optional[dict] = None,
                       cubin_sha256: Optional[str] = None,
                       art_canonical: Optional[bytes] = None) -> dict:
    """Describe one immutable artifact version. The id hashes the artifact and its attribution,
    so identical kernels with different attribution stay distinct while repeated snapshots
    deduplicate. ``art_canonical`` is trusted to be ``_canonical(art)``."""
    idx = index_entry or {}
    artifact_hash = (hashlib.sha256(art_canonical).hexdigest()
                     if art_canonical is not None else _sha(art))
    source_hash = _source_sha(art)
    sass_hash = _sass_digest(art)
    identity = {
        "artifact_sha256": artifact_hash,
        "source_sha256": source_hash,
        "function_sass_sha256": sass_hash,
        "cubin_sha256": cubin_sha256,
        "kernel": art.get("kernel"),
        "arch": art.get("arch"),
        "ptxas_opt": art.get("ptxas_opt"),
    }
    vid = "v_" + _sha(identity)[:24]
    # an imported DSL binary is never recompilable nor a source trace (IMPORT_BINARY.md)
    imported = art.get("origin") == "import"
    return {
        "schema": VERSION_SCHEMA,
        "id": vid,
        "label": label or idx.get("label") or art.get("kernel")
        or os.path.basename(artifact_file),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": {
            "kernel": art.get("kernel"),
            "arch": art.get("arch"),
            "functions": sorted((art.get("functions") or {}).keys()),
        },
        "lineage": {
            "kind": ("import" if imported else
                     "variant" if idx.get("variant") or idx.get("base")
                     else "source-build"),
            **({"base": idx.get("base")} if idx.get("base") else {}),
        },
        "hashes": identity,
        "stats": _descriptor_stats(art),
        "compile": {"ptxas_opt": art.get("ptxas_opt")},
        "resources": {"artifact": artifact_file},
        "capabilities": {
            "source_trace": bool(art.get("parts")) and not imported,
            "source_recompilable": bool(
                not imported and art.get("compiled") and
                (art.get("orig_source") or art.get("files"))),
            "sass_trace": bool(cubin_sha256),
            "frozen_cubin_runnable": bool(cubin_sha256),
            "runnable": bool(cubin_sha256),
        },
    }


# A proof binds a sha to dev/ino/size/mtime/ctime: any movement re-proves. O_NOFOLLOW sidecars
# share the data directory's trust boundary.
_PROOF_MAX = 256
_PROOF: "dict[str, tuple]" = forksafe.fresh({})
_PROOF_LOCK = forksafe.fresh(threading.Lock())
_PROOF_EPOCH = 0
_PROOF_DIR = ".proof"


def _proof_enabled() -> bool:
    return os.environ.get("KSCOPE_SNAPSHOT_PROOF_CACHE", "1").strip() \
        not in ("0", "false", "no", "off")


def _proof_sidecar(path: str) -> str:
    d, base = os.path.split(os.path.abspath(path))
    return os.path.join(d, _PROOF_DIR, base + ".json")


def _disk_proof(path: str, key) -> Optional[str]:
    """The sidecar's sha when its stat key is the file's current one, else None (unreadable,
    malformed or symlinked sidecars read as absent)."""
    try:
        rec = json.loads(read_bytes_nofollow(_proof_sidecar(path))
                         .decode("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict):
        return None
    st, sha = rec.get("stat"), rec.get("sha")
    if isinstance(st, list) and tuple(st) == tuple(key) \
            and isinstance(sha, str) and sha:
        return sha
    return None


def _write_disk_proof(path: str, key, sha: str) -> None:
    """Best effort: a failure leaves only the in-memory proof. A derived cache, so no fsync."""
    try:
        atomic_write_json(_proof_sidecar(path), {"path": os.path.abspath(path), "stat": list(key),
                                                 "sha": sha}, mode=0o644, fsync=False, mkdir=True)
    except OSError:
        pass


def proven_sha(path: str) -> Optional[str]:
    """The sha a previous proof established for this file's current bytes."""
    if not _proof_enabled():
        return None
    with _PROOF_LOCK:
        epoch = _PROOF_EPOCH
    key = _stat_key(path)
    if key is None:
        return None
    with _PROOF_LOCK:
        hit = _PROOF.get(path)
    if hit is not None and hit[0] == key:
        return hit[1]
    sha = _disk_proof(path, key)
    if sha is not None:
        with _PROOF_LOCK:
            if epoch == _PROOF_EPOCH:
                _PROOF.pop(path, None)
                _PROOF[path] = (key, sha)
                while len(_PROOF) > _PROOF_MAX:
                    _PROOF.pop(next(iter(_PROOF)))
    return sha


def record_proof(path: str, sha: str, pre_key=None, *, disk: bool = True) -> None:
    """Remember a sha that was just proven for this file. ``disk=False`` keeps it in this process
    only: a file inside an item never gets a sidecar, since an item is never written again."""
    # Readers supply the pre-read identity; only an exclusive writer may omit it.
    if not _proof_enabled():
        return
    with _PROOF_LOCK:
        epoch = _PROOF_EPOCH
    key = _stat_key(path)
    if key is None or (pre_key is not None and key != pre_key):
        return
    with _PROOF_LOCK:
        if epoch != _PROOF_EPOCH:
            return
        _PROOF.pop(path, None)
        _PROOF[path] = (key, sha)
        while len(_PROOF) > _PROOF_MAX:
            _PROOF.pop(next(iter(_PROOF)))
    if disk:
        _write_disk_proof(path, key, sha)


def proof_cache_clear(scope=None) -> None:
    """Forget in-process proofs (sidecars stay, as a fresh worker sees). A proof names an item's
    files, so :func:`items.forget_index` runs this too (registered below)."""
    global _PROOF_EPOCH
    with _PROOF_LOCK:
        _PROOF_EPOCH += 1
        _PROOF.clear()


# ---- version items ----------------------------------------------------------------------------

KIND = "version"
ARTIFACT_FILE = "artifact.json"
CUBIN_FILE = "kernel.cubin"
PATCH_FILE = "patch.json"
TREE_FILE = "tree.json"       # the posted tree a files build sent (posted_tree.py)
SEED_FILE = "seed.json"       # a slim version's seed, in place of its artifact and cubin (slim)
# a later build key that made an existing version's bytes (normal mode; items.KINDS)
MEMO_KIND = "memokey"

_VID_ONLY = re.compile(r"v_[0-9a-f]{24}")
_INSTANCE = re.compile(r"(v_[0-9a-f]{24})\.([0-9a-f]{12})")


def kernel_tag(kernel: str) -> str:
    """The 12 hex digits that name ``kernel`` in an instance id."""
    return hashlib.sha256(kernel.encode("utf-8")).hexdigest()[:12]


def instance_id(vid: str, kernel: str) -> str:
    """``<content id>.<kernel tag>``: the exact name of ``kernel``'s instance of version ``vid``,
    and the item id of that instance when another kernel's item holds the plain content id."""
    return f"{vid}.{kernel_tag(kernel)}"


def content_id(vid) -> Optional[str]:
    """The content id a version id or an instance id names, or None for anything else."""
    if isinstance(vid, str):
        if _VID_ONLY.fullmatch(vid):
            return vid
        m = _INSTANCE.fullmatch(vid)
        if m:
            return m.group(1)
    return None


def instance_of(desc: Optional[dict]) -> Optional[str]:
    """The instance id naming exactly the item ``desc`` was read from (its kernel is the original
    artifact's name, as published), for a name that must not fall back to another kernel's copy."""
    vid = (desc or {}).get("id")
    kernel = artifact_of(desc) if isinstance(desc, dict) else None
    if content_id(vid) != vid or not kernel:
        return None
    return vid if _kernel_id(kernel, desc) == vid else instance_id(vid, kernel)


def resource_path(data_dir: str, desc: Optional[dict], key: str, rows=None) -> Optional[str]:
    """The real path of the file a version's ``resources[key]`` names (``artifact``, ``cubin``,
    ``patch``) in its item's live publication, or None when it names none or the item is gone,
    expired or replaced. Every reader of a version's files goes through this, never a join.
    ``rows`` (here and in the resolvers below) is a lookups.Prefetched read in bulk, which answers
    the store reads; without it each read is its own round trip, and the answer is the same."""
    return _resource_file(data_dir, desc, key, rows)[0]


def _resource_file(data_dir: str, desc: Optional[dict], key: str, rows=None):
    """``(real path, path below data_dir)``: :func:`resource_path`, and where the item's own file is
    relative to ``data_dir``, which is the real path's own tail unless a link stands in its place;
    ``(None, None)`` when there is none."""
    rel = ((desc or {}).get("resources") or {}).get(key)
    if not (isinstance(rel, str) and rel.startswith("items/")):
        return None, None
    try:
        own = items.with_rows(items.resolve, data_dir, rel, rows=rows)
    except items.ItemError:
        return None, None
    return os.path.realpath(own), os.path.relpath(own, data_dir)


def _own(data_dir: str, vid: str, kernel: str, rows=None) -> Optional[dict]:
    """``kernel``'s own live instance of content id ``vid``: the item under the plain id when that
    kernel holds it, else the one under its instance id, else None."""
    for iid in (vid, instance_id(vid, kernel)):
        got = items.with_rows(items.get, data_dir, KIND, iid, rows=rows)
        if got is not None and got.get("kernel") == kernel:
            return got
    return None


def _exact(data_dir: str, iid: str, rows=None) -> Optional[dict]:
    """The live instance an instance id names (under that id, or under the plain content id when
    the kernel its tag names holds that), else None: never another kernel's copy."""
    cid, tag = iid[:-13], iid[-12:]
    for one in (iid, cid):
        got = items.with_rows(items.get, data_dir, KIND, one, rows=rows)
        if got is not None and isinstance(got.get("kernel"), str) \
                and kernel_tag(got["kernel"]) == tag:
            return got
    return None


def _live(data_dir: str, cid: str, rows=None) -> list:
    """Every live instance of content id ``cid``, in publication order. The derived index names
    the candidate ids (``cid`` and ``cid.<kernel tag>``), so the work is the number of instances,
    never the number of versions in the store."""
    ids = [iid for iid in items.with_rows(lookups.ids_with_prefix, data_dir, KIND, cid, rows=rows)
           if iid == cid or (iid.startswith(cid + ".") and content_id(iid) == cid)]
    return items.with_rows(lookups.listed_documents, data_dir, KIND, ids, rows=rows)


def _identity(desc):
    return {'hashes': desc.get('hashes'), 'lineage': desc.get('lineage')}


def _kernel_id(kernel, desc):
    return 'v_' + _sha({'kernel': kernel, 'identity': _identity(desc)})[:24]


def _legacy_ids(desc):
    base = 'v_' + _sha(desc.get('hashes'))[:24]
    lineage = 'v_' + _sha({'base_version_id': base, 'lineage': desc.get('lineage')})[:24]
    return base, lineage


def legacy_item(data_dir, cid, *, rows=None):
    """The one compatibility boundary for grandfathered global immutable IDs and URLs.

    Prefer the original plain row. Copies must carry the same complete legacy identity;
    divergent rows never become interchangeable merely because their claimed IDs agree.
    """
    live = items.with_rows(_live, data_dir, cid, rows=rows)
    if not live:
        return None
    identities = {json.dumps(_identity(doc['meta']), sort_keys=True, separators=(',', ':')) for doc in live}
    if len(identities) != 1 or any(cid not in _legacy_ids(doc['meta']) for doc in live):
        raise items.ItemError('version_identity_conflict', f'carried copies of {cid} disagree about their immutable identity')
    return next((doc for doc in live if doc['id'] == cid), live[-1])


def version_item(data_dir: str, vid, *, kernel: Optional[str]) -> Optional[dict]:
    """An exact new version, a strictly owned kernel read, or a grandfathered legacy ID."""
    cid = content_id(vid)
    if cid is None:
        return None
    if cid != vid:
        got = _exact(data_dir, vid)
        return got if kernel is None or got is None or got.get('kernel') == kernel else None
    if kernel is not None:
        return _own(data_dir, cid, kernel) if isinstance(kernel, str) and kernel else None
    exact = items.get(data_dir, KIND, cid)
    if exact is not None and _kernel_id(exact.get('kernel'), exact['meta']) == cid:
        return exact
    return legacy_item(data_dir, cid)


def holders(data_dir: str, vid) -> list:
    """The kernels holding a live instance of version ``vid`` (a content or an instance id), sorted:
    what a refusal names when a content id with no kernel names several instances."""
    cid = content_id(vid)
    return sorted({d.get("kernel") for d in _live(data_dir, cid)
                   if isinstance(d.get("kernel"), str)}) if cid else []


def is_version_id(token) -> bool:
    """Whether ``token`` has a form a version id takes: a content id ``v_<24 hex>`` or an instance
    id ``<content id>.<12 hex kernel tag>``. The one check of that form outside this module."""
    return content_id(token) is not None


def same_instance(data_dir: str, vid, kernel: Optional[str], desc: Optional[dict]) -> bool:
    """Whether version reference ``vid`` (asked for by ``kernel``, as :func:`version_item` reads it)
    names exactly the instance ``desc`` was read from: exact compared with exact, never two copies
    of the same bytes taken for one another."""
    iid = _item_id(desc)
    got = version_item(data_dir, vid, kernel=kernel) if iid is not None else None
    return got is not None and got["id"] == iid


def descriptor_of(data_dir: str, vid: str, *, kernel: Optional[str]) -> Optional[dict]:
    """One normalized version descriptor by id (a fresh copy), or None (:func:`version_item`)."""
    if not isinstance(vid, str) or not vid:
        return None
    item = version_item(data_dir, vid, kernel=kernel)
    meta = (item or {}).get("meta")
    return _normalize_descriptor(meta) if isinstance(meta, dict) else None


def descriptor_in(data_dir: str, vid, kernels: Iterable[str]) -> Optional[dict]:
    """The descriptor of the first of ``kernels`` holding its own instance of ``vid`` (an instance
    id: exactly that instance, when it is one of theirs), or None: for a state that may be a version
    of any member of a family (a kernel and its agents' copies)."""
    for k in dict.fromkeys(kernels):
        desc = descriptor_of(data_dir, vid, kernel=k)
        if isinstance(desc, dict) and artifact_of(desc) == k:
            return desc
    return None


def built_version(data_dir: str, vid: Optional[str], kernel: str) -> Optional[dict]:
    """The descriptor of the build version ``vid`` stands on: ``vid`` itself when it has a build
    record, else, for a derived version (an inline SASS apply, a textedit), the first version up
    its lineage that has one, as ``tutorial_bundle.recorded_toolchain`` reads its toolchain.
    Looked up as the kernel's, its reference twin's, then any artifact's. None when unknown;
    never raises."""
    from .names import twin_name
    seen = set()
    try:
        # every derived version is walked (compaction keeps active ancestors); seen ends a loop
        while isinstance(vid, str) and vid and vid not in seen:
            seen.add(vid)
            desc = next((d for d in (descriptor_of(data_dir, vid, kernel=k)
                                     for k in (kernel, twin_name(kernel), None)) if d), None)
            if not isinstance(desc, dict):
                return None
            if isinstance(desc.get("build"), dict) and desc["build"]:
                return desc
            lin = desc.get("lineage") if isinstance(desc.get("lineage"), dict) else {}
            vid = lin.get("parent_id")
    except Exception:
        return None
    return None


def is_verbatim(art) -> bool:
    """Was this artifact built with verify "off", the source as written with no split?
    The one rule every reader of the mode follows, here in the item store so that the store's own
    readers (catalog_heads) and the engines (match) read it too; serve/look_measure.py reads a
    build record by it (built_verbatim). Its ``verbatim`` says so, which a SASS patch keeps
    from its build, and one built before that field has an equivalence note that begins
    ``verify "off"``."""
    if not isinstance(art, dict):
        return False
    if art.get("verbatim"):
        return True
    eq = art.get("equivalence")
    note = eq.get("note") if isinstance(eq, dict) else None
    return isinstance(note, str) and note.startswith('verify "off"')


def recorded_verbatim(data_dir: str, vid: Optional[str], kernel: str) -> Optional[bool]:
    """Does the build record of version ``vid`` (a derived version: the build it stands on) say it
    was built verbatim? The record alone, never the artifact, for a reader that may read no payload
    (a catalog render, catalog_heads.picker_rows); serve/look_measure.py built_verbatim is the
    whole rule. None when no build record is found; a record that does not say is not verbatim
    (False)."""
    desc = built_version(data_dir, vid, kernel)
    return None if desc is None else desc["build"].get("verbatim") is True


def frozen_cubin(data_dir: str, vid, *, kernel: Optional[str]) -> Optional[str]:
    """The path of version ``vid``'s frozen cubin, or None when it has none or is gone."""
    p = resource_path(data_dir, descriptor_of(data_dir, vid, kernel=kernel), "cubin")
    return p if p is not None and os.path.isfile(p) else None


def patch_tree(data_dir: str, vid, *,
               kernel: Optional[str]) -> Tuple[Optional[dict], Optional[int]]:
    """``(patch history slice, patch id)`` that re-adopts the SASS patch which made version
    ``vid`` (``patch.json``: its ancestry's records, in the live tree's own shape), or
    ``(None, None)`` when the version carries none. Each record reads with the newest verdict
    noted for its own version since that version was frozen (:func:`note_verdicts`), so the slice
    is what the live tree held when the record was last judged."""
    item = version_item(data_dir, vid, kernel=kernel)
    desc = _normalize_descriptor(item["meta"]) if isinstance((item or {}).get("meta"), dict) else None
    doc, pid = frozen_slice(data_dir, desc)
    if doc is None:
        return None, None
    for key, rec in doc["patches"].items():
        if not isinstance(rec, dict):
            continue
        owner = item if key == str(pid) else version_item(data_dir, rec.get("version_id"),
                                                          kernel=item.get("kernel"))
        note = _newest_note(data_dir, owner, key) if owner is not None else None
        if note is not None:
            _merge_verdict(rec, note)
    return doc, pid


def frozen_slice(data_dir: str, desc: Optional[dict],
                 rows=None) -> Tuple[Optional[dict], Optional[int]]:
    """``(patch history slice, patch id)`` of version ``desc``'s ``patch.json`` as it was frozen,
    no verdict noted since read in, or ``(None, None)`` when it carries none whose stack ends at
    the patch that made it (a descriptor that is not well formed among them). ``rows``: a
    lookups.Prefetched read in bulk, as :func:`resource_path` takes."""
    if not (isinstance(desc, dict) and isinstance(desc.get("resources"), dict)):
        return None, None
    p = resource_path(data_dir, desc, "patch", rows=rows)
    if p is None:
        return None, None
    try:
        doc = json.loads(read_bytes_nofollow(p).decode("utf-8"))
    except (OSError, ValueError):
        return None, None
    stack = doc.get("stack") if isinstance(doc, dict) else None
    pid = stack[-1] if isinstance(stack, list) and stack else None
    own = doc["patches"].get(str(pid)) if isinstance(doc, dict) and isinstance(doc.get("patches"), dict) else None
    if not (isinstance(pid, int) and not isinstance(pid, bool) and isinstance(own, dict)
            and own.get("version_id") == content_id(desc.get("id"))):
        return None, None
    return doc, pid


def _stored_tree(data_dir: str, desc: Optional[dict], want: Optional[dict]) -> Optional[dict]:
    """The ``tree.json`` of version ``desc`` when it is whole and its digest is ``want``."""
    path = resource_path(data_dir, desc, "tree")
    if path is None or not isinstance(want, dict):
        return None
    try:
        tree = posted_tree.decode(items.read_payload(path))
    except (OSError, ValueError):           # a damaged gzip payload reads as ValueError
        return None
    return tree if tree is not None and posted_tree.digest(tree) == want else None


def posted_tree_of(data_dir: str, desc: Optional[dict], art: Optional[dict], *,
                   kernel: Optional[str]) -> Tuple[Optional[dict], Optional[dict]]:
    """``(tree, source)``: the posted tree of the version ``desc`` whose artifact is ``art``,
    ``{main, include_dirs, files: {relpath: text}}`` exactly as its build was sent (posted_tree.py),
    and the descriptor of the version that holds it, whose build block has the defines it was built
    with; ``(None, None)`` for a version with none on record. The text is the ``tree.json`` of the
    version or, for one derived from SASS, which copies its parent's artifact, of the first ancestor
    whose tree matches the digest the artifact carries; retention keeps every ancestor of a live
    version (retention.py)."""
    want = art.get("posted_tree") if isinstance(art, dict) else None
    seen = set()
    while isinstance(want, dict) and isinstance(desc, dict) and desc.get("id") not in seen:
        seen.add(desc.get("id"))
        tree = _stored_tree(data_dir, desc, want)
        if tree is not None:
            return tree, desc
        lineage = desc.get("lineage") if isinstance(desc.get("lineage"), dict) else {}
        parent = lineage.get("parent_id") or lineage.get("base_version_id")
        desc = descriptor_of(data_dir, parent, kernel=kernel) if is_version_id(parent) else None
    return None, None


# ---- verdicts that land after a version was frozen ---------------------------------------------

# A SASS patch's version is frozen while its deferred check may still run, so the slice in its
# ``patch.json`` can say ``pending``. The verdict that lands later is a ``vnote`` item the version
# owns (a later attachment never edits the item), and :func:`patch_tree` reads it back in.
NOTE_KIND = "vnote"
_VERDICT_FIELDS = ("verification", "invalidated", "invalidated_reason", "schedule_verdict")


def _verdict_of(rec: dict) -> dict:
    """The fields of a patch record that carry its verdict: what a later verdict changes."""
    out = {k: copy.deepcopy(rec[k]) for k in _VERDICT_FIELDS if k in rec}
    br = rec.get("bind_report")
    if isinstance(br, dict) and "schedule_verdict" in br:
        out["bind_report.schedule_verdict"] = copy.deepcopy(br["schedule_verdict"])
    return out


def _merge_verdict(rec: dict, verdict: dict) -> None:
    for k in _VERDICT_FIELDS:
        rec.pop(k, None)
    for k, v in verdict.items():
        if k == "bind_report.schedule_verdict":
            if isinstance(rec.get("bind_report"), dict):
                rec["bind_report"]["schedule_verdict"] = copy.deepcopy(v)
        elif k in _VERDICT_FIELDS:
            rec[k] = copy.deepcopy(v)


def _newest_note(data_dir: str, owner: dict, pid_key: str) -> Optional[dict]:
    """The verdict of the newest ``vnote`` version item ``owner`` holds for patch ``pid_key``."""
    want = {"kind": KIND, "id": owner["id"]}
    notes = [n for n in items.list_items(data_dir, NOTE_KIND, kernel=owner.get("kernel"))
             if n.get("owner") == want and (n.get("meta") or {}).get("patch_id") == pid_key
             and isinstance((n.get("meta") or {}).get("verdict"), dict)]
    if not notes:
        return None
    newest = max(notes, key=lambda n: (n.get("created_ns") or 0, n["id"]))
    return copy.deepcopy(newest["meta"]["verdict"])


def _newest_notes(data_dir: str, kernel: str) -> dict:
    """The verdict of the newest ``vnote`` on each ``(version item id, patch id)`` of ``kernel``."""
    out: dict = {}
    for n in items.list_items(data_dir, NOTE_KIND, kernel=kernel):
        meta, owner = n.get("meta") or {}, n.get("owner") or {}
        if owner.get("kind") != KIND or not isinstance(meta.get("verdict"), dict):
            continue
        k, stamp = (owner.get("id"), meta.get("patch_id")), (n.get("created_ns") or 0, n["id"])
        if k not in out or stamp > out[k][0]:
            out[k] = (stamp, meta["verdict"])
    return {k: v for k, (_stamp, v) in out.items()}


def _own_verdict(data_dir: str, owner: dict, key: str, newest: dict) -> Optional[dict]:
    """The verdict version item ``owner`` holds for its own patch ``key``: the record its frozen
    slice carries, read with the newest note on it, or None when the version's slice is not that
    patch's (:func:`patch_tree`'s rule)."""
    desc = _normalize_descriptor(owner["meta"]) if isinstance(owner.get("meta"), dict) else None
    p = resource_path(data_dir, desc, "patch")
    if p is None:
        return None
    try:
        doc = json.loads(read_bytes_nofollow(p).decode("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    stack = doc.get("stack")
    pid = stack[-1] if isinstance(stack, list) and stack else None
    rec = doc["patches"].get(key) if isinstance(doc.get("patches"), dict) else None
    if not (isinstance(pid, int) and not isinstance(pid, bool) and str(pid) == key
            and isinstance(rec, dict)):
        return None
    # ``doc`` was parsed for this call alone, so the note merges into its record in place
    note = newest.get((owner["id"], key))
    if note is not None:
        _merge_verdict(rec, note)
    return _verdict_of(rec)


def note_verdicts(data_dir: str, kernel: str, after: dict) -> None:
    """After ``kernel``'s patch history was saved as ``after`` (a ``patches.json`` document), note on
    each version a record names the verdict the record holds, whenever the version holds another
    one for its own patch (its frozen slice, read with the newest note on it). This is judged on
    what each version records, not on what the save changed, so a note that failed to publish once
    is published by the next save of the history, whatever that save changed (an op's
    retry that writes the same fields again would otherwise leave its version ``pending``). A version that is gone,
    or whose slice is not its record's patch, gets no note.

    Every save of the history runs this over every record, so the reads share one store connection.
    A thread outside an op's store scope, such as an inline-SASS tail writing its record, opened
    one per read: three per record, 70 ms a save at 59 records."""
    recs = [(key, rec) for key, rec in (after.get("patches") or {}).items()
            if isinstance(rec, dict) and is_version_id(rec.get("version_id"))]
    if not recs:
        return
    due = []
    try:
        with items.reading(data_dir):
            newest = None
            for key, rec in recs:
                owner = version_item(data_dir, rec["version_id"], kernel=kernel)
                if owner is None:
                    continue
                if newest is None:
                    newest = _newest_notes(data_dir, kernel)
                verdict = _verdict_of(rec)
                own = _own_verdict(data_dir, owner, key, newest)
                if own is not None and own != verdict:
                    due.append((key, rec, owner, verdict))
    except BaseException:
        # the notes due before the read that raised still land, and that read's error is the one
        # that propagates (the next save sweeps again for any note this one could not publish)
        with contextlib.suppress(Exception):
            _publish_notes(data_dir, kernel, due)
        raise
    # published after the reads, so no write runs on the reading block's connection
    _publish_notes(data_dir, kernel, due)


def _publish_notes(data_dir: str, kernel: str, due: list) -> None:
    for key, rec, owner, verdict in due:
        ns = time.time_ns()
        try:
            items.publish(data_dir, NOTE_KIND, f"{owner['id']}.p{key}.{ns}",
                          {"patch_id": key, "version_id": content_id(rec["version_id"]),
                           "verdict": verdict}, kernel=kernel, owner=(KIND, owner["id"]))
        except (items.ItemExists, items.ItemError):
            continue                # the version went meanwhile, or a twin save noted it first


def memo_proven(data_dir: str, desc: Optional[dict], key) -> bool:
    """Whether build key ``key`` is proven to have made version ``desc``'s bytes: its own build's
    key, or a later build's key noted beside it (a ``memokey`` item the version owns). A memo
    record alone is no evidence."""
    if not (isinstance(desc, dict) and isinstance(key, str) and key):
        return False
    blk = desc.get("build")
    if isinstance(blk, dict) and blk.get("memo_key") == key:
        return True
    iid = _item_id(desc)
    if iid is None:
        return False
    note = items.get(data_dir, MEMO_KIND, _memo_id(key, iid))
    return bool(note) and note.get("owner") == {"kind": KIND, "id": iid} \
        and (note.get("meta") or {}).get("memo_key") == key


def _item_id(desc: Optional[dict]) -> Optional[str]:
    """The id of the item ``desc`` was read from, from its artifact reference, or None."""
    rel = ((desc or {}).get("resources") or {}).get("artifact")
    parts = rel.split("/") if isinstance(rel, str) else []
    if len(parts) < 4 or parts[:2] != ["items", KIND]:
        return None
    iid = parts[2].split("@", 1)[0]
    return iid if content_id(iid) == (desc or {}).get("id") else None


def _memo_id(key: str, iid: str) -> str:
    # 48 hex of the key keep the id within the item id limit; the item holds the whole key
    return f"{key[:48]}.{iid}"


# ---- aliases: the current and aliases heads ---------------------------------------------------

_CURRENT = "current:"
# alias forms that name their kernel right after the prefix, up to the next ":"
_NAMED = ("patch:", "variant:", "rebuilt:")


def alias_kernel(alias) -> Optional[str]:
    """The kernel an alias belongs to (whose heads hold it), or None for a name of no known form:
    ``<name>.json`` (a focus build's ``<name>.focus-<tok>.json`` too), ``current:<name>``,
    ``ref:<name>``, ``patch:<name>:p<n>``, ``variant:<name>:...`` and ``rebuilt:<name>:<vid>``."""
    if not isinstance(alias, str) or not alias:
        return None
    for pre in (_CURRENT, "ref:"):
        if alias.startswith(pre):
            return alias[len(pre):] or None
    for pre in _NAMED:
        if alias.startswith(pre):
            name, sep, _rest = alias[len(pre):].partition(":")
            return name if name and sep else None
    if alias.endswith(".json") and len(alias) > 5:
        stem = alias[:-5]
        i = stem.find(".focus-")
        return stem[:i] if i > 0 else stem
    return None


def _kernels(data_dir: str) -> list:
    return items.heads.kernels(data_dir)


def _heads_of(data_dir: str, kernel: str) -> Tuple[Optional[str], dict, dict]:
    """``(current version, aliases, ref_config)`` of one kernel's heads."""
    with items.reading(data_dir):
        cur = items.heads.read(data_dir, kernel, "current").get("version")
        doc = items.heads.read(data_dir, kernel, "aliases")
    al = doc.get("aliases") if isinstance(doc.get("aliases"), dict) else {}
    rc = doc.get("ref_config") if isinstance(doc.get("ref_config"), dict) else {}
    return (cur if isinstance(cur, str) and cur else None), al, rc


def alias_version_id(data_dir: str, alias: str, rows=None) -> Optional[str]:
    """The version reference one alias holds right now, exactly as its kernel's head stores it, or
    None: a content id names the alias's own kernel's instance, and an instance id another kernel's
    exact one, so a reader resolves it with ``kernel=alias_kernel(alias)``. Only the ``vindex``
    view shows the display form (a live instance id as its content id), which no resolver reads."""
    kernel = alias_kernel(alias)
    if kernel is None:
        return None
    try:
        if alias.startswith(_CURRENT):
            v = items.with_rows(items.heads.read, data_dir, kernel, "current", rows=rows).get("version")
        else:
            v = (items.with_rows(items.heads.read, data_dir, kernel, "aliases", rows=rows).get("aliases")
                 or {}).get(alias)
    except items.ItemError as e:
        if e.code == "bad_head":
            return None                 # not a kernel name, so it names nothing
        raise
    return v if isinstance(v, str) and v else None


def _alias_item(data_dir: str, alias: str, rows=None) -> Optional[dict]:
    """The live item ``alias`` names: an instance id's exact instance, or a content id's instance
    of the alias's own kernel. A name whose version is gone reads as unavailable, never as another
    kernel's copy. With ``rows`` the caller holds the read block the rows came from."""
    kernel = alias_kernel(alias)
    if kernel is None:
        return None
    with items.reading(data_dir) if rows is None else contextlib.nullcontext():
        stored = items.with_rows(alias_version_id, data_dir, alias, rows=rows)
        return items.with_rows(_named_item, data_dir, stored, kernel, rows=rows)


def _named_item(data_dir, stored, kernel, rows=None):
    cid = content_id(stored)
    if cid != stored:
        return items.with_rows(_exact, data_dir, stored, rows=rows) if cid else None
    exact = items.with_rows(items.get, data_dir, KIND, stored, rows=rows) if cid else None
    if exact is not None and _kernel_id(exact.get('kernel'), exact['meta']) == cid:
        return exact
    return items.with_rows(_own, data_dir, cid, kernel, rows=rows) if cid else None


def alias_descriptor(data_dir: str, alias: str) -> Optional[dict]:
    """One alias's exact live descriptor, including a reference pinned to another kernel."""
    doc = _alias_item(data_dir, alias)
    return _normalize_descriptor(doc['meta']) if doc is not None else None


def alias_map(data_dir: str) -> dict:
    """Every alias -> the version reference its kernel's head stores (strings only), kernel by
    kernel, exact as :func:`alias_version_id` returns it."""
    out = {}
    for kernel in _kernels(data_dir):
        cur, al, _rc = _heads_of(data_dir, kernel)
        if cur:
            out[_CURRENT + kernel] = cur
        out.update((k, v) for k, v in al.items() if isinstance(k, str) and isinstance(v, str))
    return out


def alias_item_id(data_dir: str, alias: str) -> Optional[str]:
    """The item id of the live instance ``alias`` names, or None: two aliases name the same version
    exactly when theirs are equal."""
    got = _alias_item(data_dir, alias)
    return got["id"] if got is not None else None


def alias_names(data_dir: str, alias: str, desc: Optional[dict]) -> bool:
    """Whether ``alias`` names exactly the instance ``desc`` was read from."""
    return same_instance(data_dir, alias_version_id(data_dir, alias), alias_kernel(alias), desc)


def ref_config_of(data_dir: str, name: str) -> Optional[dict]:
    """The stored ``ref_config[name]``, or None."""
    try:
        rc = items.heads.read(data_dir, name, "aliases").get("ref_config")
    except items.ItemError as e:
        if e.code == "bad_head":
            return None
        raise
    got = rc.get(name) if isinstance(rc, dict) else None
    return got if isinstance(got, dict) else None



def ref_state(data_dir: str, name: str) -> Tuple[Optional[str], Optional[dict]]:
    """``(the pin ref:<name> holds, exactly as stored; ref_config[name])`` from one read of
    ``name``'s aliases head, so the pin and the acceptance policy are of one moment."""
    pin, cfg, _function = ref_pin(data_dir, name)
    return pin, cfg


def ref_pin(data_dir: str, name: str) -> Tuple[Optional[str], Optional[dict], Optional[str]]:
    """ref_state and ``ref_function[name]``, the symbol of the pinned version's function that a compare runs
    as the reference when ref_set named one (another kernel's function, docs/INLINE_SASS.md section 14), else
    None: the same symbol as the kernel's own. One read, so the three are of one moment."""
    try:
        with items.reading(data_dir):
            doc = items.heads.read(data_dir, name, "aliases")
    except items.ItemError as e:
        if e.code == "bad_head":
            return None, None, None
        raise
    al, rc, rf = (doc.get(k) if isinstance(doc.get(k), dict) else {}
                  for k in ("aliases", "ref_config", "ref_function"))
    pin, cfg, function = al.get("ref:" + name), rc.get(name), rf.get(name)
    return ((pin if isinstance(pin, str) and pin else None), (cfg if isinstance(cfg, dict) else None),
            (function if isinstance(function, str) and function else None))


#: The reference a kernel's build states, as its newest build made it (serve/ref_blocks_build.py builds and records
#: it), in the kernel's work dir: ``{"built": the kernel version it was built for, as the kernel's heads store it,
#: "version": the reference's version (the twin's build, or patch:<name>__ref:p<n>), "patch_id"?}``. A file, because
#: the twin builds on its own lane's worker process and a run reads it on another.
STATED_FILE = ".twin-stated.json"


def read_stated(workdir: str, name: str) -> Optional[dict]:
    """``name``'s stated record (STATED_FILE), or None when it has none or it cannot be read."""
    try:
        with open(os.path.join(workdir, name, STATED_FILE), "rb") as f:
            rec = json.loads(f.read())
    except (OSError, ValueError):
        return None
    ok = isinstance(rec, dict) and all(isinstance(rec.get(k), str) and rec[k] for k in ("built", "version"))
    return rec if ok else None


def stated_reference(data_dir: str, workdir: str, name: str) -> Optional[Tuple[dict, dict]]:
    """``(record, descriptor)`` of the reference ``name``'s current build states, when its twin was built for that very
    build (read_stated), else None: the source states none, its twin has not been built yet, did not build, or its
    version is gone. One version is one source, so a build back to a version the kernel held before finds the twin
    made for it. Cheap enough for a ref_set read, which runs in the serve itself: one small file and a few head and
    item reads, never an artifact."""
    from .names import twin_name
    rec = read_stated(workdir, name)
    if rec is None:
        return None
    twin = twin_name(name)
    try:
        if alias_version_id(data_dir, name + ".json") != rec["built"]:
            return None
        version = rec["version"]
        if version.startswith("patch:") and not version.startswith(f"patch:{twin}:p"):
            return None                         # only a patch of this kernel's own twin is its reference
        desc = (alias_descriptor(data_dir, version) if version.startswith("patch:")
                else descriptor_of(data_dir, version, kernel=twin))
    except items.ItemError:
        return None
    return (rec, desc) if isinstance(desc, dict) else None


def authored_shown(data_dir: str, name: str, authored):
    """A predicate's ``authored_for_version_id`` (the pin ``ref:<name>`` held, stored exact, when
    the predicate was authored) in the form a reply shows beside the pin: its content id, except
    when it names another live instance of the very bytes the pin names now, which reads as its
    exact instance id, so comparing it with the shown pin is comparing exact with exact."""
    cid = content_id(authored)
    if cid is None:
        return authored
    got = version_item(data_dir, authored, kernel=name)
    pinned = _alias_item(data_dir, "ref:" + name)
    if got is not None and pinned is not None and got["id"] != pinned["id"] \
            and (pinned.get("meta") or {}).get("id") == cid:
        return instance_id(cid, got["kernel"])
    return cid


def _by_kernel(mapping: dict) -> dict:
    """``{kernel: {alias: value}}``; an alias of no known form refuses (never stored by guess)."""
    out: dict = {}
    for alias, value in mapping.items():
        kernel = alias_kernel(alias)
        if kernel is None:
            raise ValueError(f"version alias {alias!r} names no kernel (known forms: <name>.json, "
                             "current:, ref:, patch:, variant:, rebuilt:)")
        if value is not None and not (isinstance(value, str) and value):
            raise ValueError(f"version alias {alias!r} must name a version id")
        out.setdefault(kernel, {})[alias] = value
    return out


def _alias_value(data_dir: str, kernel: str, vid) -> str:
    """What a head of ``kernel`` stores to name version ``vid`` (a content id or an instance id):
    the content id when the version it names is ``kernel``'s own instance, else the exact instance
    id. ``version_gone`` when no live instance answers. Resolution runs under the kernel's
    preparation guard. The final head transaction checks the resolved instance again before it
    publishes the head, and the head protects that instance from then on."""
    cid = content_id(vid)
    got = version_item(data_dir, vid, kernel=kernel) if cid is not None else None
    if got is None and cid is not None:
        # a content id this kernel holds no instance of names another kernel's one instance
        got = version_item(data_dir, vid, kernel=None)
        if got is None and len(holders(data_dir, vid)) > 1:
            raise items.ItemError("version_ambiguous", f"version {vid} is held by kernels "
                                  f"{holders(data_dir, vid)}, so a head of {kernel!r} must name "
                                  "one by its exact instance id (versions.instance_of)")
    if got is None:
        raise items.ItemError("version_gone", f"version {vid} is gone (version retention or a "
                              "delete removed it), so no head may name it")
    return cid if got.get("kernel") == kernel else instance_of(got['meta'])


def alias_value(data_dir: str, alias: str, vid) -> str:
    """What ``alias``'s head stores to name ``vid`` (:func:`_alias_value`); pass
    :func:`instance_of` a descriptor to name exactly the instance it was read from."""
    kernel = alias_kernel(alias)
    if kernel is None:
        raise ValueError(f"version alias {alias!r} names no kernel")
    with items.heads.preparing(data_dir, (kernel,)):
        return _alias_value(data_dir, kernel, vid)


def set_aliases(data_dir: str, mapping: dict, *, guard=None, head_documents=None) -> None:
    """Point each alias at its version id (None removes it), in the heads of the kernel each one
    belongs to, then re-render the ``vindex`` view. Each id is stored as :func:`_alias_value` says
    (another kernel's version by its exact instance id). A version that is gone refuses
    ``version_gone`` before any head moves, so a head never names a removed version.
    ``head_documents`` (``items.heads.write``'s map) are written in the same transaction."""
    by_kernel = _by_kernel(mapping)
    head_documents = head_documents or {}
    with items.heads.preparing(data_dir, by_kernel):
        by_kernel = {k: {a: None if v is None else _alias_value(data_dir, k, v)
                         for a, v in moves.items()} for k, moves in by_kernel.items()}
        items.heads.require_versions(data_dir,
            [(got['kernel'], got['id']) for kernel, moves in by_kernel.items()
             for value in moves.values() if value is not None
             for got in [_named_item(data_dir, value, kernel)] if got is not None])
        refs = [(k, "current" if a.startswith(_CURRENT) else "aliases")
                for k, moves in by_kernel.items() for a in moves]
        with items.heads.updates(data_dir, [*refs, *head_documents], guard=guard) as documents:
            for ref, document in head_documents.items():
                documents[ref] = dict(document)
            for kernel, moves in sorted(by_kernel.items()):
                cur = {a: v for a, v in moves.items() if a.startswith(_CURRENT)}
                rest = {a: v for a, v in moves.items() if not a.startswith(_CURRENT)}
                if cur:
                    doc = documents[kernel, "current"]
                    v = cur[_CURRENT + kernel]
                    doc.clear()
                    if v is not None:
                        doc["version"] = v
                if rest:
                    doc = documents[kernel, "aliases"]
                    al = doc.get("aliases") if isinstance(doc.get("aliases"), dict) else {}
                    for a, v in rest.items():
                        if v is None:
                            al.pop(a, None)
                        else:
                            al[a] = v
                    doc.pop("aliases", None)
                    if al:
                        doc["aliases"] = al


def set_current(data_dir: str, name: str, vid: Optional[str]) -> None:
    """Make ``vid`` the version ``current:<name>`` names (None: none)."""
    set_aliases(data_dir, {_CURRENT + name: vid})


def current_version(data_dir: str, name: str) -> Optional[str]:
    return alias_version_id(data_dir, _CURRENT + name)


#: the maps a kernel's aliases head holds (aliases_head)
_HEAD_MAPS = ("aliases", "ref_config", "ref_function")


@contextlib.contextmanager
def aliases_head(data_dir: str, kernel: str):
    """One kernel's ``aliases`` head for a read-modify-write under its lock: yields
    ``{"aliases": {alias: vid}, "ref_config": {name: cfg}, "ref_function": {name: symbol}}`` to change in
    place, writes it back and re-renders the ``vindex`` view. An alias of another kernel refuses before
    anything is written, and so does one moved to a version that is gone (``version_gone``); a moved alias is
    stored as :func:`_alias_value` says."""
    with items.heads.update(data_dir, kernel, "aliases") as doc:
        for key in _HEAD_MAPS:
            if not isinstance(doc.get(key), dict):
                doc[key] = {}
        before = dict(doc["aliases"])
        yield doc
        stray = sorted(a for a in doc["aliases"] if alias_kernel(a) != kernel
                       or a.startswith(_CURRENT))
        if stray:
            raise ValueError(f"aliases {stray} do not belong in {kernel}'s aliases head")
        for a, v in list(doc["aliases"].items()):
            if before.get(a) != v:
                doc["aliases"][a] = _alias_value(data_dir, kernel, v)
        for key in _HEAD_MAPS:
            if not doc[key]:
                del doc[key]


def set_ref_config(data_dir: str, name: str, value: Optional[dict]) -> None:
    """Store (a dict) or clear (None) ``ref_config[name]``."""
    with aliases_head(data_dir, name) as doc:
        if value is None:
            doc["ref_config"].pop(name, None)
        else:
            doc["ref_config"][name] = copy.deepcopy(value)


# ---- the vindex view --------------------------------------------------------------------------

_COMPACT = (",", ":")


def _catalog_row(meta: dict) -> dict:
    """A version's vindex row: its descriptor, with ``lineage.unverified_schedule.deps``, one entry per
    dependency a forced build shipped unchecked, replaced by its count, ``deps_count``. No catalog reader
    reads the list, and on the owner's store 69 forced builds' lists were 139 MB of the catalog's 153 MB,
    which every page load fetched and parsed. The version's own descriptor keeps it whole
    (MCP get_version, the build reply and the patch record)."""
    desc = _normalize_descriptor(meta)
    lineage = desc.get("lineage")
    uv = lineage.get("unverified_schedule") if isinstance(lineage, dict) else None
    if isinstance(uv, dict) and isinstance(uv.get("deps"), list):
        uv["deps_count"] = len(uv.pop("deps"))
    return desc


def render_vindex(data_dir: str) -> bytes:
    """The version catalog: one row per content id, each live version's descriptor, then the aliases
    tail. A publication's row is encoded once (views.encoding), so a render reads whole only the documents
    of the publications it has not encoded yet, and chooses among the rest by the three fields SQLite
    reads out of each document, as JSON text, so each is the exact value a parse would give. Parsing every
    document took a second of each render, holding the serve's GIL, on one store (11,330 versions
    and 153 MB of documents)."""
    from .items.views import encoding
    with encoding(data_dir, 'version') as encode, items.reading(data_dir) as db:
        outer = db.in_transaction
        if not outer:
            db.execute('BEGIN')
        try:
            rows = [(name, *(None if v is None else json.loads(v) for v in values)) for name, *values in db.execute(
                "SELECT name,document->'$.id',document->'$.meta.id',document->'$.kernel' FROM pubs WHERE kind=? "
                "ORDER BY published_ns,iid", (KIND,))]
            raw_heads = db.execute("SELECT kernel,name,document FROM heads WHERE name IN ('current','aliases')").fetchall()

            def row_bytes(name):
                document = db.execute("SELECT document FROM pubs WHERE kind=? AND name=?", (KIND, name)).fetchone()[0]
                return json.dumps(_catalog_row(json.loads(document)['meta']), separators=_COMPACT).encode('utf-8')

            chosen = {}         # content id -> (publication name, item id): the plain item, else the last instance
            for name, iid, cid, _kernel in rows:
                previous = chosen.get(cid)
                if previous is None or iid == cid or previous[1] != cid:
                    chosen[cid] = name, iid
            encoded = [encode(name, lambda name=name: row_bytes(name)) for name, _iid in chosen.values()]
        finally:
            if not outer:
                db.rollback()
    snapshots = {}
    for kernel,name,raw in raw_heads:
        snapshots.setdefault(kernel,{'current':{},'aliases':{}})[name] = json.loads(raw)
    tail = render_vindex_tail(data_dir, {iid: kernel for _name, iid, _cid, kernel in rows}, snapshots=snapshots)
    return b'{"schema":' + json.dumps(VINDEX_SCHEMA).encode() + b',"versions":[' + b','.join(encoded) + tail


def render_vindex_tail(data_dir: str, kernels, *, snapshots) -> bytes:
    """The aliases/ref-config tail, independent of the encoded version rows: every kernel's
    ``current`` and ``aliases`` heads, kernel by kernel. ``kernels`` (``{item id: its kernel}`` of
    every live version) answers how an instance id reads without a point read per alias."""
    aliases, ref_config = {}, {}

    def shown(stored):
        cid = content_id(stored)
        if cid is not None and cid != stored:
            tag = stored[-12:]
            for iid in (stored, cid):
                kernel = kernels.get(iid)
                if isinstance(kernel, str) and kernel_tag(kernel) == tag:
                    return cid
        return stored

    for kernel, heads in snapshots.items():
        cur = heads["current"].get("version")
        doc = heads["aliases"]
        al = doc.get("aliases") if isinstance(doc.get("aliases"), dict) else {}
        rc = doc.get("ref_config") if isinstance(doc.get("ref_config"), dict) else {}
        cur = cur if isinstance(cur, str) and cur else None
        if cur:
            aliases[_CURRENT + kernel] = shown(cur)
        aliases.update((k, shown(v)) for k, v in al.items()
                       if isinstance(k, str) and isinstance(v, str))
        ref_config.update((k, v) for k, v in rc.items() if isinstance(k, str))
    tail = [("aliases", aliases)] + ([("ref_config", ref_config)] if ref_config else [])
    return ("]" + "".join("," + json.dumps(k) + ":" + json.dumps(v, separators=_COMPACT)
                            for k, v in tail) + "}").encode("utf-8")


# ---- id prefixes ------------------------------------------------------------------------------

PREFIX_MIN_HEX = 4
PREFIX_CANDIDATES_SHOWN = 5
_FULL_HEX = 24
_VID_SHAPED = re.compile(r"v_([0-9a-fA-F]{0,%d})" % _FULL_HEX)


def _ids_with_prefix(data_dir: str, prefix: str, limit: int) -> list:
    """Up to ``limit`` live version ids that start with ``prefix``, sorted."""
    # an instance holds its content id in meta.id: each content id counts once. The index
    # streams ids in ascending order, and an id's content id is a prefix of it, so the content
    # ids arrive in ascending order too: past ``limit`` of them, a larger one ends the read.
    found = set()
    for iid in lookups.ids_with_prefix(data_dir, KIND, prefix, batch=max(16, 4 * limit)):
        shown = content_id(iid) or iid
        if len(found) >= limit and shown not in found and shown > max(found):
            break
        if shown in found or not lookups.listed_documents(data_dir, KIND, [iid]):
            continue
        found.add(shown)
    return sorted(found)[:limit]


def _names_something(data_dir: str, token: str) -> bool:
    """``token`` is a name in its own right: an alias, an artifact alias, a picker row, or
    ``<token>.json`` on disk."""
    if any(alias_version_id(data_dir, a) for a in
           (token, token + ".json", _CURRENT + token)):
        return True
    if artifact_claimed(data_dir, token):
        return True
    from .catalog_heads import picker_row
    try:
        return picker_row(data_dir,token) is not None
    except items.ItemError:
        return False


def resolve_prefix(data_dir: str, token, strict: bool = True):
    """A version-id input -> ``(full_id_or_token, None)`` or ``(None, (status, refusal))``.

    Only ``v_`` plus hex (lowercased) is read: 24 digits is a full id returned without look-up;
    fewer is a prefix resolving to its one live version, several refuse by name (never a guess).
    Anything else, and any token that is itself a name (lenient keys: any ``_names_something``;
    strict keys: an exact alias), returns unchanged.

    ``strict`` keys only ever name a version (``version_id``, ``state.at``, ``diff.a/b``,
    ``bookmark.state``): prefixes under ``PREFIX_MIN_HEX`` refuse as too short, unknown ones as
    unknown. Lenient keys read 4+ digits and leave unknown tokens for the op."""
    m = _VID_SHAPED.fullmatch(token) if isinstance(token, str) else None
    if m is None:
        return token, None
    hexd = m.group(1)
    if len(hexd) == _FULL_HEX and hexd == hexd.lower():
        return token, None
    if len(hexd) >= PREFIX_MIN_HEX and (
            _names_something(data_dir, token) if not strict
            else alias_version_id(data_dir, token)):
        return token, None
    if len(hexd) == _FULL_HEX:
        return "v_" + hexd.lower(), None
    if len(hexd) < PREFIX_MIN_HEX:
        if not strict:
            return token, None
        return None, (400, {
            "ok": False, "stage": "request", "code": "version_prefix_short",
            "error": f"{token!r} is too short: a version id prefix needs at "
                     f"least {PREFIX_MIN_HEX} hex digits after v_"})
    prefix = "v_" + hexd.lower()
    ids = _ids_with_prefix(data_dir, prefix, PREFIX_CANDIDATES_SHOWN + 1)
    if len(ids) == 1:
        return ids[0], None
    if not ids:
        if not strict:
            return token, None
        return None, (404, {
            "ok": False, "stage": "request", "code": "unknown_version",
            "error": f"no version id starts with {token!r} on this server"})
    shown, more = ids[:PREFIX_CANDIDATES_SHOWN], len(ids) > PREFIX_CANDIDATES_SHOWN
    out = {"ok": False, "stage": "request", "code": "ambiguous_version",
           "candidates": shown,
           "error": f"{token!r} names more than one version: "
                    + ", ".join(shown) + (" and more" if more else "")
                    + "; give more hex digits"}
    if more:
        out["more"] = True
    return None, (400, out)


THINNED_KIND = "thinned"


def thinned_of(data_dir: str, vid, *, kernel: Optional[str]) -> Optional[dict]:
    """The retention log row of version ``vid``'s removal (``{t, run, by, id, item, reason, ...}``,
    from the newest ``thinned`` item retention left for it, of ``kernel``'s instance, or of any
    kernel's with ``kernel=None``) while that instance is gone, else None. A version built again
    since its removal is live, so it is never reported as thinned."""
    if not (isinstance(vid, str) and _VID_ONLY.fullmatch(vid)):
        return None
    if (version_item(data_dir, vid, kernel=kernel) if kernel is not None
            else _live(data_dir, vid)):
        return None
    # A thinned id is ``<version id>.<retention run id>``, so the index names this version's
    # few records; the listing is in publication order, which breaks a tie between equal times.
    ids = list(lookups.ids_with_prefix(data_dir, THINNED_KIND, vid + "."))
    rows = [it["meta"].get("log") for it in lookups.listed_documents(data_dir, THINNED_KIND, ids)
            if isinstance(it.get("meta"), dict)
            and (kernel is None or it.get("kernel") == kernel)]
    rows = [r for r in rows if isinstance(r, dict) and r.get("id") == vid]
    return copy.deepcopy(max(rows, key=lambda r: r.get("t") or 0)) if rows else None


def _normalize_descriptor(desc: dict) -> dict:
    """Repair capability metadata, derived and outside the immutable identity, in place, and
    return ``desc``. Every caller owns ``desc`` (freshly parsed, or a copy)."""
    out = desc
    capabilities = out.get("capabilities")
    if not isinstance(capabilities, dict):
        capabilities = {}
        out["capabilities"] = capabilities
    hashes = out.get("hashes")
    hashes = hashes if isinstance(hashes, dict) else {}
    resources = out.get("resources")
    resources = resources if isinstance(resources, dict) else {}
    has_cubin = bool(
        isinstance(hashes.get("cubin_sha256"), str)
        and hashes["cubin_sha256"]
        and isinstance(resources.get("cubin"), str)
        and resources["cubin"]
    )
    capabilities.update({
        "sass_trace": has_cubin,
        "frozen_cubin_runnable": has_cubin,
        "runnable": has_cubin,
    })
    lineage = out.get("lineage")
    lineage = lineage if isinstance(lineage, dict) else {}
    derived = (
        lineage.get("kind") == "sass-patch"
        or lineage.get("cubin_derived") is True
    )
    if derived:
        attribution = lineage.get("attribution") or out.get("attribution")
        attribution = attribution if isinstance(attribution, dict) else {}
        capabilities.update({
            "source_trace": False,
            "source_recompilable": False,
            "raw_cubin_exact": has_cubin,
            "static_sass_exact": attribution.get("sass_rows") in (
                "exact-overlay", "exact-disassembly"),
            "derived_analysis_exact": False,
        })
    else:
        capabilities.setdefault(
            "source_recompilable",
            bool(capabilities.get("source_trace")),
        )
    return out


def _missing_or_empty(path: str) -> bool:
    try:
        return os.stat(path).st_size == 0
    except OSError:
        return True


def _file_sha256(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    return sha256_file(path)


def focus_of(desc: Optional[dict]) -> Optional[list]:
    """The kernel names a version was focus-built for, else None (an immutable byte property;
    provenance stays out of the hashes-only source-build id)."""
    b = (desc or {}).get("build")
    f = b.get("focus") if isinstance(b, dict) else None
    if isinstance(f, list) and f and all(isinstance(x, str) for x in f):
        return sorted(f)
    return None


def _alias_names(artifact_file: str, aliases: Optional[Iterable[str]]) -> list:
    """The alias names one snapshot call registers (validated): by default the artifact's own
    alias and ``current:`` of the kernel that artifact names, never of a label."""
    if aliases is None:
        kernel = alias_kernel(artifact_file)
        if kernel is None:
            raise ValueError(f"artifact file {artifact_file!r} names no kernel (<name>.json)")
        return [artifact_file, _CURRENT + kernel]
    names = [aliases] if isinstance(aliases, str) else list(aliases)
    for alias in names:
        if not isinstance(alias, str) or not alias:
            raise ValueError("version aliases must be non-empty strings")
    return names


def _proven_existing(data_dir: str, artifact_file: str, cubin_path,
                     names: list, build: Optional[dict],
                     art_sha256: Optional[str] = None, tree: Optional[dict] = None) -> Optional[dict]:
    """The existing version when the files are proven its bytes and every alias names it, else
    None: ``snapshot_version``'s no-op. Exact when the artifact's sha (``art_sha256``, which its
    writer just took, else the proof of ``<name>.json``) and the cubin's proof equal the version's
    shas (an unproven cubin is hashed, it is small), every alias already names that id, the version
    is live and a ``build`` memo key is already proven for it."""
    a_sha = art_sha256 or (proven_sha(os.path.join(data_dir, artifact_file))
                           if writes_plain_artifact(data_dir) else None)
    if a_sha is None:
        return None
    c_sha = None
    if cubin_path and os.path.isfile(cubin_path):
        c_sha = proven_sha(cubin_path)
        if c_sha is None:
            pre = _stat_key(cubin_path)
            c_sha = _file_sha256(cubin_path)
            if pre is not None and c_sha:
                record_proof(cubin_path, c_sha, pre_key=pre)
    kernel = alias_kernel(artifact_file)
    stored = {n: alias_version_id(data_dir, n) for n in names}
    ids = {content_id(v) for v in stored.values()}
    if len(ids) != 1 or None in ids or kernel is None:
        return None
    vid = ids.pop()
    # every alias already names this kernel's own instance, as the snapshot would store it
    if any(v != (vid if alias_kernel(n) == kernel else instance_id(vid, kernel))
           for n, v in stored.items()):
        return None
    got = _own(data_dir, vid, kernel)
    desc = _normalize_descriptor(got["meta"]) if got is not None else None
    if not isinstance(desc, dict) or desc.get("schema") != VERSION_SCHEMA:
        return None
    h = desc.get("hashes") if isinstance(desc.get("hashes"), dict) else {}
    if h.get("artifact_sha256") != a_sha \
            or (h.get("cubin_sha256") or None) != (c_sha or None):
        return None
    for key in ("artifact", "cubin") if c_sha else ("artifact",):
        p = resource_path(data_dir, desc, key)
        if p is None or _missing_or_empty(p):
            return None
    if tree is not None and not holds_tree(data_dir, desc, tree):
        return None
    if build is not None and isinstance(build.get("memo_key"), str) \
            and build["memo_key"] and not memo_proven(data_dir, desc, build["memo_key"]):
        return None
    return desc


def _is_current_pair(data_dir: str, artifact_file: str, hashes: dict) -> bool:
    """Whether the version ``artifact_file`` names now holds exactly this artifact and cubin."""
    try:
        cur = alias_descriptor(data_dir, artifact_file)
    except items.ItemError:
        return False
    have = (cur or {}).get("hashes") or {}
    return bool(cur) and have.get("artifact_sha256") == hashes.get("artifact_sha256") \
        and (have.get("cubin_sha256") or None) == (hashes.get("cubin_sha256") or None)


def _read_current_sha(data_dir: str, artifact_file: str, art_stat) -> Optional[str]:
    """The sha of what the caller read, when ``art_stat`` is the stat key of the payload of the
    version ``artifact_file`` names and those bytes are proven that version's: by a proof kept
    for that stat key, else by hashing the decoded payload once (a tenth of the canonical
    serialization a snapshot otherwise hashes). Else None, and the snapshot hashes the artifact."""
    try:
        desc = alias_descriptor(data_dir, artifact_file)
    except items.ItemError:
        return None
    path = resource_path(data_dir, desc, "artifact") if desc else None
    want = (desc.get("hashes") or {}).get("artifact_sha256") if desc else None
    if path is None or not want or _stat_key(path) != art_stat:
        return None
    if proven_sha(path) == want:
        return want
    try:
        got = hashlib.sha256(items.read_payload(path)).hexdigest()
    except OSError:
        return None
    if got != want or _stat_key(path) != art_stat:
        return None
    record_proof(path, want, pre_key=art_stat, disk=False)
    return want


def _whole(data_dir: str, desc: dict, tree: Optional[dict] = None) -> bool:
    """Whether a version's own files are all there and not empty. An item is written whole, so a
    missing or empty file is damage, and the version is published again from the bytes at hand.
    ``tree``: the posted tree the caller holds, so an item without a whole ``tree.json`` of it is
    republished with it (a freeze of the build, which holds none, may have made it first)."""
    keys = ("artifact", "cubin") if (desc.get("hashes") or {}).get("cubin_sha256") else ("artifact",)
    return all((p := resource_path(data_dir, desc, k)) is not None and not _missing_or_empty(p)
               for k in keys) and (tree is None or holds_tree(data_dir, desc, tree))


def holds_tree(data_dir: str, desc: Optional[dict], tree: dict) -> bool:
    """Whether version ``desc``'s own item holds ``tree`` whole."""
    return _stored_tree(data_dir, desc, posted_tree.digest(tree)) is not None


def _read_cubin(cubin_path: Optional[str]) -> Tuple[Optional[bytes], Optional[str]]:
    """The cubin's bytes and their sha256, read once: the item holds exactly the bytes hashed."""
    if not cubin_path or not os.path.isfile(cubin_path):
        return None, None
    data = read_bytes_nofollow(cubin_path)
    return data, hashlib.sha256(data).hexdigest()


def _note_memo_key(data_dir: str, stored: dict, build: Optional[dict], kernel: str) -> None:
    """A build of an existing version's exact bytes under another key: note that key beside the
    version (normal mode), so the memo replays it. First provenance wins, and a key is noted only
    for a build of the same focus."""
    key = (build or {}).get("memo_key")
    if not (isinstance(key, str) and key) or memo_proven(data_dir, stored, key):
        return
    blk = stored.get("build")
    if isinstance(blk, dict) and sorted(build.get("focus") or []) != sorted(blk.get("focus") or []):
        return
    iid = _item_id(stored)
    if iid is None:
        return
    try:
        items.publish(data_dir, MEMO_KIND, _memo_id(key, iid),
                      {"memo_key": key, "version_id": stored["id"],
                       "focus": sorted(build.get("focus") or [])},
                      kernel=kernel, owner=(KIND, iid))
    except items.ItemExists:
        pass                                # another build noted it first


def _publish_version(data_dir: str, desc: dict, *, iid: str, kernel: str, created_ns: int,
                     art_canonical: bytes, cubin: Optional[bytes],
                     patch: Optional[Tuple[dict, int]], replace: bool,
                     guard=None, tree: Optional[dict] = None) -> Tuple[dict, str]:
    """Publish one version item under item id ``iid``: its artifact, cubin and patch slice, with
    ``meta.resources`` holding references to them -> ``(the stored descriptor, the publication's
    directory name)``. ``guard`` may refuse under the store's lock (``items.stage``)."""
    # Stage prepares bytes without a global lock and publishes its namespace/index together.
    with items.stage(data_dir, KIND, iid, desc, kernel=kernel, created_ns=created_ns,
                     replace=replace, guard=guard) as st:
        # gzip-encoded under its usual name, a tenth of the JSON's size: every reader decodes it
        # (items.read_payload), and the descriptor's sha stays the decoded bytes'
        # Past items.DECODED_MAX every reader refuses a gzip file as damaged, so it stays plain.
        big = len(art_canonical) > items.DECODED_MAX
        st.add(ARTIFACT_FILE, art_canonical if big else items.gzip_bytes(art_canonical))
        resources = desc["resources"]
        resources["artifact"] = st.ref(ARTIFACT_FILE)
        if cubin is not None:
            st.add(CUBIN_FILE, cubin)
            resources["cubin"] = st.ref(CUBIN_FILE)
        if patch is not None:
            stack, pid = patch
            # copies of the dicts on the way to the one field set here, so the caller's stack is left as it
            # was: a deep copy of every record cost 0.64 s of a 6-kernel patch's snapshot
            patches = dict(stack["patches"])
            patches[str(pid)] = dict(patches[str(pid)], version_id=desc["id"])
            stack = dict(stack, patches=patches)
            st.add(PATCH_FILE, json.dumps(stack, indent=1, sort_keys=True).encode("utf-8"))
            resources["patch"] = st.ref(PATCH_FILE)
        if tree is not None:
            st.add(TREE_FILE, items.gzip_bytes(posted_tree.encode(tree)))
            resources["tree"] = st.ref(TREE_FILE)
        st.meta.clear()
        st.meta.update(copy.deepcopy(desc))
    return desc, st.name


def snapshot_version(data_dir: str, art: dict, *, artifact_file: str,
                     label: Optional[str] = None,
                     index_entry: Optional[dict] = None,
                     cubin_path: Optional[str] = None,
                     lineage: Optional[dict] = None,
                     build: Optional[dict] = None,
                     origin: Optional[dict] = None,
                     aliases: Optional[Iterable[str]] = None,
                     art_canonical: Optional[bytes] = None,
                     art_sha256: Optional[str] = None,
                     reuse_proven: bool = False,
                     art_stat=None,
                     patch: Optional[Tuple[dict, int]] = None,
                     created_ns: Optional[int] = None,
                     tree: Optional[dict] = None,
                     picker_row: Optional[dict] = None) -> dict:
    """Publish immutable bytes for one kernel while its continuous family lease is held.

    New IDs bind the logical kernel and complete content identity. A same-kernel carried
    version retains its original public ID when the complete identity agrees. ``art_sha256`` is
    the sha of ``art_canonical`` when its writer already took it, for the no-op check. ``tree``:
    the posted tree a files build sent, stored as the item's ``tree.json``; the artifact must carry
    its digest (posted_tree.py). ``picker_row``: the kernel's new picker row (None: none), which a
    new version writes in the transaction of its aliases and then empties; a version that was
    there already leaves it to the caller (catalog_heads.put_picker_row).
    """
    from . import catalog_heads
    if tree is not None and (not isinstance(art, dict)
                             or art.get("posted_tree") != posted_tree.digest(tree)):
        raise ValueError("the posted tree is not the one the artifact names")
    picker = None if picker_row is None else catalog_heads.picker_head(picker_row)
    if picker is not None and picker[0][0] != alias_kernel(artifact_file):    # its head's kernel
        raise ValueError("a snapshot writes only its own kernel's picker row")
    # the serve's refine recipe (pipeline.build_artifact) names host paths, and a version is
    # shared between hosts: whichever caller snapshots the artifact, it is never stored
    art.pop("_split_refine", None)
    # lineage changes identity, build/origin provenance does not
    names = _alias_names(artifact_file, aliases)
    if alias_kernel(artifact_file) is None:
        raise ValueError(f"artifact file {artifact_file!r} names no kernel (<name>.json)")
    _by_kernel({n: None for n in names})        # every alias names its kernel, before any write
    if reuse_proven and lineage is None:
        if art_sha256 is None and art_stat is not None:
            art_sha256 = _read_current_sha(data_dir, artifact_file, art_stat)
        with stages.span("persist:snapshot:proven"):
            hit = _proven_existing(data_dir, artifact_file, cubin_path,
                                   names, build, art_sha256, tree=tree)
        if hit is not None:
            stages.note(snapshot="proven")
            return hit
    with stages.span("persist:snapshot:hash"):
        pre_c = _stat_key(cubin_path) if cubin_path else None
        cubin, cubin_sha = _read_cubin(cubin_path)
        # the bytes the id hashes are the ones stored, so a reader proves them by their own sha
        # without the canonical dump a parse would need
        if art_canonical is None:
            art_canonical = _canonical(art)
        desc = version_descriptor(
            art, artifact_file=artifact_file, label=label,
            index_entry=index_entry, cubin_sha256=cubin_sha,
            art_canonical=art_canonical)
        # A build records its cubin's sha in its artifact, so an artifact beside another cubin (or
        # none) is a pair no build made: a half-landed build, or a cubin a failed save could not
        # put back. A build or a read that freezes the current build never publishes it, unless the
        # kernel's current version already is that pair (a carried-over version saved without its
        # cubin).
        named = art.get("cubin_sha256") if isinstance(art, dict) else None
        if reuse_proven and lineage is None and named and named != cubin_sha \
                and not _is_current_pair(data_dir, artifact_file, desc["hashes"]):
            raise items.ItemError(
                "cubin_mismatch", f"the cubin on disk of kernel {alias_kernel(artifact_file)} is not "
                "the one its artifact was built with, so it is no build to save; build it again")
        if reuse_proven and art_stat is not None:
            record_proof(os.path.join(data_dir, artifact_file),
                         desc["hashes"]["artifact_sha256"], pre_key=art_stat)
            if cubin_sha and pre_c is not None:
                record_proof(cubin_path, cubin_sha, pre_key=pre_c)
    if build is not None:
        desc["build"] = copy.deepcopy(build)
    if origin is not None:
        desc["origin"] = copy.deepcopy(origin)
    if lineage is not None:
        desc["lineage"] = copy.deepcopy(lineage)
        identity = json.dumps(
            {"base_version_id": desc["id"], "lineage": desc["lineage"]},
            sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False).encode("utf-8")
        desc["id"] = "v_" + hashlib.sha256(identity).hexdigest()[:24]

        # exact derived attribution certifies neither source tracing nor analyses
        if lineage.get("kind") == "sass-patch" or \
                lineage.get("cubin_derived") is True:
            attribution = lineage.get("attribution")
            if isinstance(attribution, dict):
                desc["attribution"] = copy.deepcopy(attribution)
            sass_rows = (attribution or {}).get("sass_rows")
            desc["capabilities"].update({
                "source_trace": False,
                "source_recompilable": False,
                "sass_trace": bool(cubin_sha),
                "frozen_cubin_runnable": bool(cubin_sha),
                "runnable": bool(cubin_sha),
                "static_sass_exact": sass_rows in (
                    "exact-overlay", "exact-disassembly"),
                "raw_cubin_exact": bool(cubin_sha),
                "derived_analysis_exact": False,
            })
    desc["resources"]["original_artifact"] = artifact_file
    kernel = artifact_of(desc)
    legacy_id = desc['id']
    desc['id'] = _kernel_id(kernel, desc)
    carried = _own(data_dir, legacy_id, kernel)
    # a slim carried version is made whole under its own id below, as a damaged one is not
    if (carried is not None and _identity(carried['meta']) == _identity(desc)
            and (_whole(data_dir,carried['meta']) or is_slim(carried['meta']))):
        desc['id'] = legacy_id
    vid = desc['id']
    created_ns = created_ns or items.current_clock() or time.time_ns()
    def guard():
        if not items.heads.alive(data_dir, kernel):
            raise items.ItemError('kernel_gone', f'kernel {kernel!r} was removed before its version was published')
    with items.heads.kernel_write(data_dir, kernel):
        existing = _own(data_dir, vid, kernel)
        whole = existing is not None and _whole(data_dir, existing['meta'], tree=tree)
        if not whole and existing is not None and is_slim(existing['meta']) and tree is None:
            # a build that made a slim version's bytes again makes the same item whole, its times and children kept
            restored = _unslim(data_dir, existing, art_canonical)
            if restored is None:
                # never the replacing publish below, which would drop its children and reset its times
                raise items.ItemError("slim_restore", f"version {vid} is kept slim and could not be made whole "
                                                      "just now; build it again")
            existing, whole = restored, True
        if whole:
            stored = _normalize_descriptor(existing['meta'])
            _note_memo_key(data_dir, stored, build, kernel)
        else:
            # New kernel-bound IDs have exactly one owner. The legacy suffix is used only
            # when repairing an already carried same-kernel publication.
            iid = existing['id'] if existing is not None else vid
            stored, _publication = _publish_version(data_dir, desc, iid=iid, kernel=kernel,
                created_ns=created_ns, art_canonical=art_canonical, cubin=cubin,
                patch=patch, replace=existing is not None, guard=guard, tree=tree)
        exact = instance_of(stored)
        moves = {name: vid if alias_kernel(name) == kernel else exact for name in names}
        with items.heads.preparing(data_dir, {kernel, *_by_kernel(moves)}):
            guard()
            # a new version writes the picker row with its aliases, its ns taken as it writes them
            picker_heads = {} if whole or picker is None else {
                picker[0]: dict(picker[1], ns=time.time_ns())}
            set_aliases(data_dir, moves, guard=guard, head_documents=picker_heads)
        if picker_heads:
            picker_row.clear()
        return copy.deepcopy(stored)


# ---- the catalog, as readers see it -----------------------------------------------------------

def load_catalog(data_dir: str) -> dict:
    """An explicit whole-catalog adapter; named callers use catalog_versions instead."""
    return views.document(data_dir,'vindex')


def catalog_versions(data_dir, *, artifacts=None, vids=(), state=False):
    """Catalog rows for selected artifacts/content ids, preserving its representative choice.

    The plain-id instance wins; otherwise the newest live instance wins. Only the requested
    descriptors and their actual same-content instances are read from indexed publications.
    """
    from .items import history_keys
    ids = history_keys.versions_for_artifacts(data_dir, artifacts, state=state) if artifacts is not None else ()
    candidates = lookups.listed_documents(data_dir, KIND, ids)
    content = {value for value in vids if isinstance(value, str) and value}
    content.update(doc['meta']['id'] for doc in candidates if isinstance(doc['meta'].get('id'), str))
    documents = lookups.listed_documents(data_dir, KIND, history_keys.instances_of(data_dir, content))
    chosen = {}
    for doc in documents:
        cid = doc['meta'].get('id')
        if not isinstance(cid, str):
            continue
        previous = chosen.get(cid)
        if doc['id'] == cid or previous is None or previous['id'] != cid:
            chosen[cid] = doc
    return [_normalize_descriptor(copy.deepcopy(doc['meta'])) for doc in sorted(chosen.values(),
            key=lambda doc: (doc.get('published_ns') or 0, doc['id']))]


_SOURCE_KEY = b'"orig_source"'
_SOURCE_VALUE = re.compile(rb'"orig_source"\s*:\s*("(?:[^"\\]+|\\.)*")')


def _source_of(raw: bytes, desc: dict) -> Optional[dict]:
    """``{"orig_source": text}`` from a proven artifact's bytes with no parse, else None and the
    caller parses them. A descriptor's ``stats`` marks an artifact whose own ``orig_source`` was a
    non-empty text, so :func:`_source_sha` hashed that text, unless it is an import, whose hash is of
    a JSON list. A string under any ``orig_source`` key that has that sha256 and is no JSON list is
    therefore exactly that text. The first key goes first, since ``dump_json`` writes ``orig_source``
    ahead of the file headers, then the rest from the end, where canonical bytes keep it."""
    stats = desc.get("stats")
    want = (desc.get("hashes") or {}).get("source_sha256")
    if not (isinstance(stats, dict) and isinstance(stats.get("source_lines"), int) and want):
        return None
    first = raw.find(_SOURCE_KEY)
    at, keys = len(raw), [first] if first >= 0 else []
    while (at := raw.rfind(_SOURCE_KEY, 0, at)) > first:
        keys.append(at)
    for at in keys:
        found = _SOURCE_VALUE.match(raw, at)
        try:
            text = json.loads(found.group(1)) if found else ""
            if text[:1] not in ("", "[") and _source_sha({"orig_source": text}) == want:
                return {"orig_source": text}
        except ValueError:                       # bytes not UTF-8 JSON, or a lone surrogate: the caller parses
            return None
    return None


#: what a reader of a version may need of its artifact (resolve_snapshot's ``need``)
_NEEDS = ("artifact", "source", "proof", "bytes")


def resolve_snapshot(data_dir: str, token: str,
                     require_cubin: bool = True, *, kernel: Optional[str],
                     need: str = "artifact") -> Tuple[Optional[dict], Union[dict, bytes, None]]:
    """``(descriptor, artifact)`` for an immutable id or alias, else Nones; ``require_cubin=False``
    proves the artifact alone (a source reader needs no frozen cubin). An alias resolves through
    its own kernel's heads, exactly; a version id as :func:`version_item` reads it for ``kernel``
    (the asking kernel, or None for a token with none to ask for). ``need`` is what the caller reads
    of the artifact: ``"source"`` only ``orig_source``, so the artifact returned may hold that key
    alone (:func:`_source_of`), ``"proof"`` nothing, so it may be empty, and ``"bytes"`` its JSON, so
    it may be the stored bytes themselves when they are its canonical bytes."""
    if need not in _NEEDS:
        raise ValueError(f"need must be one of {_NEEDS}, not {need!r}")
    if alias_version_id(data_dir, token) is not None:
        got = _alias_item(data_dir, token)
        desc = _normalize_descriptor(got["meta"]) if got is not None else None
    else:
        desc = descriptor_of(data_dir, token, kernel=kernel)
    if desc is None:
        return None, None
    if desc.get("schema") != VERSION_SCHEMA:
        return desc, None
    hashes = desc.get("hashes")
    if not isinstance(hashes, dict):
        return desc, None
    if desc.get('id') not in (*_legacy_ids(desc), _kernel_id(artifact_of(desc), desc)):
        return desc, None
    if is_slim(desc):
        # a slim version keeps its cubin, and its seed holds its source; a build makes its artifact again, so a
        # reader of the artifact gets None and says so (slim_refusal)
        src = _seed_source(seed_of(data_dir, desc)) if need in ("source", "proof") else None
        if src is None:
            return desc, None
        art = {"orig_source": src} if need == "source" else {}
    else:
        path = resource_path(data_dir, desc, "artifact")
        if path is None:
            return desc, None
        want_art = hashes.get("artifact_sha256")
        pre = _stat_key(path)
        known = bool(want_art) and pre is not None and proven_sha(path) == want_art
        if known and need == "proof":
            art = {}                       # a kept proof answers for the bytes, so they are not read
        else:
            art = _proven_payload(path, want_art, pre, known, desc, need)
            if art is None:
                return desc, None
    cubin_sha = hashes.get("cubin_sha256")
    if cubin_sha and require_cubin:
        cubin_path = resource_path(data_dir, desc, "cubin")
        if cubin_path is None:
            return desc, None
        if proven_sha(cubin_path) != cubin_sha:
            pre_c = _stat_key(cubin_path)
            if _file_sha256(cubin_path) != cubin_sha:
                return desc, None
            if pre_c is not None:
                record_proof(cubin_path, cubin_sha, pre_key=pre_c, disk=False)
    return desc, art


def _proven_payload(path: str, want_art: Optional[str], pre, known: bool, desc: dict,
                    need: str) -> Union[dict, bytes, None]:
    """The artifact stored at ``path``, as :func:`resolve_snapshot` reads it for ``need``, once its
    bytes are proven to hash to ``want_art``, else None. ``known`` says a kept proof named that sha
    for the file as ``pre`` found it."""
    try:
        raw = items.read_payload(path)
    except (OSError, ValueError):
        return None
    known = known and pre == _stat_key(path)
    # A build stores the canonical bytes, so their own sha proves them, and hashlib frees the
    # interpreter lock while it hashes. The parse and canonical dump it spares held that lock for 8 s
    # on a 193 MiB artifact, which stalled every request when the serve read a version.
    # A known proof may be of bytes stored another way, which only a "bytes" read must tell apart.
    canonical = bool(want_art) and (need == "bytes" or not known) \
        and hashlib.sha256(raw).hexdigest() == want_art
    proven = known or canonical
    art = (None if not proven else {} if need == "proof" else _source_of(raw, desc) if need == "source"
           else raw if need == "bytes" and canonical else None)
    if art is None:
        try:
            art = json.loads(raw)
        except ValueError:
            return None
        if not proven and _sha(art) != want_art:
            return None
    if not known and pre is not None:
        # Never park an old SHA under a post-replacement identity.
        record_proof(path, want_art, pre_key=pre, disk=False)
    return art


def current_artifact_path(data_dir, filename, rows=None):
    """Resolve an ordinary current artifact through its authoritative working head.

    Mutable artifacts are build outputs. They can be ahead of a NORMAL head commit
    after power loss, so a normal reader uses the immutable payload the head names.
    Explicit fast/focus drafts retain their separate build-phase contracts.
    """
    return _current_artifact(data_dir, filename, rows)[0]


def _current_artifact(data_dir, filename, rows=None):
    """``(path, descriptor, own)``: :func:`current_artifact_path`, the descriptor of the version whose
    payload it is and where that payload's own file is below ``data_dir`` (:func:`_resource_file`), or
    Nones for a file outside the store's versions."""
    raw = os.path.join(data_dir,filename)
    if not os.path.isfile(os.path.join(data_dir,items.FORMAT_FILE)):
        return raw, None, None
    if filename.endswith(".fast.json"):
        return raw, None, None
    kernel = alias_kernel(filename)
    from .names import is_reserved_name
    if kernel is None or is_reserved_name(kernel) or filename != kernel+'.json':
        return raw, None, None
    got = items.with_rows(_alias_item, data_dir, filename, rows=rows)
    if got is None:
        if not os.path.lexists(raw):
            raise FileNotFoundError(errno.ENOENT, 'No committed artifact is available', raw)
        raise items.ItemError('current_unavailable',f'kernel {kernel!r} has no committed working version')
    frozen, own = items.with_rows(_resource_file, data_dir, got['meta'], 'artifact', rows=rows)
    if frozen is None:
        raise items.ItemError('current_unavailable',f'kernel {kernel!r} has no available committed artifact payload')
    return frozen, got['meta'], own


# ---- the current artifact: one reader, one writer ---------------------------------------------
#
# In a data directory with an item store, a kernel's current artifact is the payload of the version
# its ``<name>.json`` alias names, and a build writes nothing else: each build used to write the
# whole artifact twice. A data directory without a store (a CLI run, a bare
# fixture) has no versions, so its builds still write ``<name>.json``. Code never builds the path
# itself but asks these functions, and studio/kernelscope/tests/test_artifact_paths_ratchet.py
# counts the hand-built paths that are left.

def artifact_path(data_dir: str, name: str, rows=None) -> str:
    """The file that holds kernel ``name``'s current artifact: its working version's payload, or
    ``<name>.json`` in a data directory without an item store. The bytes may be gzip-encoded, so
    read them with :func:`read_artifact_bytes`, :func:`read_artifact` or ``artifact_parse.load``,
    never with a plain ``open``. Raises FileNotFoundError when the kernel has no current artifact,
    a store kernel without a committed version included. ``rows`` as :func:`artifact_paths` reads
    them."""
    return _artifact_path(data_dir, name, rows)[0]


def _artifact_path(data_dir: str, name: str, rows=None, root=None):
    """``(path, descriptor)``: :func:`artifact_path`, and the descriptor of the version it is the payload
    of when ``path`` is that version's own file, else None: a file outside the store's versions, or a link
    standing in the item's file (the store makes none), whose bytes the descriptor does not describe.
    ``root`` is the real path of ``data_dir`` when :func:`artifact_paths` resolved it once for all."""
    raw = os.path.join(data_dir, name + ".json")
    try:
        path, desc, own = items.with_rows(_current_artifact, data_dir, name + ".json", rows=rows)
    except items.ItemError as e:
        raise FileNotFoundError(errno.ENOENT, str(e), raw) from e
    if not os.path.isfile(path):
        raise FileNotFoundError(errno.ENOENT, "No current artifact", path)
    # the data directory's own file, never a link out of it (a share sends it off the box). A version's own
    # payload path is already real (_resource_file), so only another file is resolved here.
    root = os.path.realpath(data_dir) if root is None else root
    if os.path.commonpath((path if own is not None else os.path.realpath(path), root)) != root:
        raise FileNotFoundError(errno.ENOENT, "The artifact is outside the data directory", path)
    return path, (desc if own is not None and path == os.path.join(root, own) else None)


def artifact_paths(data_dir: str, names, root=None) -> Tuple[dict, dict, dict]:
    """``(paths, stored, descriptors)`` for kernels ``names``: each one's :func:`artifact_path` or None,
    resolved afresh with all its checks, the version its alias stores, and the descriptor of the version
    each path is the own payload file of (:func:`_artifact_path`, else None), from the same read. The
    rows come in bulk: their aliases heads in one query, then every version row of the content ids those
    name in another, in one read snapshot that ends before this returns. A store error in that read
    resolves each kernel on its own instead, as a listing did before, so one unreadable row is skipped
    and the others listed; ``stored`` is then empty, and a reader asks each alias itself. ``root`` is the
    real path of ``data_dir`` the caller resolved for this answer, else it is resolved here, once for
    every kernel."""
    names = list(names)
    root = os.path.realpath(data_dir) if root is None else root
    try:
        return _artifact_paths_bulk(data_dir, names, root)
    except items.ItemError:
        paths, descriptors = _each_artifact_path(data_dir, names, root)
        return paths, {}, descriptors


def _each_artifact_path(data_dir: str, names: list, root: str, rows=None) -> Tuple[dict, dict]:
    paths, descriptors = {}, {}
    for n in names:
        try:
            paths[n], descriptors[n] = _artifact_path(data_dir, n, rows=rows, root=root)
        except OSError:
            paths[n] = descriptors[n] = None
    return paths, descriptors


def _artifact_paths_bulk(data_dir: str, names: list, root: str) -> Tuple[dict, dict, dict]:
    with items.reading(data_dir) as db:
        nested = db.in_transaction
        if not nested:
            # nothing in this window may write: a write here becomes a savepoint the rollback discards
            db.execute("BEGIN")             # the rows and the resolutions from one snapshot
        try:
            rows = lookups.Prefetched(data_dir)
            kernels = {alias_kernel(n + ".json") for n in names}
            rows.read_heads("aliases", [k for k in kernels if k and items.family.kernel_ok(k)])
            stored = {n: alias_version_id(data_dir, n + ".json", rows=rows) for n in names}
            rows.read_prefixes(KIND, {content_id(v) for v in stored.values()} - {None})
            paths, descriptors = _each_artifact_path(data_dir, names, root, rows)
            return paths, stored, descriptors
        finally:
            if not nested:
                db.rollback()


def read_artifact_bytes(data_dir: str, name: str) -> bytes:
    """Kernel ``name``'s current artifact as the JSON bytes it was written as (decoded)."""
    return items.read_payload(artifact_path(data_dir, name))


def read_artifact(data_dir: str, name: str) -> dict:
    """Kernel ``name``'s current artifact, parsed afresh, so the caller may change it. A reader that
    only reads, and may meet a big artifact, shares one parse through ``artifact_parse.load``."""
    return json.loads(read_artifact_bytes(data_dir, name))


def has_artifact(data_dir: str, name: str) -> bool:
    """Whether a reader finds a current artifact for kernel ``name`` (see :func:`artifact_path`)."""
    try:
        artifact_path(data_dir, name)
    except (OSError, ValueError):
        return False
    return True


def artifact_claimed(data_dir: str, name: str) -> bool:
    """Whether a kernel's artifact holds the name ``name``, readable or not: its alias names a
    version, or a ``<name>.json`` is on disk. A check that a name is free uses this one, so a kernel
    whose version cannot be read right now still keeps its name."""
    if os.path.lexists(os.path.join(data_dir, name + ".json")):
        return True
    try:
        return alias_version_id(data_dir, name + ".json") is not None
    except items.ItemError:
        return True             # a head that cannot be read still holds its name


def writes_plain_artifact(data_dir: str) -> bool:
    """Whether a build in ``data_dir`` writes ``<name>.json``: only without an item store, where no
    version holds the artifact."""
    return not os.path.isfile(os.path.join(data_dir, items.FORMAT_FILE))


def restore_current_cubin(data_dir: str, name: str, dest: str) -> None:
    """Put kernel ``name``'s current version's cubin back at ``dest``, the work directory's cubin,
    after a build or import swapped in a cubin it then saved no version for; a kernel with no
    current version (or one without a cubin) is left with none. A reader then finds the current
    version and its own cubin together, never an artifact beside a cubin of no version, and a read
    that freezes the current build reuses that version rather than publishing a cubin-less copy."""
    from rsi_core.io import atomic_write_bytes
    try:
        desc = alias_descriptor(data_dir, name + ".json")
    except items.ItemError:
        desc = None
    frozen = resource_path(data_dir, desc, "cubin") if desc else None
    sha = ((desc or {}).get("hashes") or {}).get("cubin_sha256")
    blob = None
    if frozen and sha:
        with contextlib.suppress(OSError):
            blob = read_bytes_nofollow(frozen)
    if blob is None or hashlib.sha256(blob).hexdigest() != sha:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(dest)
        return
    try:
        atomic_write_bytes(dest, blob, fsync=False)
    except OSError:
        # a full disk: the unsaved build's cubin must not stay, so the kernel keeps none
        with contextlib.suppress(FileNotFoundError):
            os.unlink(dest)
        return
    record_proof(dest, sha)


def retire_plain_artifact(data_dir: str, name: str) -> None:
    """Remove the ``<name>.json`` that an older build wrote beside its version, and its byte
    proof, once a newer version is current, so that no reader finds the stale copy. A proof kept in
    memory goes stale by itself, since it is keyed to the file's stat identity."""
    if writes_plain_artifact(data_dir):
        return
    path = os.path.join(data_dir, name + ".json")
    for p in (path, _proof_sidecar(path)):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(p)


def is_cubin_derived(desc: Optional[dict]) -> bool:
    """Whether version ``desc``'s cubin was made from another cubin (a SASS patch, a text edit, a
    reschedule) rather than compiled from its source, as its lineage records it."""
    lin = (desc or {}).get("lineage")
    lin = lin if isinstance(lin, dict) else {}
    return lin.get("kind") == "sass-patch" or lin.get("cubin_derived") is True


def holder_of(data_dir: str, desc: dict) -> Optional[str]:
    """The kernel holding the version item whose cubin descriptor ``desc`` names, the bytes a run
    of it runs, else artifact_of(desc). The two agree for every instance a build or a carry-over
    makes, but an instance a pack brought, or one copied by hand, may name another kernel's
    artifact; its bytes are judged in the kernel that holds them (verifications.judge), where the
    backfill recorded what its slice held."""
    res = desc.get("resources") if isinstance(desc, dict) else None
    ref = res.get("cubin") if isinstance(res, dict) else None
    parts = ref.split("/") if isinstance(ref, str) else []
    if len(parts) > 3 and parts[:2] == ["items", KIND]:
        try:
            got = items.get(data_dir, KIND, parts[2].split("@", 1)[0])
        except items.ItemError:
            got = None
        if isinstance(got, dict) and isinstance(got.get("kernel"), str) and got["kernel"]:
            return got["kernel"]
    return artifact_of(desc) if isinstance(desc, dict) else None


def artifact_of(desc: dict) -> Optional[str]:
    """The artifact name a version descriptor belongs to; a focus build's
    ``<name>.focus-<tok>.json`` belongs to ``<name>``."""
    resources = desc.get("resources")
    f = resources.get("original_artifact") if isinstance(resources, dict) else None
    if not (isinstance(f, str) and f):
        return None
    stem = f[:-5] if f.endswith(".json") else f
    i = stem.find(".focus-")
    return stem[:i] if i > 0 else stem


# ---- slim versions ----------------------------------------------------------------------------
#
# Past the keep-all window, version retention keeps an old version slim (retention.py), so old
# versions take as little storage as possible while they can still be computed again in full. Its item keeps its frozen
# cubin, so its machine code never has to be made again, and its seed, the source and build settings a build reads,
# in place of its artifact: the listing and analyses, which a build of the seed makes again. Work from here builds it
# (serve/checkout_ops.py). When that build makes the artifact's bytes again, the same item is made whole, with its
# id, times and children (snapshot_version, _unslim); when today's code or settings make another listing of the same
# cubin, the build is a new version and this one stays slim.

#: what a slim version keeps of its artifact, besides each file's path and source: what Work from here reads to build
#: the source again (serve/checkout_ops.py:_state_of and _frozen_body) and the marks of the build's mode (is_verbatim)
SEED_KEYS = ("schema", "kernel", "arch", "ptxas_opt", "nvcc_flags", "lineinfo_mode", "orig_source", "origin",
             "compiled", "verbatim", "quick", "verify_mode", "verify_scope", "inline_sass", "unroll1", "cubin_sha256")
#: what a reader of a slim version's artifact is told, the page's words for it among them
SLIM_NOTE = "Kept slim: Work from here rebuilds it."
#: an artifact that decodes past this stays whole: slimming parses it on the serve's retention thread, and a parse
#: holds the interpreter lock
SLIM_PARSE_MAX = 16 << 20
#: the split a build request without a ``split`` object records (serve/buildmemo.split_record), the only one Work
#: from here's rebuild sends (serve/checkout_ops._frozen_body)
DEFAULT_SPLIT = {"mode": "files", "builtin_reads": True}


class KeepsWhole(Exception):
    """Why a version :func:`slimmable` names keeps its artifact after all, which its artifact shows."""


def is_slim(desc: Optional[dict]) -> bool:
    """Whether version ``desc`` is kept slim (its ``slim`` record): a build makes its artifact again."""
    return isinstance((desc or {}).get("slim"), dict)


def slim_error(desc: dict) -> str:
    """What a reader of slim version ``desc``'s artifact is told, from every route."""
    return (f"{SLIM_NOTE} Version {desc.get('id')} keeps its source, build settings and cubin. Building them again "
            "makes its listing, the same one while the toolchain, the kernel's settings and KernelScope's listing code "
            "are those that built it.")


def slim_refusal(desc: dict) -> Tuple[int, dict]:
    """The reply to a request for a slim version's artifact, the same from every route."""
    return 409, {"ok": False, "stage": "request", "code": "slim", "version": desc.get("id"),
                 "error": slim_error(desc)}


def slimmable(desc: Optional[dict]) -> bool:
    """Whether version ``desc`` may be kept slim, by its descriptor: a build of one source and nothing else, with its
    frozen cubin, which Work from here builds again from that source and its recorded settings. A derived version (a
    SASS patch, an edit, inline SASS), a variant, an import, a focus build, a tree build, a build that read files
    beside its source and one that asked for split settings Work from here does not send (or recorded none) keep
    their files, because their bytes come from more than the seed and that rebuild."""
    if not isinstance(desc, dict) or desc.get("schema") != VERSION_SCHEMA or is_slim(desc):
        return False
    lin = desc.get("lineage") if isinstance(desc.get("lineage"), dict) else {}
    res = desc.get("resources") if isinstance(desc.get("resources"), dict) else {}
    build = desc.get("build") if isinstance(desc.get("build"), dict) else None
    return (lin.get("kind") == "source-build" and not lin.get("parent_id") and not is_cubin_derived(desc)
            and (desc.get("capabilities") or {}).get("source_recompilable") is True
            and bool((desc.get("hashes") or {}).get("cubin_sha256")) and bool(res.get("artifact"))
            and bool(res.get("cubin")) and not res.get("patch") and not res.get("tree")
            and build is not None and focus_of(desc) is None and not build.get("beside")
            and not build.get("beside_unknown") and build.get("include_dirs") is None
            and build.get("split") == DEFAULT_SPLIT)


def seed_of(data_dir: str, desc: Optional[dict]) -> Optional[dict]:
    """A slim version's seed (:data:`SEED_KEYS` of its artifact, and each file's path and source), proven by the
    sha256 its ``slim`` record keeps, else None."""
    if not is_slim(desc):
        return None
    path = resource_path(data_dir, desc, "seed")
    try:
        raw = items.read_payload(path) if path else None
        seed = json.loads(raw) if raw is not None and \
            hashlib.sha256(raw).hexdigest() == desc["slim"].get("seed_sha256") else None
    except (OSError, ValueError):
        return None
    return seed if isinstance(seed, dict) else None


def _seed_source(seed: Optional[dict]) -> Optional[str]:
    """A seed's source text: its own ``orig_source``, else its one file's, as Work from here reads it."""
    files = (seed or {}).get("files") or []
    src = (seed or {}).get("orig_source") or (files[0].get("orig_source") if files else None)
    return src if isinstance(src, str) and src else None


def slim(data_dir: str, iid: str, *, guard=None) -> Optional[int]:
    """Keep version item ``iid`` slim: its seed in place of its artifact, its cubin kept, and a ``slim`` record in its
    descriptor of when, the seed's sha256 and the stored bytes that went. ``guard`` is asked inside the swap's
    transaction (items.rewrite), as retention's final check -> the bytes freed, or None when the item is not
    :func:`slimmable`, changed meanwhile or failed ``guard``. Raises :class:`KeepsWhole` when its artifact shows it
    must stay whole: unproven, past :data:`SLIM_PARSE_MAX`, more than one source or one of another name, a
    forced-unroll rewrite, line-info files or verified kernels chosen, or no source. The caller holds the item's
    kernel family (retention._slim_kept)."""
    found = items.locate(data_dir, KIND, iid)
    desc = found[1].get("meta") if found is not None else None
    if not slimmable(desc):
        return None
    path, want = resource_path(data_dir, desc, "artifact"), desc["hashes"].get("artifact_sha256")
    if not path or not want:
        return None
    if items.payload_exceeds(path, SLIM_PARSE_MAX):
        raise KeepsWhole(f"its artifact decodes past {SLIM_PARSE_MAX >> 20} MiB")
    art = _proven_payload(path, want, _stat_key(path), False, desc, "artifact")
    if not isinstance(art, dict) or art.get("origin") == "import":
        raise KeepsWhole("its artifact is not proven its bytes, or is an import")
    files = art.get("files") or []
    unroll = art.get("unroll1") if isinstance(art.get("unroll1"), dict) else {}
    if len(files) > 1 or not all(isinstance(f, dict) for f in files) \
            or (files and files[0].get("path") not in (None, f"{artifact_of(desc)}.cu")):
        raise KeepsWhole("it was built from more than one source, or one of another name")
    if unroll.get("enabled") and any(unroll.get(k, 1) for k in
                                     ("applied", "rewritten", "files_applied", "files_rewritten")):
        raise KeepsWhole("it compiled a forced-unroll rewrite of its source, which the seed would not hold")
    if art.get("lineinfo_files") or art.get("verify_scope", "all") != "all":
        # request settings Work from here's rebuild does not send (checkout_ops._frozen_body)
        raise KeepsWhole("its build chose the files whose line info wins, or the kernels it verified")
    seed = {k: art[k] for k in SEED_KEYS if k in art}
    if files:
        seed["files"] = [{k: f[k] for k in ("path", "orig_source") if k in f} for f in files]
    eq = art.get("equivalence")
    if isinstance(eq, dict) and isinstance(eq.get("note"), str):
        seed["equivalence"] = {"note": eq["note"]}     # is_verbatim's mark for a build from before ``verbatim``
    if not _seed_source(seed):
        raise KeepsWhole("its artifact holds no source")
    raw = _canonical(seed)
    stored = items.gzip_bytes(raw)
    gone = found[1]["files"].get(ARTIFACT_FILE, 0)
    meta = copy.deepcopy(desc)
    meta["resources"].pop("artifact", None)
    meta["resources"]["seed"] = items.ref(KIND, iid, SEED_FILE)
    meta["slim"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "seed_sha256": hashlib.sha256(raw).hexdigest(), "freed": {ARTIFACT_FILE: gone}}
    if not items.rewrite(data_dir, KIND, iid, os.path.basename(found[0]), _normalize_descriptor(meta),
                         drop={ARTIFACT_FILE}, add={SEED_FILE: stored}, guard=guard):
        return None
    return max(0, gone - len(stored))


def _unslim(data_dir: str, existing: dict, art_canonical: bytes) -> Optional[dict]:
    """Make slim version item ``existing`` whole from a build that made its artifact's bytes again (its cubin is
    kept): the artifact, stored as _publish_version stores it, in place of its seed, and its descriptor without its
    ``slim`` record, with its id, times and children kept -> the item's new document, or None when the bytes are not
    its own or the item changed meanwhile."""
    meta = copy.deepcopy(existing["meta"])
    if hashlib.sha256(art_canonical).hexdigest() != (meta.get("hashes") or {}).get("artifact_sha256"):
        return None
    iid = existing["id"]
    meta.pop("slim", None)
    meta["resources"].pop("seed", None)
    meta["resources"]["artifact"] = items.ref(KIND, iid, ARTIFACT_FILE)
    big = len(art_canonical) > items.DECODED_MAX
    name = items.publication_name(data_dir, KIND, iid)
    if name is None or not items.rewrite(data_dir, KIND, iid, name, _normalize_descriptor(meta), drop={SEED_FILE},
                                         add={ARTIFACT_FILE: art_canonical if big else items.gzip_bytes(art_canonical)}):
        return None
    return items.get(data_dir, KIND, iid)

class ArtifactGzip:
    """The serve's maintenance thread re-encodes each version artifact stored plain before
    versions stored them gzip-encoded (``items.reencode``), a second of work per tick.

    It walks the version rows by rowid once per serve start and reads two bytes of each artifact
    (14,000 in 0.09 s warm), within the ticks' budget. A re-encode keeps its row's rowid, and a row
    added later gets a higher one while the last row walked stays, so once the walk is done a tick
    costs a query or two. When that row goes, SQLite may give its rowid to a new row (an import
    of an older pack), so the walk starts again from the first row. A version whose re-encode
    raised (a full disk, a failed check, a store busy past its timeout) is tried again on the next
    ticks, and after ``_TRIES`` failures it keeps its plain artifact until the next serve start,
    with a warning that names it. A busy kernel costs no try.
    """
    _ROWS = 256
    _TRIES = 3

    def __init__(self, data_dir: str):
        self.data_dir, self.after, self.last, self.retry = data_dir, 0, None, {}

    def step(self, stop, budget_s: float = 1.0) -> int:
        """Re-encode until ``budget_s`` of work is spent or ``stop()`` answers true -> how many."""
        deadline, done = time.monotonic() + budget_s, 0
        try:
            # a restore holds the store's gate: this tick then does nothing, never waits. One kept
            # connection serves the tick: 4 ms a small version instead of 24 ms with one apiece.
            with items.database.operation(), \
                    items.family.hold(self.data_dir, [], what="re-encode artifacts", blocking=False):
                for iid in sorted(self.retry):
                    if stop() or time.monotonic() > deadline:
                        return done
                    done += self._one(iid)
                while not stop() and time.monotonic() <= deadline:
                    # +kind keeps SQLite on the rowid range, so a tick past the last row reads none
                    # (0.02 ms on a 14,000-row store) instead of every version's index entry
                    with items.reading(self.data_dir) as db:
                        rows = db.execute("SELECT rowid,iid,published_ns,name FROM pubs WHERE rowid>? AND +kind=? "
                                          "ORDER BY rowid LIMIT ?", (self.after, KIND, self._ROWS)).fetchall()
                        moved = not rows and self.last is not None and db.execute(
                            "SELECT rowid,iid,published_ns FROM pubs WHERE rowid=? AND kind=?",
                            (self.last[0], KIND)).fetchone() != self.last
                    if moved:
                        self.after, self.last = 0, None
                        continue
                    if not rows:
                        break
                    for rowid, iid, published, name in rows:
                        if stop() or time.monotonic() > deadline:
                            break
                        self.after, self.last = rowid, (rowid, iid, published)
                        path = os.path.join(items.root(self.data_dir), KIND, name, ARTIFACT_FILE)
                        try:
                            plain = not items.payload_gzipped(path)
                        except FileNotFoundError:
                            plain = False   # replaced or removed since the query
                        except OSError:
                            plain = True    # unreadable: the re-encode meets it and counts a try
                        if plain:
                            done += self._one(iid)
        except items.family.FamilyBusy:
            pass
        return done

    def _one(self, iid: str) -> int:
        tries = self.retry.pop(iid, 0)
        try:
            swapped = items.reencode(self.data_dir, KIND, iid, {ARTIFACT_FILE})
        except items.family.FamilyBusy:
            self.retry[iid] = tries          # a busy kernel costs no try
            return 0
        except Exception as exc:             # anything else costs one, so the walk never loses it
            tries += 1
            if tries < self._TRIES:
                self.retry[iid] = tries
            else:
                logging.getLogger(__name__).warning(
                    "version %s keeps its plain artifact in %s until the next serve start: "
                    "%d re-encodes failed, the last with %s: %s", iid, self.data_dir, tries,
                    type(exc).__name__, exc)
            return 0
        return int(swapped)


items.on_forget_scope(proof_cache_clear)
