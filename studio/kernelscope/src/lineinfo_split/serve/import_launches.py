"""Captured launch records of imported kernels (docs/IMPORT_BINARY.md §8):
validation, storage beside the base cubin, and the overlay readers see."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from typing import Dict, List, Optional, Tuple

from rsi_core import forksafe

from .. import import_artifact as _ia
from .import_records import (_b64, _bundle, _refuse, append_event, marker_path,
                             read_marker)
from ..launch.records import MARKER, import_symbol, kparams_of, launch_rows  # noqa: F401
from .validate import _atomic_output


LAUNCH_DIR = "launches"
LAUNCH_SCHEMA = "lineinfo-split/import-launch@1"
# content files (§8.2): the capture's caps, 256 KiB each and 1 MiB in all
LAUNCH_FILE_MAX_BYTES = 256 << 10
LAUNCH_FILES_MAX_BYTES = 1 << 20
_LAUNCH_FILE = re.compile(r"^launch/[0-9]{1,4}\.bin$")
_LAUNCH_ID = re.compile(r"^[0-9a-f]{12}$")
# launch rows import.json keeps; past the cap the oldest row goes, never its file
MAX_LAUNCH_ROWS = 256


class LaunchRefusal(Exception):
    """``(http, stage, code, error)`` of a refused launch record."""

    def __init__(self, http: int, stage: str, code: str, error: str, **extra):
        super().__init__(error)
        self.reply = _refuse(http, stage, code, error, **extra)


def _launch_schema():
    """``kscope_capture.launch_schema`` (shared with the capture), or None."""
    try:
        from .._capture import launch_schema_module
        return launch_schema_module()
    except ImportError:
        return None


def _canonical_bytes(obj) -> bytes:
    """``launch_schema.canonical_json``: its sha is the record's id."""
    ls = _launch_schema()
    if ls is not None and hasattr(ls, "canonical_json"):
        return ls.canonical_json(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def validate_launch_record(obj, files: Dict[str, bytes]) -> dict:
    """The capture validator's verdict, or LaunchRefusal; only launch@1 records."""
    ls = _launch_schema()
    if ls is None or not hasattr(ls, "validate_launch"):
        raise LaunchRefusal(
            500, "validate", "launch_validator_missing",
            "this serve's checkout has no kscope_capture.launch_schema, so "
            "it cannot validate a launch record; the serve's operator must "
            "update it")
    try:
        out = ls.validate_launch(obj, files)
    except Exception as e:
        code = getattr(e, "code", None)
        if not isinstance(code, str):
            raise LaunchRefusal(400, "validate", "bad_launch",
                                "the launch record was refused: %s: %s"
                                % (type(e).__name__, e))
        raise LaunchRefusal(400, "validate", code,
                            "the launch record was refused: %s"
                            % (getattr(e, "message", None) or e))
    rec = out if isinstance(out, dict) else obj
    if not isinstance(rec, dict) or rec.get("schema") != LAUNCH_SCHEMA:
        raise LaunchRefusal(400, "validate", "bad_launch",
                            f"a launch record is {LAUNCH_SCHEMA}")
    return rec


def _decode_launch_files(raw) -> Dict[str, bytes]:
    """``{"launch/<n>.bin": "<b64>"}`` -> bytes, under the capture's caps."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise LaunchRefusal(400, "request", "bad_type",
                            "'files' must be an object {\"launch/<n>.bin\": "
                            "\"<base64>\"}")
    out: Dict[str, bytes] = {}
    total = 0
    for k, v in raw.items():
        if not isinstance(k, str) or not _LAUNCH_FILE.match(k):
            raise LaunchRefusal(400, "request", "bad_file",
                                f"files[{k!r}]: a launch content file is "
                                "named launch/<n>.bin")
        data, bad = _b64(v, f"files[{k!r}]", LAUNCH_FILE_MAX_BYTES)
        if bad is not None:
            raise LaunchRefusal(bad[0], bad[1]["stage"], bad[1]["code"],
                                bad[1]["error"])
        total += len(data)
        if total > LAUNCH_FILES_MAX_BYTES:
            raise LaunchRefusal(413, "request", "too_big",
                                "a launch's content files are over "
                                f"{LAUNCH_FILES_MAX_BYTES} bytes in all")
        out[k] = data
    return out


def import_cubins(cfg, name: str) -> Dict[str, str]:
    """``{sha256: path}`` of every cubin ``name`` imported still on disk."""
    out: Dict[str, str] = {}
    m = read_marker(cfg.workdir, name) or {}
    base = os.path.join(cfg.workdir, name, name + ".cubin")
    if m.get("cubin_sha256") and os.path.isfile(base):
        out[m["cubin_sha256"]] = base
    hist = dict(m.get("cubins") or {})
    if not hist and m.get("previous_version_id"):
        hist[""] = m["previous_version_id"]
    from ..versions import descriptor_of
    for sha, vid in hist.items():
        if (sha and sha in out) or not isinstance(vid, str) or not vid:
            continue
        try:
            desc = descriptor_of(cfg.data_dir, vid, kernel=name) or {}
        except Exception:                    # history is advisory
            continue
        from ..versions import resource_path
        p = resource_path(cfg.data_dir, desc, "cubin")
        csha = (desc.get("hashes") or {}).get("cubin_sha256")
        if not (p and isinstance(csha, str)):
            continue
        if p.startswith(os.path.realpath(cfg.data_dir) + os.sep) \
                and os.path.isfile(p):
            out.setdefault(csha, p)
    return out


def _cubin_arch_of(path: str) -> Optional[str]:
    from .run import cubin_arch
    return cubin_arch(path)


def launch_path(workdir: str, name: str, lid: str) -> str:
    return os.path.join(workdir, name, LAUNCH_DIR, lid + ".json")


def read_launch(workdir: str, name: str, lid: str) -> Optional[dict]:
    """A stored record matching its own id, or None."""
    if not isinstance(lid, str) or not _LAUNCH_ID.match(lid):
        return None
    try:
        with open(launch_path(workdir, name, lid), "rb") as f:
            raw = f.read()
    except OSError:
        return None
    if hashlib.sha256(raw).hexdigest()[:12] != lid:
        return None
    try:
        rec = json.loads(raw)
    except ValueError:
        return None
    return rec if isinstance(rec, dict) else None


def read_launch_file(workdir: str, name: str, lid: str, rel: str,
                     sha256: Optional[str] = None) -> Optional[bytes]:
    """A record's content file, checked against the sha it states, or None."""
    if not _LAUNCH_ID.match(lid or "") or not _LAUNCH_FILE.match(rel or ""):
        return None
    try:
        with open(os.path.join(workdir, name, LAUNCH_DIR, lid, rel), "rb") as f:
            data = f.read()
    except OSError:
        return None
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        return None
    return data


def artifact_launches(workdir: str, name: str,
                      rows: Optional[List[dict]] = None) -> List[dict]:
    """``import.launches``, newest first (from ``rows`` when given)."""
    keys = ("id", "symbol", "cubin_sha256", "grid", "block", "smem_dynamic",
            "cluster", "gpu", "sm", "captured_at", "host")
    if rows is None:
        rows = launch_rows(workdir, name)
    return [{k: r.get(k) for k in keys} for r in reversed(rows)]


def import_check(workdir: str, name: str) -> Optional[dict]:
    """The stored ptxas check of ``name``'s import record as it stands now
    (import_verify.current: a verified one the verdict store no longer reads verified is
    gone), or None when there is no record or no check in it. What it returns is what the
    overlay's ETag hashes, so a store change moves the ETag too. A serve runs an op on one kernel
    in that kernel's product scope (dispatch.py), so the import's check recorded the bytes in the
    kernel's own verdict store, and a page's read, which runs in no scope, asks that store when
    the kernel has one."""
    m = read_marker(workdir, name)
    got = (m or {}).get("verdict")
    if not isinstance(got, dict):
        return None
    from .. import import_verify as _iv
    from ..product_cache import owner_directory
    from rsi_core import serve_mode
    own = owner_directory(workdir, name)
    if own is None or not os.path.isdir(os.path.join(own, "verdicts")):
        return _iv.current(got)
    with serve_mode.local_memo_scope(own):
        return _iv.current(got)


def import_verdict(workdir: str, name: str, cubin_sha256: Optional[str]) -> dict:
    """``import.verdict`` of an imported artifact whose base cubin is ``cubin_sha256``: the
    record's check when it is of that cubin, else "not checked yet" (import_verify.brief_for).
    The artifact names its cubin, so during a re-import a new artifact never shows the check
    of the cubin before it."""
    from .. import import_verify as _iv
    return _iv.brief_for(import_check(workdir, name), cubin_sha256)


def overlay_digest(launches: str, check: Optional[dict], ours: Optional[dict] = None) -> str:
    """The overlay's ETag part: the launch rows' digest, and the stored check's when there is
    one, with the check's schema, so a serve that reads a stored check otherwise never answers 304.
    The record's ``ours`` block too, which a re-import of another upload of the same PTX changes
    alone."""
    if not check and not ours:
        return launches
    from .. import import_verify as _iv
    parts = [_iv.SCHEMA, check] + ([ours] if ours else [])
    return launches + "-" + hashlib.sha256(_canonical_bytes(parts)).hexdigest()[:8]


def ours_record(marker: Optional[dict]) -> Optional[dict]:
    """The import record's ``ours`` block, for :func:`overlay_digest`. Read the record once for the key and the
    body (overlay_launches' ``marker``), so a re-import between the two cannot cache one upload's body under
    another's key."""
    from .server import import_run_switch, public_switch
    if not (public_switch() and import_run_switch()):
        return None                 # not shown (_ours_shown), so not in the key either
    ours = (marker or {}).get("ours")
    return ours if isinstance(ours, dict) else None


_READ = object()


def overlay_launches(art: dict, workdir: str, name: str,
                     rows: Optional[List[dict]] = None, check=_READ, marker=_READ) -> dict:
    """Overlay current launches and the import's ptxas verdict without changing the artifact's
    identity: a new launch or a check run later is not a new kernel version. ``check`` is the
    stored check (:func:`import_check`), read here when not given; the verdict shown is the
    check of this artifact's own cubin, else "not checked yet"."""
    if not isinstance(art, dict) or art.get("origin") != _ia.ORIGIN:
        return art
    imp = art.get("import")
    if not isinstance(imp, dict):
        return art
    from .. import import_verify as _iv
    if check is _READ:
        check = import_check(workdir, name)
    out = dict(art)
    out["import"] = dict(imp, launches=artifact_launches(workdir, name, rows),
                         verdict=_iv.brief_for(check, imp.get("cubin_sha256")))
    ours = _ours_shown(read_marker(workdir, name) if marker is _READ else marker, imp.get("cubin_sha256"))
    if ours is not None:
        out["import"]["ours"] = ours
    return out


def _ours_shown(marker: Optional[dict], cubin_sha256: Optional[str]) -> Optional[dict]:
    """``import.ours`` for the page: what a public serve that runs imports built and runs in place of the upload,
    when this artifact's cubin is that build (import_ops.our_build)."""
    from .import_ops import our_build
    from .server import import_run_switch, public_switch
    if not (public_switch() and import_run_switch()):
        return None                 # our build runs only while the serve runs imports, so the page says nothing
    ours = our_build(marker)
    if ours is None or ours.get("cubin_sha256") != cubin_sha256:
        return None
    p, n = ours.get("ptxas") or {}, ours.get("instructions") or {}
    return {"ptxas": p.get("used"), "cubin_ptxas": p.get("cubin"), "same_code": bool(ours.get("same_code")),
            "differ": n.get("differ"), "of": n.get("of")}


# overlaid /data bodies by (path identity, launch digest); an import's artifact
# is a few MB and a page asks for it once
_OVERLAY_CACHE_MAX = 4
_OVERLAY_CACHE: Dict[tuple, bytes] = forksafe.fresh({})
_OVERLAY_LOCK = forksafe.fresh(threading.Lock())
_OVERLAY_EPOCH = 0


def _forget_overlay(data_dir):
    global _OVERLAY_EPOCH
    root = os.path.realpath(data_dir) if data_dir is not None else None
    with _OVERLAY_LOCK:
        _OVERLAY_EPOCH += 1
        for key in list(_OVERLAY_CACHE):
            if root is None or os.path.realpath(key[0]).startswith(root + os.sep):
                _OVERLAY_CACHE.pop(key, None)


def overlay_name(data_dir: str, path: str, workdir: Optional[str] = None) -> Optional[str]:
    """The imported artifact whose current ``/data`` file ``path`` is, else None: one named
    ``imp__<subject>``, or with ``workdir`` one whose import record says so under another name (a
    starting kernel's import, starting_kernels.py)."""
    try:
        if os.path.dirname(os.path.realpath(path)) != \
                os.path.realpath(data_dir):
            return None
    except OSError:
        return None
    base = os.path.basename(path)
    if not base.endswith(".json"):
        return None
    name = base[:-len(".json")]
    if name.startswith(_ia.artifact_name("")) or (
            workdir is not None and os.path.isfile(os.path.join(workdir, name, MARKER))):
        return name
    return None


def overlaid_body(data_dir: str, workdir: str, path: str, idkey, *, logical_name=None, stream=None
                  ) -> Optional[Tuple[bytes, str]]:
    """(overlaid bytes, overlay digest), or None for an unmodified file.

    The HTTP reader passes the open file that supplied idkey. Leave it at
    the start in case we fall back to serving the original bytes.
    """
    name = logical_name if logical_name is not None else overlay_name(data_dir, path, workdir)
    if name is None:
        return None
    # one read of the rows and one of the stored check, so body and ETag agree while either
    # changes; every import shows a verdict, so its file is always overlaid
    rows = launch_rows(workdir, name)
    check = import_check(workdir, name)
    marker = read_marker(workdir, name)
    dig = overlay_digest(launches_digest(workdir, name, rows), check, ours_record(marker))
    key = (path, tuple(idkey), dig)
    from .. import items
    with _OVERLAY_LOCK:
        epoch = _OVERLAY_EPOCH
        hit = _OVERLAY_CACHE.get(key)
    if hit is not None:
        return hit, dig
    try:
        # the current /data file is its version's artifact, stored gzip-encoded
        art = json.loads(items.read_payload(path) if stream is None else items.decode_payload(stream.read()))
    except (OSError, ValueError):
        return None
    finally:
        if stream is not None:
            stream.seek(0)
    if not _ia.is_import(art):
        return None
    body = json.dumps(overlay_launches(art, workdir, name, rows, check, marker),
                      separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")
    with _OVERLAY_LOCK:
        if epoch != _OVERLAY_EPOCH:
            return body, dig
        while len(_OVERLAY_CACHE) >= _OVERLAY_CACHE_MAX:
            _OVERLAY_CACHE.pop(next(iter(_OVERLAY_CACHE)))
        _OVERLAY_CACHE[key] = body
    return body, dig


from .. import items as _items
_items.on_forget_scope(_forget_overlay)


def launches_digest(workdir: str, name: str,
                    rows: Optional[List[dict]] = None) -> str:
    """A digest of the launch rows for the ETag, so a new launch never answers 304."""
    if rows is None:
        rows = launch_rows(workdir, name)
    return hashlib.sha256(_canonical_bytes([r.get("id") for r in rows])
                          ).hexdigest()[:12]


def _launch_summary(rec: dict, lid: str) -> dict:
    cap = rec.get("captured") or {}
    attrs = rec.get("attrs") or {}
    return {"id": lid, "symbol": rec.get("symbol"),
            "cubin_sha256": rec.get("cubin_sha256"),
            "grid": rec.get("grid"), "block": rec.get("block"),
            "smem_dynamic": rec.get("smem_dynamic"),
            "cluster": attrs.get("cluster_dim"),
            "gpu": cap.get("gpu"), "sm": cap.get("sm"),
            "captured_at": cap.get("at"), "host": cap.get("host"),
            "stored_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _check_against_artifact(cfg, name: str, rec: dict) -> dict:
    """The serve's checks of a validated record (§8.4) -> the facts the reply
    states, or :class:`LaunchRefusal`."""
    cubins = import_cubins(cfg, name)
    sha = rec.get("cubin_sha256")
    path = cubins.get(sha)
    if path is None:
        raise LaunchRefusal(
            409, "validate", "unknown_cubin",
            f"the launch was captured on cubin {str(sha)[:16]}…, which is "
            f"not a cubin {name!r} ever imported (it has "
            f"{sorted(s[:16] for s in cubins)}); import that build first")
    with open(path, "rb") as f:
        cubin = f.read()
    if hashlib.sha256(cubin).hexdigest() != sha:
        raise LaunchRefusal(409, "integrity", "cubin_mismatch",
                            f"the stored cubin for {str(sha)[:16]}… does not "
                            "hash to it any more; re-import the bundle")
    sym = rec.get("symbol")
    kp = kparams_of(cubin, sym) if isinstance(sym, str) else None
    if kp is None:
        raise LaunchRefusal(409, "validate", "unknown_kernel",
                            f"the launch names kernel {sym!r}, which is not "
                            "an entry of that cubin")
    got = [{"offset": int(p["offset"]), "bytes": int(p["bytes"])}
           for p in rec.get("params") or []]
    if got != kp:
        raise LaunchRefusal(
            409, "validate", "param_layout_mismatch",
            f"the launch's parameter layout ({len(got)} parameters) is not "
            f"{sym!r}'s KPARAM_INFO in the stored cubin ({len(kp)} "
            "parameters): it was captured from another build",
            want=kp[:64], got=got[:64])
    sm = (rec.get("captured") or {}).get("sm")
    carch = _cubin_arch_of(path)
    from .run import arch_accepts
    if not isinstance(sm, str) or carch is None or not arch_accepts(sm, carch):
        raise LaunchRefusal(
            409, "validate", "arch_mismatch",
            f"the launch was captured on {sm!r}, which cannot load this "
            f"{carch or 'unknown-arch'} cubin")
    current = (read_marker(cfg.workdir, name) or {}).get("cubin_sha256") == sha
    return {"current": current, "cubin_arch": carch}


def _store_launch_locked(cfg, name: str, rec: dict,
                         files: Dict[str, bytes]) -> dict:
    """Store under the build lock; canonical ids make repeats idempotent."""
    facts = _check_against_artifact(cfg, name, rec)
    raw = _canonical_bytes(rec)
    lid = hashlib.sha256(raw).hexdigest()[:12]
    wanted = {}
    for b in rec.get("buffers") or []:
        c = b.get("content") if isinstance(b, dict) else None
        if isinstance(c, dict):
            data = files.get(c.get("path"))
            if data is None or hashlib.sha256(data).hexdigest() != c.get("sha256"):
                raise LaunchRefusal(400, "validate", "bad_buffer",
                                    f"buffer {b.get('name')!r}'s content "
                                    f"{c.get('path')!r} is missing or does "
                                    "not match its sha256")
            wanted[c["path"]] = data
    stray = sorted(set(files) - set(wanted))
    if stray:
        raise LaunchRefusal(400, "validate", "unlisted_file",
                            f"file(s) no buffer names: {stray}")
    adir = os.path.join(cfg.workdir, name)
    ldir = os.path.join(adir, LAUNCH_DIR)
    for d in (adir, ldir, os.path.join(ldir, lid),
              os.path.join(ldir, lid, "launch")):
        if os.path.islink(d):
            raise LaunchRefusal(500, "persist", "bad_launch_dir",
                                f"{d} is a symlink")
    # the store must resolve inside the workdir
    if not os.path.realpath(ldir).startswith(
            os.path.realpath(cfg.workdir) + os.sep):
        raise LaunchRefusal(500, "persist", "bad_launch_dir",
                            f"{ldir} resolves outside the workdir")
    rows = launch_rows(cfg.workdir, name)
    have_file = read_launch(cfg.workdir, name, lid) is not None
    have_row = any(r.get("id") == lid for r in rows)
    summary = _launch_summary(rec, lid)
    reply = {"launch_id": lid, "symbol": rec.get("symbol"),
             "cubin_sha256": rec.get("cubin_sha256"),
             "current": facts["current"], "cubin_arch": facts["cubin_arch"],
             "gpu": summary["gpu"], "sm": summary["sm"],
             "path": os.path.join(name, LAUNCH_DIR, lid + ".json")}
    if have_file and have_row:
        return dict(reply, unchanged=True)
    try:
        os.makedirs(os.path.join(ldir, lid, "launch"), exist_ok=True)
        for rel, data in wanted.items():
            with _atomic_output(os.path.join(ldir, lid, rel), "wb",
                                fsync=False) as f:
                f.write(data)
        with _atomic_output(launch_path(cfg.workdir, name, lid), "wb") as f:
            f.write(raw)
        m = read_marker(cfg.workdir, name)
        if m is None:
            raise LaunchRefusal(409, "request", "not_imported",
                                f"{name!r} has no import record")
        keep = [r for r in m.get("launches") or [] if isinstance(r, dict)
                and r.get("id") != lid]
        keep.append(summary)
        m["launches"] = keep[-MAX_LAUNCH_ROWS:]
        with _atomic_output(marker_path(cfg, name), "w", fsync=False) as f:
            json.dump(m, f, sort_keys=True)
    except OSError as e:
        raise LaunchRefusal(500, "persist", "launch_write",
                            f"could not store the launch: {e}")
    now = time.time()
    ev = {"kind": "launch", "t": int(now),
          "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
          "name": name, "subject": rec.get("subject"), "launch_id": lid,
          "symbol": rec.get("symbol"), "cubin_sha256": rec.get("cubin_sha256"),
          "current": facts["current"], "gpu": summary["gpu"],
          "sm": summary["sm"]}
    try:
        reply["event_seq"] = append_event(cfg.data_dir, ev)
    except OSError as e:
        reply["event_seq"] = None
        reply["event_warning"] = f"the launch event could not be recorded: {e}"
    reply["unchanged"] = False
    return reply


def _bundle_launch(cfg, name: str, bundle, *, keep: bool, moved_from: Optional[str] = None) -> Optional[dict]:
    """Store a bundle's launch through the same admission under the build lock;
    its refusal is reported without refusing the imported cubin. ``keep`` False stores
    none: a request's bundle on a public serve (import_ops._op_import_binary), where
    import_launch is closed (page_surface.PUBLIC_ONLY_FORBIDDEN_OPS) and a person's page
    import (page_surface.page_imports) must not reach its store another way, unless the
    serve runs imports and the import is our build (import_ops.builds_ours). Then
    ``moved_from`` is the uploaded cubin's sha256: a launch captured on it moves to our build
    (the bundle's cubin now), whose parameter layout and arch the admission checks like any."""
    ref = bundle.manifest.get("launch")
    if not isinstance(ref, dict):
        return None
    if not keep:
        return _refuse(403, "request", "public_serve",
                       "this server is public, so it keeps no launch from a bundle; "
                       "the cubin was imported without it")[1]
    try:
        obj = json.loads(bundle.files[ref["path"]])
        files = {p: b for p, b in bundle.files.items()
                 if isinstance(p, str) and _LAUNCH_FILE.match(p)}
        rec = validate_launch_record(obj, files)
        if rec.get("subject") != bundle.manifest.get("subject"):
            raise LaunchRefusal(400, "validate", "subject_mismatch",
                                "launch.json names another subject")
        if moved_from and rec.get("cubin_sha256") == moved_from:
            rec = dict(rec, cubin_sha256=bundle.manifest["cubin"]["sha256"])
        return dict(_store_launch_locked(cfg, name, rec, files), ok=True)
    except LaunchRefusal as e:
        return e.reply[1]
    except (KeyError, ValueError) as e:
        return _refuse(400, "validate", "bad_launch",
                       f"the bundle's launch.json cannot be read: {e}")[1]


def launch_context(cfg, name: str) -> Optional[dict]:
    """param_bytes against the current base sha and stored launches; older
    builds' records stay so plans can refuse them as stale."""
    m = read_marker(cfg.workdir, name)
    if m is None:
        return None
    rows = [r for r in m.get("launches") or [] if isinstance(r, dict)
            and isinstance(r.get("id"), str)]
    launches = {}
    for r in rows:
        rec = read_launch(cfg.workdir, name, r["id"])
        if rec is not None:
            launches[r["id"]] = rec
    return {"name": name, "subject": m.get("subject"),
            "base_cubin_sha256": m.get("cubin_sha256"),
            "launches": launches,
            "order": [r["id"] for r in rows]}
