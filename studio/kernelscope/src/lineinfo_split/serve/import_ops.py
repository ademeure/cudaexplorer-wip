"""Import DSL bundles and captured launches (docs/IMPORT_BINARY.md §§5, 8).

Bundles arrive inline, chunked, or under configured read roots; the shared
capture validator admits them, and the artifact is built from the cubin under
its build lock without compiling Python. An identical cubin reuses the current
version; rebuilds keep earlier cubins and launches for history. IR sidecars are
content-addressed and served only after hash verification. Launch ids hash
canonical records and live in import.json, not in the artifact's identity. The
inbox uses the same admission path and remembers what it saw across restarts.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import resource
import shutil
import stat
import sys
import threading
from rsi_core import forksafe
import time
import traceback
import uuid
from typing import Dict, List, Optional, Tuple

from .. import import_artifact as _ia
from .. import stages
from . import person_cgroups
from .validate import _MAX_NAME, _OpConfig, _artifact_dir, _atomic_output, _ms, advanced_arch_refusal
from .import_launches import (_bundle_launch, _decode_launch_files,
                              _LAUNCH_FILE, _store_launch_locked,
                              artifact_launches, import_check, import_cubins,
                              import_symbol, import_verdict, kparams_of,
                              launch_context, launch_rows,
                              LAUNCH_FILE_MAX_BYTES, launches_digest,
                              LaunchRefusal, overlaid_body, overlay_digest,
                              overlay_launches, overlay_name, read_launch,
                              read_launch_file, validate_launch_record)
from ..launch.records import new_kernel_scratch_error
from ..names import RESERVED_NAME_CODE, RESERVED_NAME_HINT, reserved_name_error
from .import_records import (_b64, _bundle, _refuse, append_event,
                             events_payload, imported_refusal, index_row,
                             is_imported, MARKER, marker_path,
                             MARKER_SCHEMA, read_events, read_marker)

IMPORT_KEYS = frozenset({"bundle_b64", "upload", "seq", "data_b64", "last",
                         "commit", "path", "subject"})

# 6,000,000 bytes is 8,000,000 base64 chars, inside the 8 MiB body cap
# (validate._MAX_BODY); must equal kscope_capture.bundle.INLINE_MAX_BYTES
INLINE_MAX_BYTES = 6_000_000
CHUNK_MAX_BYTES = 6_000_000
MAX_CHUNKS = 64
# an upload silent this long is swept by the next chunk of any upload
UPLOAD_TTL_S = 3600.0
_UPLOAD_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
UPLOAD_DIR = ".import_uploads"
#: what a lane worker's RLIMIT_DATA counts beyond its fork-time size and peak resident size (thread stacks, malloc
#: arenas, native libraries' writable maps), added when the read jail hides its own VmData (_import_memory_bound)
WORKER_MAPS_SLACK = 512 << 20


def _snapshot_bytes_missing(data_dir, desc) -> bool:
    """Missing resources are missing state; present but mismatched bytes are integrity failures."""
    from ..versions import resource_path
    res = (desc or {}).get("resources") if isinstance(desc, dict) else None
    if not isinstance(res, dict):
        return False
    for key in ("artifact", "cubin"):
        if isinstance(res.get(key), str):
            p = resource_path(str(data_dir), desc, key)
            if p is None or not os.path.isfile(p):
                return True
    return False


def read_roots() -> List[str]:
    """Real paths a ``path`` bundle may live under: ``KSCOPE_IMPORT_ROOTS`` and ``KSCOPE_IMPORT_INBOX``."""
    out: List[str] = []
    for part in (os.environ.get("KSCOPE_IMPORT_ROOTS") or "").split(os.pathsep):
        if part.strip():
            out.append(os.path.realpath(os.path.expanduser(part.strip())))
    inbox = inbox_dir()
    if inbox:
        out.append(inbox)
    return list(dict.fromkeys(out))


def inbox_dir() -> Optional[str]:
    v = (os.environ.get("KSCOPE_IMPORT_INBOX") or "").strip()
    return os.path.realpath(os.path.expanduser(v)) if v else None


def _under(real: str, root: str) -> bool:
    from ..share_store import inside_share_dir
    if inside_share_dir(real):
        return False                       # the share-link store, whatever link leads there
    return real == root or real.startswith(root.rstrip(os.sep) + os.sep)


def _uploads_root(cfg: _OpConfig) -> Optional[str]:
    root = os.path.join(cfg.workdir, UPLOAD_DIR)
    try:
        if os.path.lexists(root) and (os.path.islink(root)
                                      or not os.path.isdir(root)):
            return None
        os.makedirs(root, exist_ok=True)
    except OSError:
        return None
    return root


def _sweep_uploads(root: str) -> None:
    now = time.time()
    try:
        names = os.listdir(root)
    except OSError:
        return
    for n in names:
        p = os.path.join(root, n)
        try:
            if os.path.islink(p) or not os.path.isdir(p):
                continue
            if now - os.stat(p).st_mtime > UPLOAD_TTL_S:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


def _chunk(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Store one chunk of an upload."""
    uid = body.get("upload")
    seq = body.get("seq")
    if not isinstance(seq, int) or isinstance(seq, bool) or \
            not 0 <= seq < MAX_CHUNKS:
        return _refuse(400, "request", "bad_seq",
                       f"'seq' must be an integer 0..{MAX_CHUNKS - 1}")
    last = body.get("last", False)
    if not isinstance(last, bool):
        return _refuse(400, "request", "bad_type", "'last' must be a boolean")
    data, bad = _b64(body.get("data_b64"), "data_b64", CHUNK_MAX_BYTES)
    if bad is not None:
        return bad
    root = _uploads_root(cfg)
    if root is None:
        return _refuse(500, "persist", "upload_dir",
                       "the upload staging directory is not a plain directory")
    _sweep_uploads(root)
    d = os.path.join(root, uid)
    try:
        os.makedirs(d, exist_ok=True)
        if os.path.islink(d):
            return _refuse(400, "request", "bad_upload",
                           "the upload directory is a symlink")
        with _atomic_output(os.path.join(d, "%04d.part" % seq), "wb",
                            fsync=False) as f:
            f.write(data)
        if last:
            with _atomic_output(os.path.join(d, "last"), "w",
                                fsync=False) as f:
                f.write(str(seq))
        total = sum(os.path.getsize(os.path.join(d, n))
                    for n in os.listdir(d) if n.endswith(".part"))
    except OSError as e:
        return _refuse(500, "persist", "upload_write",
                       f"could not store the chunk: {e}")
    if total > _bundle().MAX_TOTAL_BYTES:
        shutil.rmtree(d, ignore_errors=True)
        return _refuse(413, "request", "too_big",
                       f"the upload is over {_bundle().MAX_TOTAL_BYTES} "
                       "bytes; it was discarded")
    return 200, {"ok": True, "stage": "chunk", "upload": uid, "seq": seq,
                 "last": last, "received_bytes": total}


def _assemble(cfg: _OpConfig, uid: str):
    """Read and then remove committed chunks; an incomplete upload stays retryable."""
    root = _uploads_root(cfg)
    d = os.path.join(root or "", uid)
    if root is None or not os.path.isdir(d) or os.path.islink(d):
        return None, _refuse(404, "request", "unknown_upload",
                             f"no upload {uid!r} is waiting: send its chunks "
                             "first ({upload, seq, data_b64, last})")
    try:
        with open(os.path.join(d, "last")) as f:
            last = int(f.read().strip())
    except (OSError, ValueError):
        return None, _refuse(409, "request", "upload_incomplete",
                             f"upload {uid!r} has no chunk marked last: true "
                             "yet, so it cannot be committed")
    parts = []
    for i in range(last + 1):
        p = os.path.join(d, "%04d.part" % i)
        if not os.path.isfile(p):
            return None, _refuse(409, "request", "upload_incomplete",
                                 f"upload {uid!r} lacks chunk seq={i} of "
                                 f"0..{last}")
        with open(p, "rb") as f:
            parts.append(f.read())
    shutil.rmtree(d, ignore_errors=True)
    return b"".join(parts), None


def _source(cfg: _OpConfig, body: dict):
    """(bundle input, form, refusal) for exactly one request form."""
    forms = [k for k in ("bundle_b64", "upload", "path") if k in body]
    if len(forms) != 1:
        return None, None, _refuse(
            400, "request", "bad_request",
            "send exactly one of 'bundle_b64' (a tar.gz, base64), "
            "'upload' (chunks, then commit) or 'path' (a bundle on the "
            "serve's disk under a read root)"
            + (f"; got {forms}" if forms else ""))
    form = forms[0]
    stray = {"upload": {"seq", "data_b64", "last", "commit"}}.get(form, set())
    wrong = sorted((set(body) & {"seq", "data_b64", "last", "commit"}) - stray)
    if wrong:
        return None, None, _refuse(400, "request", "bad_request",
                                   f"{wrong} belong to the chunked 'upload' "
                                   "form only")
    if form == "bundle_b64":
        data, bad = _b64(body["bundle_b64"], "bundle_b64", INLINE_MAX_BYTES)
        return (data, "bundle_b64", None) if bad is None else (None, None, bad)
    if form == "upload":
        uid = body["upload"]
        if not isinstance(uid, str) or not _UPLOAD_ID.match(uid):
            return None, None, _refuse(400, "request", "bad_upload",
                                       "'upload' must match [A-Za-z0-9_-]{8,64}")
        if body.get("commit") is True:
            if "data_b64" in body or "seq" in body:
                return None, None, _refuse(
                    400, "request", "bad_request",
                    "a commit carries no chunk: send {upload, commit: true}")
            data, bad = _assemble(cfg, uid)
            return (data, "upload", None) if bad is None else (None, None, bad)
        if "commit" in body:
            return None, None, _refuse(400, "request", "bad_type",
                                       "'commit' must be true when given")
        return None, "chunk", None
    raw = body["path"]
    if not isinstance(raw, str) or not raw.strip():
        return None, None, _refuse(400, "request", "bad_type",
                                   "'path' must be a non-empty string")
    roots = read_roots()
    if not roots:
        return None, None, _refuse(
            403, "request", "no_read_root",
            "this serve reads no bundle from its disk: start it with "
            "KSCOPE_IMPORT_ROOTS (or KSCOPE_IMPORT_INBOX) naming the "
            "directory the capture's dir sink writes to, or post the bundle "
            "itself (bundle_b64 / upload)")
    real = os.path.realpath(os.path.expanduser(raw))
    root = next((r for r in roots if _under(real, r)), None)
    if root is None:
        return None, None, _refuse(
            403, "request", "outside_read_root",
            f"{raw!r} is not under a read root of this serve ({roots}); "
            "only those directories can be imported from")
    if not (os.path.isdir(real) or (os.path.isfile(real)
                                    and real.endswith((".tar.gz", ".tgz")))):
        return None, None, _refuse(404, "request", "missing_file",
                                   f"no bundle directory or .tar.gz at {raw!r}")
    data, bad = _read_under_root(root, real, raw)
    return (data, "path", None) if bad is None else (None, None, bad)


def _read_under_root(root: str, real: str, raw: str):
    """Read beneath root with parent-relative opens that never follow symlinks
    -> (directory bytes or tar.gz bytes, refusal)."""
    B = _bundle()
    rel = os.path.relpath(real, root)
    parts = [] if rel == os.curdir else rel.split(os.sep)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    odir = getattr(os, "O_DIRECTORY", 0)
    swapped = _refuse(403, "request", "outside_read_root",
                      f"{raw!r} changed while it was opened (a link in its "
                      "path); only the read roots can be imported from")
    try:
        fd = os.open(root, os.O_RDONLY | odir | nofollow)
    except OSError as e:
        if os.path.islink(root):
            return None, swapped
        return None, _refuse(404, "request", "missing_file",
                             f"the read root {root!r} cannot be opened: {e}")
    try:
        for i, part in enumerate(parts):
            last = i == len(parts) - 1
            try:
                nfd = os.open(part, os.O_RDONLY | odir | nofollow, dir_fd=fd)
            except NotADirectoryError:
                if not last:
                    return None, swapped
                try:
                    ffd = os.open(part, os.O_RDONLY | nofollow
                                  | getattr(os, "O_NONBLOCK", 0), dir_fd=fd)
                except OSError:
                    return None, swapped
                with os.fdopen(ffd, "rb") as fh:
                    st = os.fstat(fh.fileno())
                    if not stat.S_ISREG(st.st_mode):
                        return None, swapped
                    if st.st_size > B.MAX_TOTAL_BYTES:
                        return None, _refuse(400, "validate", "too_big",
                                             f"{raw!r} is over {B.MAX_TOTAL_BYTES} bytes")
                    return fh.read(), None
            except OSError:
                return None, swapped
            os.close(fd)
            fd = nfd
        try:
            return B.read_dir_fd(fd), None
        except B.BundleError as e:
            return None, _refuse(400, "validate", e.code,
                                 f"the bundle was refused: {e.message}")
    finally:
        os.close(fd)


_STAGE_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


def _ir_artifact(data_dir: str, name: str, version: Optional[str],
                 *, check_import: bool = True):
    if version:
        from ..versions import resolve_snapshot
        desc, art = resolve_snapshot(data_dir, version, kernel=name)
        if desc is None:
            from ..versions import holders
            # a content id names only the asking kernel's own instance; one another kernel holds
            # is that kernel's version, not an unknown one
            if [k for k in holders(data_dir, version) if k != name]:
                return None, _refuse(409, "request", "version_mismatch",
                                     f"version {version!r} is not a version of {name!r}")
            return None, _refuse(404, "request", "unknown_version",
                           f"no verified version {version!r}")
        if art is None or (not check_import and not isinstance(art, dict)):
            if _snapshot_bytes_missing(data_dir, desc):
                # bytes gone (a restore without them): missing state
                return None, _refuse(404, "request", "unknown_version",
                               f"no verified version {version!r}: its snapshot bytes are gone")
                # present but failing verification
            return None, _refuse(409, "integrity", "version_integrity",
                           f"version {version!r} failed integrity verification")
    else:
        from ..versions import read_artifact
        try:
            art = read_artifact(data_dir, name)
        except (OSError, ValueError):
            return None, _refuse(404, "request", "unknown_artifact",
                           f"no artifact {name!r}")
    if check_import and not _ia.is_import(art):
        return None, _refuse(409, "request", "not_imported",
                       f"{name!r} is not an imported binary, so it has no "
                       "IR stages")
    return art, None


def ir_payload(workdir: str, data_dir: str, name: str, stage: str,
               version: Optional[str] = None) -> Tuple[int, dict]:
    """Hash-verified IR text; ``version`` selects the immutable artifact and sidecar."""
    from .validate import _sanitize_name
    if not name or _sanitize_name(name) != name or len(name) > _MAX_NAME:
        return _refuse(400, "request", "bad_name", "?name= must be an "
                       "artifact name ([A-Za-z0-9_-])")
    if not isinstance(stage, str) or not _STAGE_RE.match(stage):
        return _refuse(400, "request", "bad_stage",
                       "?stage= must be a stage name ([a-z][a-z0-9_]*)")
    art, err = _ir_artifact(data_dir, name, version)
    if err is not None:
        return err
    return _ir_text(workdir, name, stage, art)


def _ir_text(workdir: str, name: str, stage: str, art: dict):
    entry = next((s for s in art.get("ir_stages") or []
                  if s.get("stage") == stage), None)
    if entry is None:
        have = [s.get("stage") for s in art.get("ir_stages") or []]
        return _refuse(404, "request", "unknown_stage",
                       f"{name!r} has no IR stage {stage!r}; it has {have}")
    sha = entry.get("sha256") or ""
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        return _refuse(500, "integrity", "bad_sidecar",
                       "the artifact records no sha for this stage")
    path = os.path.join(workdir, name, _ia.IR_DIR, "by-sha", sha)
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return _refuse(404, "request", "missing_sidecar",
                       f"the text of stage {stage!r} is not on this serve "
                       "(re-import the bundle)")
    if hashlib.sha256(raw).hexdigest() != sha:
        return _refuse(409, "integrity", "sidecar_mismatch",
                       f"stage {stage!r}'s text does not match its recorded "
                       "sha; refusing to serve it")
    return 200, {"ok": True, "name": name, "stage": stage,
                 "dialect": entry.get("dialect"), "lines": entry.get("lines"),
                 "sha256": sha, "text": raw.decode("utf-8", "replace")}


def _is_import_of(cfg: _OpConfig, name: str, art) -> bool:
    """Is ``art`` an import of the kernel ``name``: of the subject its import record names, or, for a
    kernel with no record, of the subject its ``imp__<subject>`` name spells?"""
    if not _ia.is_import(art):
        return False
    subject = str(art.get("kernel") or "")
    held = (read_marker(cfg.workdir, name) or {}).get("subject")
    return subject == held if held else _ia.artifact_name(subject) == name


IMPORT_IR_KEYS = frozenset({"name", "stage", "version", "lines", "at"})
# IR lines numbered at most without `lines` or `at`
IR_LINES_DEFAULT = 400


def _op_import_ir(cfg, body: dict) -> Tuple[int, dict]:
    """An imported kernel's IR ladder: its stages, or one stage's lines (numbered; by range or by Python line)."""
    from .validate import unknown_keys
    t0 = time.monotonic()
    err = unknown_keys(body, IMPORT_IR_KEYS, "import_ir")
    if err is not None:
        return err
    name, stage, version = body.get("name"), body.get("stage"), body.get("version")
    from .validate import _sanitize_name
    if not isinstance(name, str) or not name or _sanitize_name(name) != name \
            or len(name) > _MAX_NAME:
        return _refuse(400, "request", "bad_name", "'name' must be the imported "
                       "artifact's name ([A-Za-z0-9_-])")
    if version is not None and (not isinstance(version, str) or not version):
        return _refuse(400, "request", "bad_request", "'version' must be a version id or absent")
    art = None
    if version:
        art, err = _ir_artifact(cfg.data_dir, name, version, check_import=False)
        if err is not None:
            return err
        if not _is_import_of(cfg, name, art):
            return _refuse(409, "request", "version_mismatch",
                           f"version {version!r} is not a version of {name!r}")
    if stage is None:
        for key in ("lines", "at"):
            if key in body:
                return _refuse(400, "request", "bad_request",
                               f"'{key}' reads one stage: send 'stage' with it")
        if art is None:
            art, err = _ir_artifact(cfg.data_dir, name, version, check_import=False)
            if err is not None:
                return err
        if not isinstance(art, dict):
            return _refuse(404, "request", "unknown_artifact", f"no artifact {name!r}")
        if not _ia.is_import(art):
            return _refuse(409, "request", "not_imported",
                           f"{name!r} is not an imported binary, so it has no IR stages")
        return 200, {"ok": True, "stage": "import_ir", "name": name,
                     "stages": [{"stage": e.get("stage"), "dialect": e.get("dialect"),
                                 "lines": e.get("lines"), "loc_source": e.get("loc_source"),
                                 "python_lines": len(e.get("loc_index") or {})}
                                for e in art.get("ir_stages") or []],
                     "how": "import_ir {name, stage} reads one stage's text; lines: "
                            "\"120-180\" (1-based) or at: \"file.py:42\" narrows it",
                     "elapsed_ms": _ms(t0)}
    if not isinstance(stage, str) or not _STAGE_RE.match(stage):
        return _refuse(400, "request", "bad_stage",
                       "?stage= must be a stage name ([a-z][a-z0-9_]*)")
    if art is None:
        art, err = _ir_artifact(cfg.data_dir, name, version)
        if err is not None:
            return err
    code, got = _ir_text(cfg.workdir, name, stage, art)
    if code != 200:
        return code, got
    text_lines = got["text"].split("\n")
    if text_lines and text_lines[-1] == "":
        text_lines.pop()
    lines, at = body.get("lines"), body.get("at")
    if lines is not None and at is not None:
        return _refuse(400, "request", "bad_request", "send 'lines' or 'at', not both")
    pick: List[int]
    if at is not None:
        # every IR line whose location chain passes through that Python line
        if isinstance(at, bool) or not isinstance(at, (str, int)):
            return _refuse(400, "request", "bad_request",
                           "'at' must be \"file.py:42\" or a line number")
        art_stage = next(e for e in art.get("ir_stages") or []
                         if e.get("stage") == stage)
        index = (art_stage or {}).get("loc_index") or {}
        if isinstance(at, int) or str(at).isdigit():
            keys = [k for k in index if k.rsplit(":", 1)[-1] == str(at)]
            if len({k.rsplit(":", 1)[0] for k in keys}) > 1:
                return _refuse(400, "request", "ambiguous_line",
                               f"line {at} is in several files: name one",
                               detail={"files": sorted(k.rsplit(":", 1)[0] for k in keys)})
        else:
            keys = [k for k in index if k == at or k.endswith("/" + at)]
        pick = sorted({int(n) for k in keys for n in index.get(k) or []})
        if not pick:
            return _refuse(404, "request", "no_ir_lines",
                           f"no line of stage {stage!r} carries the location {at!r}",
                           detail={"located": len(index)})
    elif lines is not None:
        m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", str(lines)) \
            if isinstance(lines, str) else None
        if m is None or not 1 <= int(m.group(1)) <= int(m.group(2)):
            return _refuse(400, "request", "bad_request",
                           "'lines' must be \"lo-hi\", 1-based and inclusive (the IR "
                           "ladder's own line numbers)")
        lo, hi = int(m.group(1)), min(int(m.group(2)), len(text_lines))
        pick = list(range(lo, hi + 1))
    else:
        pick = list(range(1, min(len(text_lines), IR_LINES_DEFAULT) + 1))
    body_text = "\n".join(f"{n:>5}| {text_lines[n - 1]}" for n in pick
                          if 1 <= n <= len(text_lines))
    out = {"ok": True, "stage": "import_ir", "name": name, "ir_stage": stage,
           "dialect": got.get("dialect"), "lines_total": len(text_lines),
           "shown": len(pick), "sha256": got.get("sha256"), "text": body_text + "\n",
           "elapsed_ms": _ms(t0)}
    if lines is None and at is None and len(text_lines) > IR_LINES_DEFAULT:
        out["note"] = (f"the first {IR_LINES_DEFAULT} of {len(text_lines)} lines; "
                       "lines: \"lo-hi\" reads more")
    return 200, out


def diff_summary(prev: Optional[dict], new: dict) -> Optional[dict]:
    if not isinstance(prev, dict):
        return None
    from .sassdiff_ops import _diff_function
    pf, nf = prev.get("functions") or {}, new.get("functions") or {}
    preg = (prev.get("import") or {}).get("registers") or {}
    nreg = (new.get("import") or {}).get("registers") or {}
    per = {}
    tot = {"rows_before": 0, "rows_after": 0, "added": 0, "removed": 0,
           "changed": 0, "renamed_only": 0, "encoding_only": 0}
    for fn in sorted(set(pf) | set(nf)):
        ra = [r for r in (pf.get(fn) or {}).get("split_insns") or [] if "label" not in r]
        rb = [r for r in (nf.get(fn) or {}).get("split_insns") or [] if "label" not in r]
        a, b = [r.get("sass", "") for r in ra], [r.get("sass", "") for r in rb]
        # each row's instruction word, so a control-word-only change is not identical
        st = _diff_function(a, b, [r.get("ic") or None for r in ra],
                            [r.get("ic") or None for r in rb])["stats"]
        d = {"rows_before": len(a), "rows_after": len(b),
             "added": st["added"], "removed": st["removed"],
             "changed": st["changed"], "renamed_only": st["renamed_only"],
             "encoding_only": st["encoding_only"],
             "registers_before": preg.get(fn), "registers_after": nreg.get(fn)}
        if fn not in pf:
            d["new_function"] = True
        if fn not in nf:
            d["gone_function"] = True
        per[fn] = d
        for k in tot:
            tot[k] += d[k]
    return {"sass_rows_changed": tot["added"] + tot["removed"] + tot["changed"],
            **tot,
            "identical": all(d["added"] == d["removed"] == d["changed"] == 0
                             and d["renamed_only"] == d["encoding_only"] == 0
                             for d in per.values()),
            "functions": per}


def compat_says_specific(cubin: bytes) -> Optional[bool]:
    """The ``.nv.compat`` accelerator bit (format 2, attribute 0x09): True for an
    arch-specific ``a`` build, False for plain or ``f``, None when absent. The
    ptxas in nvidia-cutlass-dsl 4.5.2 omits it even for ``-arch sm_100a``
    (measured 2026-09-26)."""
    try:
        data = _bundle().elf_sections(cubin).get(".nv.compat")
    except Exception:
        return None
    if not data:
        return None
    j = 0
    while j + 4 <= len(data):
        fmt, attr = data[j], data[j + 1]
        value = int.from_bytes(data[j + 2:j + 4], "little")
        if fmt == 2 and attr == 0x09:
            return value == 1
        if fmt == 4:
            j += 4 + value
        elif fmt in (1, 2, 3):
            j += 4
        else:
            return None
    return None


_NOTED_ARCH = re.compile(rb"-arch[= ]+(sm_[0-9]{2,3}[af]?)\b")


def _cubin_arch_ok(cubin: bytes, bundle_arch: str) -> Tuple[Optional[str], Optional[str]]:
    """``(why, note)``: ``why`` when the cubin's ``a`` bit (or, without
    ``.nv.compat``, its recorded ``-arch``) disagrees with the bundle's arch;
    with neither the bundle is taken at its word and ``note`` says so. An ``f``
    bundle arch passes on a plain cubin: nothing in a cubin tells ``f`` apart."""
    sm = _bundle().elf_arch(cubin)
    flag = compat_says_specific(cubin)
    note = None
    if flag is None:
        noted = [m.group(1).decode() for m in _NOTED_ARCH.finditer(cubin)
                 if re.match(r"sm_%d[af]?$" % sm, m.group(1).decode())]
        if not noted:
            return None, ("the cubin does not say whether it is an "
                          "arch-specific build (no .nv.compat accelerator "
                          "bit, no -arch note); the bundle's %s is taken as "
                          "given" % bundle_arch)
        got = noted[0]
        note = ("the cubin's .nv.compat has no accelerator bit (an older "
                "ptxas); its compiler's own -arch %s decides" % got)
    else:
        got = "sm_%d%s" % (sm, "a" if flag else "")
    if bundle_arch.endswith("a") != got.endswith("a"):
        return (f"bundle.json says {bundle_arch}, but the cubin is {got}: an "
                "arch-specific (a) build and a portable one run on different "
                "GPUs"), None
    return None, note


def builds_ours(cfg: _OpConfig) -> bool:
    """Whether an import of a request's bundle becomes our own ptxas build of its PTX: on a public serve that runs
    imports (server.import_run_switch), which then never stores, versions or runs the uploaded cubin."""
    from .server import import_run_switch, public_switch
    return public_switch() and import_run_switch()


def our_build(marker: Optional[dict]) -> Optional[dict]:
    """The import record's ``ours`` block when the import's working cubin is our build (its ``cubin_sha256`` is the
    record's own), else None."""
    ours = (marker or {}).get("ours")
    sha = (marker or {}).get("cubin_sha256")
    return ours if isinstance(ours, dict) and sha and ours.get("cubin_sha256") == sha else None


def _not_rebuilt_why(cfg: _OpConfig, marker: dict) -> str:
    """Why an import has no build of ours, in one plain line."""
    if not builds_ours(cfg):
        return "this public server does not run imports"
    if not marker.get("cubin_sha256"):
        return "its import did not finish, so import it again"
    v = marker.get("verdict") if isinstance(marker.get("verdict"), dict) else {}
    why, detail = str(v.get("why") or ""), str(v.get("detail") or "")
    if why == "no PTX in the import":
        return "no PTX in the file"
    if why == "no ptxas on this server":
        return "no ptxas on this server builds for its GPU"
    if v.get("final") is False:
        return "our ptxas build did not finish, so import it again"
    if why == _verify()._NO_ASSEMBLE:
        if re.search(r"Unsupported \.version|\.version .* not supported", detail):
            return "PTX newer than our newest ptxas accepts"
        return "PTX our ptxas cannot build"
    if v.get("builds") or v.get("state") == "verified":
        # our ptxas built it, but no build of ours was kept, as for an import made while this serve did not run imports
        return "it was imported before this server ran imports, so import it again"
    return "PTX our ptxas cannot build"     # a refusal before any build, such as a composed cubin's PTX


def public_run_refusal(cfg: _OpConfig, name: str, judged: Optional[str] = None) -> Optional[Tuple[int, dict]]:
    """The refusal of every run, trace, profile or other load of ``name`` on a public serve when it is an import whose
    working cubin is not our own ptxas build (:func:`our_build`), so no uploaded byte reaches a loader there; None
    for a kernel that is not imported, on a serve that is not public, and for our build. The release's starting
    kernels' own cubins pass by sha256, which a public serve has always run.

    ``judged``: the sha256 of the bytes the caller will load (the base the run gate judged, whose read refuses any
    other bytes). Then those bytes must be our build or a starting kernel's, whatever the record says, because an
    import puts its cubin in place before it writes its record, and an import that has not
    written its record yet names its cubin in a pending file (_PENDING). Without it the record decides, as the cheap
    first check before anything is read. The record is the marker, else the import's durable index row
    (launch.records.is_imported), whose judged bytes then decide. Our build passes only while the serve runs
    imports (builds_ours): with KSCOPE_IMPORT_RUN off every import but a starting kernel's refuses."""
    from .server import public_switch
    if not public_switch():
        return None
    from .. import starting_kernels
    shipped = starting_kernels.shipped_cubins()
    if judged is not None and judged in shipped:
        return None                 # the release's own bytes, even from an install cut off before its record
    # whatever row holds the name: a row is no proof of which bytes are in place
    if judged is not None and judged in _pending_shas(cfg, name):
        return _refuse(403, "run", "import_not_rebuilt",
                       f"{name!r} is an imported kernel, and this public server runs only its own ptxas build of an "
                       "import's PTX: its import did not finish, so import it again")
    marker = is_imported(cfg, name)
    if marker is None:
        return None
    allowed = set(shipped)
    ours = our_build(marker) if builds_ours(cfg) else None
    if ours is not None:
        allowed.add(ours["cubin_sha256"])
    if judged is None and not marker.get("cubin_sha256"):
        return None                 # a record cut to its index row: the bytes the gate judges next decide
    if (judged if judged is not None else marker.get("cubin_sha256")) in allowed:
        return None
    why = ("its cubin is not the build its record names, so import it again"
           if judged is not None and ours is not None else _not_rebuilt_why(cfg, marker))
    return _refuse(403, "run", "import_not_rebuilt",
                   f"{name!r} is an imported kernel, and this public server runs only its own ptxas build of an "
                   f"import's PTX: {why}")


def _verify():
    from .. import import_verify
    return import_verify


def _stored_artifact(cfg: _OpConfig, name: str) -> Optional[dict]:
    from ..versions import read_artifact
    try:
        art = read_artifact(cfg.data_dir, name)
    except (OSError, ValueError):
        return None
    return art if _ia.is_import(art) else None


# the PTX a re-import of the same cubin brought, beside its record, for later reruns of its check
_CHECK_PTX = "import_check.ptx"


def _check_input(cfg: _OpConfig, name: str) -> dict:
    """What a rerun of ``name``'s check reads: the stored artifact, with the PTX a later re-import
    of the same cubin brought in place of its own when there is one."""
    art = _stored_artifact(cfg, name) or {}
    try:
        with open(os.path.join(cfg.workdir, name, _CHECK_PTX), encoding="utf-8") as f:
            ptx = f.read()
    except (OSError, ValueError):
        return art
    return dict(art, ptx_source=ptx, **{"import": dict(art.get("import") or {},
                                                        ptx_from="bundle")})


def _keep_check_ptx(cfg: _OpConfig, name: str, ptx: Optional[str]) -> None:
    """Keep ``ptx`` for later reruns, or drop a kept one (None); under the build lock."""
    path = os.path.join(cfg.workdir, name, _CHECK_PTX)
    if ptx:
        with _atomic_output(path, "w", fsync=False) as f:
            f.write(ptx)
    else:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)


def _code_dir(cfg: _OpConfig, name: str) -> str:
    """Where an import's records keep the maps of the code that made them, beside its products."""
    from .. import product_cache
    return os.path.join(cfg.workdir, name, product_cache.DIRNAME)


def _holds(cfg: _OpConfig, name: str, result, cubin: bytes, *, retry_now: bool = False) -> bool:
    """import_verify.holds, and an unverified result only under the code that checked: its words
    are that code's reading of the cubin. A verified one is the verdict store's, whatever reads it."""
    from .. import code_identity
    return _verify().holds(result, cubin, retry_now=retry_now) and (
        result.get("state") == "verified"
        or code_identity.holds(_code_dir(cfg, name), result.get("code")))


def _checked(cfg: _OpConfig, name: str, cubin: bytes, marker: Optional[dict], *,
             art: Optional[dict] = None, retry_now: bool = False, keep: Optional[str] = None) -> dict:
    """The ptxas check of an import's ``cubin`` (import_verify.check): the marker's own when it
    still holds (:func:`_holds`; ``retry_now`` reruns one that is only waiting out its retry
    time) for the same PTX, else a new run on the PTX of ``art`` (default:
    :func:`_check_input`), which records the code that ran it. ``art`` is the artifact, or the
    same keys from an incoming bundle."""
    from .. import code_identity
    iv = _verify()
    prev = (marker or {}).get("verdict")
    if art is None:
        if keep is None and _holds(cfg, name, prev, cubin, retry_now=retry_now):
            return prev
        art = _check_input(cfg, name)
    elif keep is None and _holds(cfg, name, prev, cubin, retry_now=retry_now) \
            and prev.get("ptx_sha256") == iv.ptx_digest(art.get("ptx_source")):
        return prev
    imp = art.get("import") or {}
    with stages.span("import:check"):
        check = iv.check(cubin, art.get("ptx_source"), str(art.get("arch") or ""),
                         work_dir=os.path.join(cfg.workdir, name),
                         ptx_from=imp.get("ptx_from"), dsl=imp.get("dsl"),
                         runs=iv.runs_before(prev, cubin), keep=keep)
    return dict(check, code=code_identity.record(_code_dir(cfg, name)))


def _bundle_input(bundle, secs=None) -> dict:
    """The keys :func:`_checked` reads, from an incoming bundle."""
    ptx, ptx_from, _note = _ia.bundle_ptx(bundle, secs)
    m = bundle.manifest
    return {"ptx_source": ptx, "arch": m["arch"],
            "import": {"ptx_from": ptx_from, "dsl": (m.get("producer") or {}).get("dsl")}}


def _precheck(cfg: _OpConfig, name: str, bundle, *, build_ours: bool = False
              ) -> Tuple[Optional[dict], Optional[Tuple[int, dict]], Optional[dict]]:
    """``(check, refusal, ours)``: the check of an incoming bundle's cubin, run after the import's refusals
    (:func:`_admit`) and before it takes the build lock: it reads only the bundle and can take minutes.
    The check is None when the bundle's PTX cannot be read; the refusal is the memory limit's, when
    reading that PTX passed it. With ``build_ours`` (:func:`builds_ours`) the check always builds, and ``ours`` is
    ``{cubin, ptx}``: our build of the PTX and that PTX, or None when no build of ours took it."""
    try:
        art, refused = _memory_bounded(cfg, _bundle_input, bundle)
    except Exception:
        return None, None, None
    if refused is not None:
        return None, refused, None
    keep = None
    if build_ours:
        kdir = os.path.join(cfg.workdir, name)
        os.makedirs(kdir, exist_ok=True)
        keep = os.path.join(kdir, ".ours.%s.cubin" % uuid.uuid4().hex[:12])
    try:
        check = _checked(cfg, name, bundle.cubin, read_marker(cfg.workdir, name), art=art,
                         retry_now=True, keep=keep)
        ours = None
        if keep is not None and check.get("ours"):
            with open(keep, "rb") as f:
                ours = {"cubin": f.read(), "ptx": art.get("ptx_source")}
            if hashlib.sha256(ours["cubin"]).hexdigest() != check["ours"]["cubin_sha256"]:
                ours = None         # replaced on disk since the check wrote it: no build of ours
    finally:
        if keep is not None:
            with contextlib.suppress(OSError):
                os.unlink(keep)
    return check, None, ours


def _as_our_build(bundle, ours: dict):
    """``bundle`` with our build in place of its cubin, and the PTX it was built from as a file of its own, so
    nothing written from it holds the uploaded cubin's bytes."""
    B = _bundle()
    m = bundle.manifest
    files = dict(bundle.files)
    files[m["cubin"]["path"]] = ours["cubin"]
    man = dict(m, cubin=dict(m["cubin"], sha256=hashlib.sha256(ours["cubin"]).hexdigest()))
    if not m.get("ptx") and isinstance(ours.get("ptx"), str):
        raw = ours["ptx"].encode("utf-8")
        path = "kernel.ptx"
        while path in files:
            path = "_" + path
        files[path] = raw
        man["ptx"] = {"path": path, "sha256": hashlib.sha256(raw).hexdigest()}
    return B.Bundle(man, files)


def _ours_block(upload_check: dict, ours_sha: str) -> dict:
    """The import record's ``ours`` (:func:`our_build`): our build, the upload it stands for, and whether its code
    is the upload's."""
    p = upload_check.get("ptxas") or {}
    o = upload_check.get("ours") or {}
    kind = upload_check.get("differs_in")
    return {"cubin_sha256": ours_sha, "upload_sha256": upload_check.get("cubin_sha256"),
            "ptxas": {"cubin": p.get("cubin"), "used": o.get("used"), "rule": o.get("rule")},
            "same_code": kind not in ("kernels", "code", "registers"),
            "instructions": upload_check.get("instructions") if kind else None}


def _file_is(path: str, sha: Optional[str], *, unreadable_raises: bool = False) -> bool:
    """Whether the file at ``path`` is the cubin ``sha``: an import cut off after its swap leaves another one there,
    which a re-import of the recorded bundle must put back, not call unchanged. A missing
    file is not it, and neither is one that cannot be read, unless ``unreadable_raises``: the unchanged-import test
    raises, before anything is written, so a passing read error fails the import instead of replacing an unchanged
    kernel and dropping its edits."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest() == sha
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        if unreadable_raises:
            raise
        return False


def _write_record(cfg: _OpConfig, name: str, marker: dict) -> None:
    with _atomic_output(marker_path(cfg, name), "w", fsync=False) as f:
        json.dump(marker, f, sort_keys=True)


# beside an import's record on a public serve, from the moment its cubin goes in place until its record names it: the
# incoming cubin's sha256, whose bytes public_run_refusal refuses meanwhile. Kept by a hosted restart
# (studio/cloud/persist.py WORK_ESSENTIAL_NAMES), so a restart between the two refuses them too
_PENDING = "import.pending.json"


def _pending_path(cfg: _OpConfig, name: str) -> str:
    return os.path.join(cfg.workdir, name, _PENDING)


def _pending_shas(cfg: _OpConfig, name: str) -> frozenset:
    """The sha256 of each cubin an import put, or was about to put, in place with no record naming it yet."""
    try:
        with open(_pending_path(cfg, name), encoding="utf-8") as f:
            shas = json.load(f).get("cubin_sha256s")
    except (OSError, ValueError, AttributeError):
        return frozenset()
    return frozenset(s for s in shas if isinstance(s, str)) if isinstance(shas, list) else frozenset()


def _set_pending(cfg: _OpConfig, name: str, shas: frozenset) -> None:
    """Write the pending file, or remove it when ``shas`` is empty; raises OSError."""
    if shas:
        with _atomic_output(_pending_path(cfg, name), "w", fsync=False) as f:
            json.dump({"cubin_sha256s": sorted(shas)}, f)
    else:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(_pending_path(cfg, name))


def _clear_pending(cfg: _OpConfig, name: str) -> None:
    """Once a record names the cubin in place: every cubin pending is gone from there. Never raises."""
    with contextlib.suppress(OSError):
        _set_pending(cfg, name, frozenset())


def _settle_pending(cfg: _OpConfig, name: str, dest: str, cubin_sha: str, prev_marker: Optional[dict]) -> None:
    """After a failed import: its cubin stays pending only while it is in place at ``dest`` and the record does not
    already name it (a rollback put the recorded build back). What earlier cut-off imports left stays. Never
    raises."""
    if _file_is(dest, cubin_sha) and (prev_marker or {}).get("cubin_sha256") != cubin_sha:
        return
    with contextlib.suppress(OSError):
        _set_pending(cfg, name, _pending_shas(cfg, name) - {cubin_sha})


def _save_check(cfg: _OpConfig, name: str, marker: dict, check: dict) -> Optional[str]:
    """Store ``check`` in the import record; the error's words when the write fails (the verdict
    store holds what the check recorded either way). One the record does not keep (``keep`` False:
    a missing or stale libidwalk stopped it) is not written, so the next call checks again."""
    if check.get("keep") is False:
        return None
    try:
        with _atomic_output(marker_path(cfg, name), "w", fsync=False) as f:
            json.dump(dict(marker, verdict=check), f, sort_keys=True)
    except OSError as e:
        return str(e)
    return None


def _store_check(cfg: _OpConfig, name: str, sha: str, check: dict, replaces) -> None:
    """Store a check run outside the build lock in the import record, while it still holds the
    cubin ``sha`` and the result ``replaces``; when the lock is busy, the import holding it
    stores its own check."""
    from ..items.buildlock import build_lock
    with build_lock(cfg.data_dir, name, blocking=False) as lock:
        now = None if lock.busy else read_marker(cfg.workdir, name)
        if now is not None and now.get("cubin_sha256") == sha \
                and now.get("verdict") == replaces:
            err = _save_check(cfg, name, now, check)
            if err:
                print("[import] %s: the ptxas check could not be stored: %s" % (name, err),
                      file=sys.stderr, flush=True)


# what an edit goes by when the check's answer cannot be had: not checked, and not final
_NOT_CHECKED = {"state": "unverified", "why": "not checked yet", "final": False}


def _live_base(cfg: _OpConfig, name: str, marker: dict) -> Optional[Tuple[bytes, str]]:
    """``(cubin, sha256)`` of the import's base cubin on disk, when the record names the same
    bytes; None otherwise (an import under way, or a cubin that cannot be read)."""
    try:
        with open(os.path.join(cfg.workdir, name, name + ".cubin"), "rb") as f:
            cubin = f.read()
    except OSError:
        return None
    sha = hashlib.sha256(cubin).hexdigest()
    return (cubin, sha) if sha == marker.get("cubin_sha256") else None


def _answer_for_bytes(data: bytes, marker: dict) -> dict:
    """The answer for bytes an edit applies to that are not the import's base: verified when the
    verdict store reads these very bytes verified (an edit made while its import read verified);
    else the live import's own answer when it is unverified, or not checked yet."""
    import kerneltools.sassedit as se
    if se.cubin_verdict(bytes(data)).get("state") == "verified":
        return {"state": "verified"}
    prev = marker.get("verdict")
    # an answer of an older schema is checked again, never inherited
    if isinstance(prev, dict) and prev.get("state") != "verified" and prev.get("schema") == _verify().SCHEMA \
            and prev.get("cubin_sha256") == marker.get("cubin_sha256"):
        return prev
    return dict(_NOT_CHECKED)


def ensure_checked(cfg: _OpConfig, name: str,
                   base_path: Optional[str] = None) -> Optional[dict]:
    """The ptxas check's answer that an edit of ``name``'s imported cubin goes by, or None for a
    kernel that is not imported. ``base_path``: the snapshot of the exact bytes the edit applies
    to, which are judged (default: the import's base cubin on disk). Bytes other than the
    import's base (an earlier edit, or a cubin a re-import has since replaced) answer for
    themselves: verified only when the verdict store reads them verified. For the base, the
    stored answer while it holds (import_verify.holds). An answer that is not final is used as
    it is, so an apply never waits on a rerun; once it is due again, its rerun starts in the
    background and stores its answer for the next edit. Otherwise (no answer, or one that no
    longer holds) the check runs now, so the edit's input is judged like a native build's, and
    only while the live artifact and the record name the same bytes. It runs without the build
    lock, since it can take minutes; the lock covers only the record write, which is left to a
    running import when the lock is busy, and the edit still goes by the answer. Never raises:
    an answer it cannot have reads "not checked yet" (not final; with libidwalk missing or stale, its
    error, which names the fix), so the edit is not recorded verified."""
    try:
        marker = read_marker(cfg.workdir, name)
        if marker is None:
            return None
        if base_path is None:
            base = _live_base(cfg, name, marker)
            if base is None:
                return dict(_NOT_CHECKED)
        else:
            with open(base_path, "rb") as f:
                data = f.read()
            base = (data, hashlib.sha256(data).hexdigest())
            if base[1] != marker.get("cubin_sha256"):
                return _answer_for_bytes(data, marker)
        cubin, sha = base
        iv, prev = _verify(), marker.get("verdict")
        if _holds(cfg, name, prev, cubin):
            return prev
        if iv.awaiting(prev, cubin):
            _rerun_beside(cfg, name, sha)
            return prev
        art = _check_input(cfg, name)
        if sha != (art.get("import") or {}).get("cubin_sha256"):
            return dict(_NOT_CHECKED)
        check = _checked(cfg, name, cubin, marker, art=art)
    except Exception as e:
        traceback.print_exc()
        # a libidwalk that cannot walk says so and its fix, never "not checked yet"
        return dict(_NOT_CHECKED, why=str(e)) if _verify().unusable(e) else dict(_NOT_CHECKED)
    if check != prev:
        try:        # the edit goes by the answer whether or not the record takes it
            _store_check(cfg, name, sha, check, prev)
        except Exception:
            traceback.print_exc()
    return check


# the reruns running in the background, by (work directory, name): one at a time per import
_RERUNS: Dict[tuple, threading.Thread] = {}
_RERUNS_LOCK = forksafe.fresh(threading.Lock())


def _rerun_beside(cfg: _OpConfig, name: str, sha: str) -> None:
    """Start the rerun of ``name``'s check in the background, unless one is running."""
    key = (os.path.realpath(cfg.workdir), name)
    with _RERUNS_LOCK:
        running = _RERUNS.get(key)
        if running is not None and running.is_alive():
            return
        from .. import items
        from . import background_work
        # carried from the op: the family stays held until the rerun ends, so no delete runs under
        # its check (whose rebuild makes W/<name>/) nor between the op and it; and held, so the idle
        # reap leaves its worker until the verdict is stored for the next edit
        hold = background_work.Hold()
        t = threading.Thread(target=hold.around(items.heads.carried(_rerun)), args=(cfg, name, sha, key),
                             daemon=True, name="import-check-rerun")
        _RERUNS[key] = t
        try:
            t.start()
        except BaseException:
            hold.give_back()
            raise


def _rerun(cfg: _OpConfig, name: str, sha: str, key: tuple) -> None:
    try:
        marker = read_marker(cfg.workdir, name)
        base = _live_base(cfg, name, marker) if marker is not None else None
        art = _check_input(cfg, name)
        if base is None or base[1] != sha or sha != (art.get("import") or {}).get("cubin_sha256"):
            return
        check = _checked(cfg, name, base[0], marker, art=art, retry_now=True)
        _store_check(cfg, name, sha, check, marker.get("verdict"))
    except Exception:
        traceback.print_exc()
    finally:
        with _RERUNS_LOCK:
            if _RERUNS.get(key) is threading.current_thread():
                del _RERUNS[key]


def _join_reruns(timeout: Optional[float] = None) -> None:
    """Wait for the background reruns running now (tests)."""
    with _RERUNS_LOCK:
        running = list(_RERUNS.values())
    for t in running:
        t.join(timeout)


def import_why(cfg: _OpConfig, name: str) -> Optional[str]:
    """Why ``name``'s imported base cubin (the live artifact's) is unverified, in a few words;
    None when it is verified or is not an import."""
    art = _stored_artifact(cfg, name)
    if art is None:
        return None
    got = import_verdict(cfg.workdir, name, (art.get("import") or {}).get("cubin_sha256"))
    return None if got["state"] == "verified" else got.get("why")


def import_memory_max() -> Optional[int]:
    """The install's cap, None for unlimited, or zero to refuse imports alone on a bad setting."""
    try:
        return person_cgroups.memory_max()
    except ValueError:
        return 0


def import_memory_refusal(cap: int) -> Tuple[int, dict]:
    size = f"{cap >> 30} GiB" if cap % (1 << 30) == 0 else f"{cap / (1 << 20):g} MiB"
    return _refuse(413, "memory", "import_memory_limit",
                   f"The import could not fit within this serve's per-person memory limit of {size}.")


@contextlib.contextmanager
def _import_memory_bound(cap: Optional[int], inherited: int):
    # The limit is the whole worker's, so its other threads (the KernelBox session, the control thread, a phase-B
    # build) share it while the step runs: they belong to the same person, whose memory this is.
    if cap is None:
        yield
        return
    used = person_cgroups.charged()
    allowance = cap if used is None else cap - used - (512 << 20)
    if allowance <= 0:
        raise MemoryError
    from .guest_build import _status_kib
    # what the worker holds now: its VmData when /proc/self/status is readable. A person's lane worker forks inside
    # the read jail, which hides it, so there the base is the larger of the size the backend had before the jail
    # and the worker's peak resident size, plus WORKER_MAPS_SLACK for what RLIMIT_DATA counts beyond those (thread
    # stacks, malloc arenas, native libraries' writable maps), so the limit cannot fall below what the worker holds
    data = _status_kib("VmData") << 10
    if not data:
        data = max(inherited, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10) + WORKER_MAPS_SLACK
    previous = resource.getrlimit(resource.RLIMIT_DATA)
    soft = data + allowance
    for old in previous:                              # never raise a limit that is already lower
        if old != resource.RLIM_INFINITY:
            soft = min(soft, old)
    resource.setrlimit(resource.RLIMIT_DATA, (soft, previous[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_DATA, previous)


def _memory_bounded(cfg: _OpConfig, step, *args, **kwargs):
    """``(step's result, None)``, or ``(None, the import_memory_limit refusal)`` when ``step``, a pure step
    whose memory grows with the upload and which writes nothing, passed the person's memory limit. The limit
    is restored before the refusal is built."""
    cap, inherited = getattr(cfg, "import_memory", (None, 0))
    try:
        with _import_memory_bound(cap, inherited):
            return step(*args, **kwargs), None
    except (MemoryError, RuntimeError) as e:
        # a thread's stack counts against RLIMIT_DATA too, so a full allowance can also refuse a new thread
        if cap is None or (isinstance(e, RuntimeError) and "can't start new thread" not in str(e)):
            raise
        return None, import_memory_refusal(cap)


def _op_import_binary(cfg: _OpConfig, body: dict, *, name: Optional[str] = None) -> Tuple[int, dict]:
    """Import a DSL bundle as ``imp__<subject>`` (module docstring). ``name`` imports it under that
    name instead, for a caller in this process: the starting kernels' install (tutorial.py:import_kernel)
    names a release's DSL kernel as the workspace knows it. It is no request key, because import_launch
    finds a kernel by its subject and could not reach a kernel the request had named."""
    if getattr(cfg, "import_memory", (None, 0))[0] == 0:
        return _refuse(503, "memory", "import_memory_config",
                       "This serve's per-person memory limit is invalid. Ask the owner to check KSCOPE_PERSON_MEM_MAX.")
    t0 = time.monotonic()
    if not isinstance(body, dict):
        return _refuse(400, "request", "bad_request", "the body must be an object")
    subj_hint = body.get("subject")
    if subj_hint is not None and not isinstance(subj_hint, str):
        return _refuse(400, "request", "bad_type", "'subject' must be a string")
    src, form, bad = _source(cfg, body)
    if bad is not None:
        return bad
    if form == "chunk":
        return _chunk(cfg, body)
    B = _bundle()
    try:
        with stages.span("import:validate"):
            bundle = B.validate_bundle(src)
    except B.BundleError as e:
        return _refuse(400, "validate", e.code,
                       f"the bundle was refused: {e.message}")
    m = bundle.manifest
    # The capture, independent of the studio target, determines the cubin's architecture. The cubin's own
    # record counts too, so a bundle cannot relabel CUDA-only code (edit_suspension.cubin_sm).
    from rsi_core.edit_suspension import cubin_sm
    if refused := advanced_arch_refusal("import_binary", m["arch"], cubin_sm(bundle.cubin)):
        return refused
    subject = m["subject"]
    if subj_hint is not None and subj_hint != subject:
        return _refuse(400, "request", "subject_mismatch",
                       f"'subject' says {subj_hint!r} but the bundle is "
                       f"{subject!r}")
    # A request's bundle on a public serve keeps no launch (import_launches._bundle_launch). The starting
    # kernels' install, the one caller that names its kernel, imports the release's own bundles and keeps
    # theirs, also in the install a public serve starts, which inherits KSCOPE_PUBLIC.
    from .server import public_switch
    release = name is not None      # the starting kernels' install: the release's own bundles, kept as they are
    keep_launch = release or not public_switch()
    build_ours = not release and builds_ours(cfg)
    name = _ia.artifact_name(subject) if name is None else name
    if len(name) > _MAX_NAME:
        return _refuse(400, "request", "bad_subject",
                       f"the artifact name {name!r} is over {_MAX_NAME} chars")
    from .. import items
    # a request with no subject names its kernel only in the bundle: its family is held from here,
    # before the first work-dir write, to the op's end (items.family.ensure)
    with items.family.ensure(cfg.data_dir, name, what="import_binary"):
        # the refusals come before the check, so a refused import runs no ptxas and records nothing
        refused, _admitted = _admit(cfg, bundle, name)
        if refused is not None:
            return refused
        # the request names its kernel only in the bundle, so the op worker scoped its tools to no
        # kernel, and nvdisasm and ptxas could read nothing the import staged in the kernel's
        # directory: they get that directory, as a build's tools get its kernel's
        from .op_worker import _op_tool_scope
        with _op_tool_scope(cfg, {"name": name}):
            check, refused, ours = _precheck(cfg, name, bundle, build_ours=build_ours)
            if refused is not None:
                return refused
            # a public serve that runs imports keeps the launch of our build, which it runs, and of nothing else
            keep_launch = keep_launch or ours is not None
            from ..items.buildlock import build_lock
            with build_lock(cfg.data_dir, name):
                return _import_locked(cfg, bundle, name, form, t0, check=check, keep_launch=keep_launch,
                                      ours=ours)


def _admit(cfg: _OpConfig, bundle, name: str):
    """The import's refusals, run before its check and again under the build lock: ``(refusal,
    None)``, or ``(None, (artifact directory, arch note, the cubin's sections))``."""
    m = bundle.manifest
    subject = m["subject"]
    fname = f"{name}.json"
    why = reserved_name_error(name)
    if why is not None:
        return _refuse(400, "request", RESERVED_NAME_CODE, why, hint=RESERVED_NAME_HINT), None
    row = index_row(cfg.data_dir, name)
    from ..versions import artifact_claimed
    if artifact_claimed(cfg.data_dir, name) and not (
            isinstance(row, dict) and row.get("origin") == _ia.ORIGIN):
        return _refuse(409, "request", "name_taken",
                       f"artifact {fname!r} exists and is not an import, so an "
                       f"import of {subject!r} will not overwrite it"), None
    # a new kernel never takes a build's scratch name; a re-import of one that holds it keeps it
    why = new_kernel_scratch_error(cfg.data_dir, name)
    if why is not None:
        return _refuse(400, "request", RESERVED_NAME_CODE, why, hint=RESERVED_NAME_HINT), None
    # two subjects sanitising to one name (`x.a`, `x_a`) are two kernels
    held = ((row or {}).get("subject")
            or (read_marker(cfg.workdir, name) or {}).get("subject"))
    if isinstance(held, str) and held != subject:
        return _refuse(409, "request", "subject_collision",
                       f"artifact {fname!r} holds subject {held!r}; "
                       f"{subject!r} maps to the same name, so it will not "
                       "replace it: choose a subject that differs after "
                       "every character outside [A-Za-z0-9_-] becomes '_'"), None
    kdir, dir_err = _artifact_dir(cfg.workdir, name)
    if dir_err is not None:
        return _refuse(400, "request", "bad_name", dir_err), None
    # the cubin's own facts; a re-import of the held cubin meets them too
    why, arch_note = _cubin_arch_ok(bundle.cubin, m["arch"])
    if why is not None:
        return _refuse(400, "validate", "arch_mismatch", why), None
    try:
        secs = _ia.elf_sections(bundle.cubin)
    except Exception as e:
        return _refuse(400, "validate", "bad_cubin", f"the cubin's sections "
                       f"cannot be read: {type(e).__name__}: {e}"), None
    missing = [k["symbol"] for k in m["kernels"] if ".text." + k["symbol"] not in secs]
    if missing:
        have = sorted(n[len(".text."):] for n in secs if n.startswith(".text."))
        return _refuse(400, "validate", "unknown_kernel",
                       "bundle.json lists kernel symbol(s) %s that the cubin "
                       "does not define; the cubin has %s" % (missing, have[:8])), None
    return None, (kdir, arch_note, secs)


def _import_locked(cfg: _OpConfig, bundle, name: str, form: str, t0: float,
                   *, check: Optional[dict] = None, keep_launch: bool,
                   ours: Optional[dict] = None) -> Tuple[int, dict]:
    """The import under the kernel's build lock, as the kernel's maker (items.heads.kernel_write):
    a kernel deleted since this import began is refused before anything is written."""
    from .. import items
    try:
        with items.heads.kernel_write(cfg.data_dir, name, maker=True):
            return _import_written(cfg, bundle, name, form, t0, check=check, keep_launch=keep_launch, ours=ours)
    except items.ItemError as e:
        if e.code != "kernel_gone":
            raise
        return _refuse(409, "conflict", e.code, str(e))


def _import_written(cfg: _OpConfig, bundle, name: str, form: str, t0: float,
                    *, check: Optional[dict] = None, keep_launch: bool,
                    ours: Optional[dict] = None) -> Tuple[int, dict]:
    from ..versions import (alias_version_id, has_artifact, read_artifact, record_proof,
                            restore_current_cubin, retire_plain_artifact, snapshot_version,
                            writes_plain_artifact)
    from .recompile_persist import compile_generation_transition, origin_block, put_in_place
    ours_block = moved_from = None
    if ours is not None:
        # a public serve that runs imports: from here on the import is our build of its PTX, so nothing below writes,
        # versions or runs the uploaded cubin. Our build is checked as itself, like a native build
        ours_block = _ours_block(check, hashlib.sha256(ours["cubin"]).hexdigest())
        moved_from = ours_block["upload_sha256"]
        bundle, check = _as_our_build(bundle, ours), None
    m = bundle.manifest
    subject = m["subject"]
    fname = f"{name}.json"
    out_path = os.path.join(cfg.data_dir, fname)     # written only without an item store
    plain = writes_plain_artifact(cfg.data_dir)
    # again under the lock: another import may have taken the name while the check ran
    refused, admitted = _admit(cfg, bundle, name)
    if refused is not None:
        return refused
    kdir, arch_note, secs = admitted
    dest = os.path.join(kdir, name + ".cubin")
    cubin_sha = m["cubin"]["sha256"]
    kernels = [k["symbol"] for k in m["kernels"]]
    dsl = m["producer"]["dsl"]

    prev_marker = read_marker(cfg.workdir, name)
    cur_vid = None
    try:
        cur_vid = alias_version_id(cfg.data_dir, fname)
    except Exception:
        cur_vid = None
    from .. import code_identity, product_cache
    code_dir = os.path.join(kdir, product_cache.DIRNAME)     # derived, so a hosted restart drops it
    if (prev_marker and prev_marker.get("cubin_sha256") == cubin_sha
            and cur_vid and prev_marker.get("version_id") == cur_vid
            and has_artifact(cfg.data_dir, name) and _file_is(dest, cubin_sha, unreadable_raises=True)
            and code_identity.holds(code_dir, prev_marker.get("code"))):
        # the record and the file both name this cubin, so no import of it is pending (a pending file left by a
        # worker that died after writing this record goes)
        _clear_pending(cfg, name)
        # the same cubin, read by the same code, perhaps with a new launch (KSCOPE_LAUNCH=all);
        # an import made before the ptxas check existed gets it now. Other code derives it again:
        # the rows, flow and timing are its reading of the cubin
        # the incoming bundle's PTX: a re-import that adds PTX is checked on it, and keeps it
        # for later reruns when the stored artifact's differs
        incoming, refused = _memory_bounded(cfg, _bundle_input, bundle, secs)
        if refused is not None:
            return refused
        if check is None:
            check = _checked(cfg, name, bundle.cubin, prev_marker, retry_now=True, art=incoming)
        unsaved = None
        try:
            stored = (_stored_artifact(cfg, name) or {}).get("ptx_source")
            _keep_check_ptx(cfg, name, incoming["ptx_source"]
                            if incoming["ptx_source"] != stored else None)
        except OSError as e:
            unsaved = str(e)
        # our build of this upload's PTX is the cubin already held: its record now names this upload, so an import
        # made before the switch went on runs once imported again
        kept = dict(prev_marker, ours=ours_block) if ours_block and ours_block != prev_marker.get("ours") else None
        if kept is not None and check.get("keep") is False:
            # a check the record does not keep (_save_check) still leaves the record naming our build
            try:
                _write_record(cfg, name, kept)
            except OSError as e:
                unsaved = str(e)
        elif kept is not None or check != prev_marker.get("verdict"):
            unsaved = _save_check(cfg, name, kept or prev_marker, check) or unsaved
        launch_reply = _bundle_launch(cfg, name, bundle, keep=keep_launch, moved_from=moved_from)
        return 200, {"ok": True, "stage": "done", "name": name,
                     **({"launch": launch_reply}
                        if launch_reply is not None else {}),
                     # only once the record names our build, which is what lets it run
                     **({"ours": ours_block} if ours_block and not unsaved else {}),
                     "artifact": fname, "subject": subject, "dsl": dsl,
                     "arch": m["arch"], "unchanged": True,
                     "verdict": _verify().brief(check),
                     "version_id": cur_vid,
                     "previous_version_id": prev_marker.get(
                         "previous_version_id"),
                     "kernels": kernels, "diff": None,
                     "cubin": os.path.join(name, name + ".cubin"),
                     "cubin_sha256": cubin_sha,
                     "elapsed_ms": _ms(t0),
                     "notes": ["the artifact already holds this exact cubin "
                               "(sha256 %s); nothing was written"
                               % cubin_sha[:16]]
                     + (["the ptxas check could not be stored: %s" % unsaved]
                        if unsaved else [])}

    stage_cubin = os.path.join(kdir, ".staging.%s.cubin" % uuid.uuid4().hex[:12])
    try:
        with open(stage_cubin, "wb") as f:
            f.write(bundle.cubin)
        try:
            with stages.span("import:build"):
                built, refused = _memory_bounded(cfg, _ia.build, bundle, stage_cubin, name=name)
            if refused is not None:
                return refused
            art, sidecars = built
        except _ia.ImportBuildError as e:
            return _refuse(400, e.stage, e.code, e.message)
        if arch_note:
            art["notes"].append(arch_note)
        if ours_block is not None:
            # the SASS here is our build of the upload's PTX, so the first note says so
            art["notes"][0] = _ia.our_build_note(dsl, ours_block["ptxas"].get("used"), m["arch"],
                                                 same_code=ours_block["same_code"])
    finally:
        with contextlib.suppress(OSError):
            os.unlink(stage_cubin)
    try:
        irdir = os.path.join(kdir, _ia.IR_DIR)
        bysha = os.path.join(irdir, "by-sha")
        for d in (irdir, bysha):
            if os.path.islink(d):
                return _refuse(400, "persist", "bad_sidecar_dir",
                               f"{d} is a symlink")
            os.makedirs(d, exist_ok=True)
        for rel, text in sidecars.items():
            raw = text.encode("utf-8")
            sha = hashlib.sha256(raw).hexdigest()
            p = os.path.join(bysha, sha)
            if not os.path.exists(p):
                with _atomic_output(p, "wb", fsync=False) as f:
                    f.write(raw)
            with _atomic_output(os.path.join(kdir, rel), "wb",
                                fsync=False) as f:
                f.write(raw)
    except OSError as e:
        return _refuse(500, "persist", "sidecar_write",
                       f"could not write the IR sidecars: {e}")

    # verified like a native build when this server's ptxas rebuilds its PTX to the same code;
    # checked before the cubin goes live, so the record says it soon after
    if check is None:
        check = _checked(cfg, name, bundle.cubin, prev_marker, art=art, retry_now=True)
    # the new artifact carries its own PTX
    with contextlib.suppress(OSError):
        _keep_check_ptx(cfg, name, None)

    try:
        prev_art = read_artifact(cfg.data_dir, name)
    except (OSError, ValueError):
        prev_art = None
    diff = diff_summary(prev_art, art)

    from ..versions import _canonical
    from ..sasspatch import sha256_bytes
    art_blob = _canonical(art)
    # with an item store, the version saved below is the artifact
    files = {dest: bundle.cubin, **({out_path: art_blob} if plain else {})}
    from .server import public_switch
    # Only for bytes not already in place: the record of a cubin already there still governs it
    pending = public_switch() and ours_block is None and not _file_is(dest, cubin_sha)
    if pending:
        # the cubin goes in place below and its record is written last, so on a public serve its sha256 is written
        # first in a file of its own: a run of these bytes, or a restart, before the record refuses them
        # (public_run_refusal). It names only these bytes, so it refuses no other kernel and changes no record
        try:
            _set_pending(cfg, name, _pending_shas(cfg, name) | {cubin_sha})
        except OSError as e:
            return _refuse(500, "persist", "pending_write", f"could not write the import's pending file: {e}")
    try:
        with compile_generation_transition(cfg, name, arch=m["arch"], has_cubin=True,
                                           files=files) as (invalidated, staged):
            put_in_place(staged, dest)
            if plain:
                put_in_place(staged, out_path)
                record_proof(out_path, sha256_bytes(art_blob))
    except BaseException:
        if pending:
            _settle_pending(cfg, name, dest, cubin_sha, prev_marker)
        raise

    # the picker and the page's header show the row's kernel: the subject for an import named after it,
    # else the name the importer chose (a starting kernel's), which the person knows it by
    shown = art["kernel"] if name == _ia.artifact_name(subject) else name
    index_entry = {"kernel": shown, "arch": m["arch"], "file": fname,
                   "compiled": True, "live": True, "origin": _ia.ORIGIN,
                   "dsl": dsl, "subject": subject,
                   "bytes": len(art_blob)}
    from ..catalog_heads import drop_picker_row, picker_row, put_picker_row
    # the row before the version: an import cut off between them leaves a row of its own origin,
    # which its resumed import passes (_admit), never a version under another kernel's name
    from ..items import ItemError
    try:
        prev_row = picker_row(cfg.data_dir, name)
    except ItemError:
        prev_row = None
    version, version_warning = None, None
    try:
        put_picker_row(cfg.data_dir, index_entry)
    except Exception as e:
        if plain:
            raise
        # with an item store the cubin is already swapped, so a row that cannot be written fails the
        # import the way a version that cannot be saved does, below
        version_warning = "picker row not written: %s: %s" % (type(e).__name__, e)
    if version_warning is None:
        try:
            version = snapshot_version(
                cfg.data_dir, art, artifact_file=fname, label=name,
                index_entry=index_entry, cubin_path=dest, art_canonical=art_blob,
                origin=origin_block(cfg, name))
        except Exception as e:
            version_warning = ("immutable version snapshot failed: %s: %s"
                               % (type(e).__name__, e))
    if version_warning is not None and not plain:
        # With an item store the version is the artifact, so the import is done only once it is
        # saved; the cubin swapped in belongs to no version, so the current version's goes back.
        restore_current_cubin(cfg.data_dir, name, dest)
        if pending:
            _settle_pending(cfg, name, dest, cubin_sha, prev_marker)
        # and the picker row goes back to the version still current (none on a first import); a
        # store too full for the row may refuse this too, and the refusal below still stands
        try:
            if prev_row:
                put_picker_row(cfg.data_dir, prev_row)
            else:
                drop_picker_row(cfg.data_dir, name)
        except Exception:
            pass
        return _refuse(500, "version", "version_not_saved",
                       f"The import was checked, but its version could not be saved "
                       f"({version_warning}), so {name!r} keeps its previous state.")
    if not plain:
        retire_plain_artifact(cfg.data_dir, name)
    vid = version.get("id") if version else None
    prev_vid = cur_vid if cur_vid != vid else (prev_marker or {}).get(
        "previous_version_id")
    if vid:
        vh = version.get("hashes") or {}
        if vh.get("cubin_sha256"):
            record_proof(dest, vh["cubin_sha256"])
    marker = {"schema": MARKER_SCHEMA, "subject": subject, "dsl": dsl,
              "dsl_version": m["producer"]["version"],
              "cubin_sha256": cubin_sha, "bundle_sha": bundle.digest,
              "version_id": vid, "previous_version_id": prev_vid,
              "imported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              # a check the record does not keep (import_verify.check) leaves the next call to check
              "form": form, "verdict": None if check.get("keep") is False else check,
              "code": code_identity.record(code_dir),
              **({"ours": ours_block} if ours_block else {})}
    # The record keeps every cubin ever imported and every stored launch across
    # re-imports (§8.4).
    cubins = dict((prev_marker or {}).get("cubins") or {})
    if (prev_marker or {}).get("cubin_sha256") and \
            prev_marker["cubin_sha256"] not in cubins:
        cubins[prev_marker["cubin_sha256"]] = prev_marker.get("version_id")
    cubins[cubin_sha] = vid
    marker["cubins"] = cubins
    # DSL kernel names -> symbols: a plan or a run may name either
    marker["kernels"] = [{"symbol": k["symbol"], "name": k.get("name")}
                         for k in m["kernels"]]
    if (prev_marker or {}).get("launches"):
        marker["launches"] = list(prev_marker["launches"])
    with _atomic_output(marker_path(cfg, name), "w", fsync=False) as f:
        json.dump(marker, f, sort_keys=True)
    _clear_pending(cfg, name)           # the record names this import's cubin now
    now = time.time()
    ev = {"kind": "import", "t": int(now),
          "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
          "name": name, "subject": subject, "dsl": dsl,
          "arch": m["arch"], "version_id": vid,
          "previous_version_id": prev_vid, "cubin_sha256": cubin_sha,
          "captured_at": m["producer"].get("captured_at"),
          "host": m["producer"].get("host"), "form": form,
          "diff": ({k: v for k, v in diff.items() if k != "functions"}
                   if diff else None)}
    try:
        seq = append_event(cfg.data_dir, ev)
    except OSError as e:
        seq = None
        art["notes"].append("the import event could not be recorded: %s" % e)
    # a bundle's launch.json goes through import_launch's admission (§8.4)
    launch_reply = _bundle_launch(cfg, name, bundle, keep=keep_launch, moved_from=moved_from)
    return 200, {
        "ok": True, "stage": "done", "name": name, "artifact": fname,
        **({"launch": launch_reply} if launch_reply is not None else {}),
        "subject": subject, "dsl": dsl,
        "dsl_version": m["producer"]["version"], "arch": m["arch"],
        "verdict": _verify().brief(check),
        "version_id": vid, "previous_version_id": prev_vid,
        "kernels": kernels, "diff": diff,
        "cubin": os.path.join(name, name + ".cubin"),
        "cubin_sha256": cubin_sha,
        **({"ours": ours_block} if ours_block else {}),
        "ir_stages": [s["stage"] for s in art.get("ir_stages") or []],
        "patches_invalidated": invalidated,
        "event_seq": seq, "elapsed_ms": _ms(t0),
        **({"version_row": {"desc": version,
                            "aliases": {fname: vid, "current:" + name: vid}}}
           if vid else {}),
        **({"version_warning": version_warning} if version_warning else {}),
        "notes": art.get("notes", []),
    }


IMPORT_LAUNCH_KEYS = frozenset({"subject", "launch", "files"})


def _op_import_launch(cfg, body: dict) -> Tuple[int, dict]:
    """POST /api/import_launch: store one captured launch of an imported
    kernel (docs/IMPORT_BINARY.md §8.4)."""
    t0 = time.monotonic()
    if not isinstance(body, dict):
        return _refuse(400, "request", "bad_request",
                       "the body must be an object")
    subject = body.get("subject")
    if not isinstance(subject, str) or not subject:
        return _refuse(400, "request", "bad_type",
                       "'subject' must be the import's subject string")
    obj = body.get("launch")
    if not isinstance(obj, dict):
        return _refuse(400, "request", "bad_type",
                       "'launch' must be a lineinfo-split/import-launch@1 "
                       "object")
    name = _ia.artifact_name(subject)
    if len(name) > _MAX_NAME:
        return _refuse(400, "request", "bad_subject",
                       f"the artifact name {name!r} is over {_MAX_NAME} chars")
    held = read_marker(cfg.workdir, name)
    if held is None or held.get("subject") != subject:
        return _refuse(409, "request", "not_imported",
                       f"{subject!r} is not an imported kernel on this serve "
                       f"(no import record for {name!r}): import its bundle "
                       "first")
    try:
        files = _decode_launch_files(body.get("files"))
        rec = validate_launch_record(obj, files)
        if rec.get("subject") != subject:
            raise LaunchRefusal(400, "request", "subject_mismatch",
                                f"'subject' says {subject!r} but the launch "
                                f"is of {rec.get('subject')!r}")
        from ..items.buildlock import build_lock
        with build_lock(cfg.data_dir, name):
            reply = _store_launch_locked(cfg, name, rec, files)
    except LaunchRefusal as e:
        return e.reply
    if not reply.get("current"):
        reply.setdefault("notes", []).append(
            "stored for history: this launch is of an earlier build, and "
            "only a launch of the current base cubin can drive a plan "
            "(§8.5)")
    return 200, dict(reply, ok=True, stage="done", name=name,
                     subject=subject, elapsed_ms=_ms(t0))


class Inbox:
    """Dispatch new inbox arrivals, remembering seen signatures across restarts.
    The first start marks what is there as seen; entries are never moved or deleted."""

    POLL_S = 1.0
    SIG_MAX_FILES = 512
    # 409 busy and 5xx retry up to this many scans; a 4xx refusal is final
    MAX_RETRIES = 5

    def __init__(self, path: str, workdir: str, dispatch,
                 dispatch_launch=None):
        self.path = path
        self.state = os.path.join(workdir, ".import_inbox.json")
        self.dispatch = dispatch
        # a dir sink's launch directory (launch.json, launch/<n>.bin, no
        # bundle.json) goes to import_launch's dispatch (§8.4)
        self.dispatch_launch = dispatch_launch
        self.last: Optional[dict] = None
        self._stop = threading.Event()
        self._thread = None
        self.seen: Dict[str, int] = {}
        self.order: Dict[str, int] = {}
        self.retries: Dict[str, int] = {}

    def _entries(self) -> Dict[str, int]:
        """Entry signatures; ``order`` keeps newest mtimes for arrival order."""
        out: Dict[str, int] = {}
        self.order: Dict[str, int] = {}
        try:
            with os.scandir(self.path) as it:
                for e in it:
                    if e.name.startswith("."):
                        continue           # a sink's temp dir, not yet renamed
                    try:
                        if e.is_symlink():
                            continue
                        if e.is_dir():
                            if not (os.path.isfile(os.path.join(
                                        e.path, "bundle.json"))
                                    or (self.dispatch_launch is not None
                                        and os.path.isfile(os.path.join(
                                            e.path, "launch.json")))):
                                continue
                            out[e.name], self.order[e.name] = self._sig(e.path)
                        elif not e.name.endswith((".tar.gz", ".tgz")):
                            continue
                        else:
                            out[e.name], self.order[e.name] = self._sig(e.path)
                    except OSError:
                        continue
        except OSError:
            pass
        return out

    def _sig(self, path: str) -> Tuple[int, int]:
        """Hash of names, sizes, mtimes, ctimes and inodes, plus the newest mtime;
        ctime catches corrections that restore old mtimes."""
        h = hashlib.sha256()
        newest = 0

        def add(rel, st):
            nonlocal newest
            newest = max(newest, st.st_mtime_ns)
            h.update(("%s\0%d\0%d\0%d\0%d\n" % (
                rel, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
                st.st_ino)).encode("utf-8", "surrogateescape"))
        add(".", os.lstat(path))
        if os.path.isdir(path):
            n = 0
            for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
                dirnames.sort()
                for name in sorted(dirnames + filenames):
                    full = os.path.join(dirpath, name)
                    try:
                        add(os.path.relpath(full, path), os.lstat(full))
                    except OSError:
                        continue
                    n += 1
                    if n >= self.SIG_MAX_FILES:
                        return int(h.hexdigest()[:15], 16), newest
        return int(h.hexdigest()[:15], 16), newest

    def _load(self) -> bool:
        try:
            with open(self.state) as f:
                s = json.load(f)
            if isinstance(s, dict) and isinstance(s.get("seen"), dict):
                self.seen = {str(k): int(v) for k, v in s["seen"].items()}
                return True
        except (OSError, ValueError, TypeError):
            pass
        return False

    def _save(self, present: Optional[Dict[str, int]] = None) -> None:
        # forget only entries that left: trimming by count made old entries
        # unseen again and re-imported them every scan
        if present is not None:
            self.seen = {n: v for n, v in self.seen.items() if n in present}
        try:
            with _atomic_output(self.state, "w", fsync=False) as f:
                json.dump({"schema": "lineinfo-split/import-inbox@1",
                           "seen": self.seen}, f)
        except OSError:
            pass

    def scan_once(self) -> List[dict]:
        """Import unseen entries, oldest first -> the replies."""
        now = self._entries()
        fresh = sorted((self.order.get(n, 0), n, sig) for n, sig in now.items()
                       if self.seen.get(n) != sig)
        replies = []
        # bundles first: a launch needs its import
        fresh.sort(key=lambda t: (self._is_launch(t[1]), t[0], t[1]))
        from . import drain
        for _mt, n, mt in fresh:
            if drain.draining(os.path.dirname(self.state)):
                break                        # a release's drain began: the next serve imports the rest
            if self._is_launch(n):
                code, payload = self._launch_body(n)
                if code == 200:
                    code, payload = self.dispatch_launch(payload)
            else:
                code, payload = self.dispatch({"path": os.path.join(self.path,
                                                                    n)})
            # a busy lane answers 409, and a full box or a busy item store 429
            transient = (code >= 500 or (code in (409, 429)
                                         and payload.get("stage") == "busy")
                         or (self._is_launch(n)
                             and payload.get("code") == "not_imported"))
            key = "%s@%d" % (n, mt)
            tries = self.retries.get(key, 0) + 1
            if transient and tries < self.MAX_RETRIES:
                self.retries[key] = tries
            else:
                self.retries.pop(key, None)
                self.seen[n] = mt
            self.last = {"entry": n, "code": code, "ok": payload.get("ok"),
                         "name": payload.get("name"),
                         "code_word": payload.get("code"),
                         "error": payload.get("error"),
                         "attempt": tries, "t": int(time.time())}
            replies.append(payload)
        if fresh or len(self.seen) > len(now):
            self._save(now)
        return replies

    def _is_launch(self, n: str) -> bool:
        d = os.path.join(self.path, n)
        return (self.dispatch_launch is not None
                and not os.path.isfile(os.path.join(d, "bundle.json"))
                and os.path.isfile(os.path.join(d, "launch.json")))

    def _launch_body(self, n: str) -> Tuple[int, dict]:
        """Read a launch directory without following links -> (status, body)."""
        d = os.path.join(self.path, n)
        nofollow = getattr(os, "O_NOFOLLOW", 0)

        def _read(p, cap):
            fd = os.open(p, os.O_RDONLY | nofollow)
            with os.fdopen(fd, "rb") as fh:
                if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                    raise OSError("not a regular file")
                data = fh.read(cap + 1)
            if len(data) > cap:
                raise OSError("over the cap")
            return data
        try:
            rec = json.loads(_read(os.path.join(d, "launch.json"), 1 << 20))
            files = {}
            ld = os.path.join(d, "launch")
            if os.path.isdir(ld) and not os.path.islink(ld):
                for fn in sorted(os.listdir(ld)):
                    rel = "launch/" + fn
                    if not _LAUNCH_FILE.match(rel):
                        return _refuse(400, "request", "bad_file",
                                       f"{n}: stray file {rel!r}")
                    files[rel] = base64.b64encode(_read(
                        os.path.join(ld, fn), LAUNCH_FILE_MAX_BYTES)).decode()
        except (OSError, ValueError) as e:
            return _refuse(400, "request", "bad_launch",
                           f"{n}: the launch directory cannot be read: {e}")
        if not isinstance(rec, dict):
            return _refuse(400, "request", "bad_launch",
                           f"{n}: launch.json is not an object")
        return 200, {"subject": rec.get("subject"), "launch": rec,
                     "files": files}

    def start(self) -> None:
        if not self._load():
            self.seen = self._entries()     # first start: history is history
            self._save()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="import-inbox")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        from . import drain
        while not self._stop.wait(self.POLL_S):
            if drain.draining(os.path.dirname(self.state)):
                continue                     # a release's drain: the next serve imports it
            try:
                self.scan_once()
            except Exception as e:           # a bad entry must not end the loop
                self.last = {"error": f"{type(e).__name__}: {e}",
                             "t": int(time.time())}

    def status(self) -> dict:
        return {"path": self.path, "seen": len(self.seen), "last": self.last}


def import_status(inbox: Optional[Inbox]) -> dict:
    """The ``imports`` block of GET /api/status."""
    return {"read_roots": read_roots(),
            "inbox": inbox.status() if inbox is not None else None,
            "inline_max_bytes": INLINE_MAX_BYTES,
            "chunk_max_bytes": CHUNK_MAX_BYTES}


__all__ = ["IMPORT_KEYS", "_op_import_binary", "ir_payload", "events_payload",
           "is_imported", "imported_refusal", "Inbox", "import_status",
           "diff_summary", "read_marker",
           "IMPORT_LAUNCH_KEYS", "_op_import_launch", "launch_context",
           "read_launch", "read_launch_file", "artifact_launches",
           "overlay_launches", "launches_digest", "kparams_of",
           "import_cubins", "compat_says_specific", "import_symbol",
           "overlaid_body", "overlay_name", "launch_rows", "read_events",
           "index_row", "MARKER", "ensure_checked", "import_why", "import_verdict",
           "import_check", "overlay_digest"]
