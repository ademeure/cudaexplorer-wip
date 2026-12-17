"""Raw .ncu-rep reports of /api/profile: transport, verified storage and retention, and the
per-instruction SASS page (docs/NCU_SOURCE.md) extracted from them and viewed by row."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import stat
import zlib
from typing import Dict, Optional, Tuple

from .. import captures, items
from rsi_core import mcp as _mcp
from ..kbox_client import KboxMcpError
from ..nofollow import read_bytes_nofollow
from .patches import _find_cubin, _load_patches
from .run import req400
from .validate import _OpConfig


_PROFILE_CALL_TIMEOUT_S = 330.0
_ARTIFACT_READ_CHUNK = 4 * 1024 * 1024
_ARTIFACT_ID_RE = re.compile(r"^[0-9a-f]{24}$")
_REPORT_EXTS = (".ncu-rep", ".ncu-repz")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _fetch_volume_report(res: dict) -> Tuple[Optional[bytes], Optional[str]]:
    """``(raw .ncu-rep bytes, why-not)`` for a ``report_sink="volume"`` profile.

    The server adopted the staged report into its artifact store, so the bytes come back through
    ``artifact_read``, which pages: a 16 MiB report is ~21 MiB of base64 and one read caps at 4 MiB.
    """
    rep = res.get("report") or {}
    art = rep.get("artifact") or {}
    aid = art.get("id")
    if not art.get("stored") or not isinstance(aid, str) or not _ARTIFACT_ID_RE.fullmatch(aid):
        return None, (rep.get("error")
                      or "the worker staged the report on the volume but the "
                         "server did not file it as an artifact"
                      + (f" ({art.get('error')})" if art.get("error") else ""))
    # One admin config for every page, so a token edit cannot change ownership mid-read.
    try:
        config = _mcp.resolve_config(prefer_admin=True)
    except KboxMcpError as e:
        return None, f"could not resolve the credential to read {aid}: {e}"
    chunks, offset, total = [], 0, None
    while True:
        try:
            page = _mcp.call("artifact_read",
                             {"artifact_id": aid, "offset": offset,
                              "max_bytes": _ARTIFACT_READ_CHUNK,
                              "decode_json": False},
                             timeout_s=_PROFILE_CALL_TIMEOUT_S,
                             config=config)
        except KboxMcpError as e:
            return None, f"could not read artifact {aid}: {e}"
        content = page.get("content")
        if not isinstance(content, str):
            return None, f"artifact {aid} returned no content at {offset}"
        chunks.append(content)
        got = page.get("bytes") or len(content)
        offset += got
        total = page.get("total_bytes", total)
        if page.get("eof") or got <= 0:
            break
        if total is not None and offset >= total:
            break
    # A 50 MiB report is 67 MiB of base64: each copy goes as soon as the next exists, so at most two are held.
    text = "".join(chunks)
    chunks.clear()
    try:
        doc = json.loads(text)
        text = None
        ncu = (doc.get("payload") or {}).get("ncu") or {}
        doc = None
        blob = ncu.get("report_b64") or ncu.get("report_zlib_b64")
        zipped = bool(ncu.get("report_zlib_b64"))
        ncu = None
        if not blob:
            return None, f"artifact {aid} carries no .ncu-rep payload"
        raw = base64.b64decode(blob, validate=True)
        blob = None
        if zipped:
            raw = zlib.decompress(raw)
    except (ValueError, TypeError, zlib.error) as e:
        return None, f"artifact {aid} did not decode: {type(e).__name__}: {e}"
    return raw, None


# the ids of a profile run's two captures live with the captures (captures.py), so a tutorial seed
# names them without importing the serve
report_capture_id = captures.report_capture_id
page_capture_id = captures.page_capture_id


def _capture_file(cfg: _OpConfig, iid: str, fname: str) -> Optional[str]:
    """The path of ``fname`` in capture ``iid``, or None when that capture is not kept."""
    try:
        return items.path(cfg.data_dir, captures.CAPTURE, iid, fname)
    except items.ItemError:
        return None


def report_ext_of(filename) -> str:
    """The worker's report extension (ncu reads a .ncu-repz only under that name), else .ncu-rep."""
    return next((e for e in _REPORT_EXTS if str(filename or "").endswith(e)), ".ncu-rep")


# A plain .ncu-rep begins with these bytes; Nsight Compute opens it with a double-click. ncu 2025+ writes .ncu-repz,
# the same file under zstd, which a person's Nsight Compute may not open, so a download is always the plain file
# (plain_report) while the store keeps ncu's own .ncu-repz.
NCU_REP_MAGIC = b"NVR\x00"
# far above any report the worker returns (ncu_capture.MAX_REPORT_MAX_BYTES unpacks to well under this)
_PLAIN_MAX_BYTES = 1 << 30


def plain_report(data: bytes, filename: str) -> Tuple["bytes | bytearray", str]:
    """A stored report as a person downloads it: a .ncu-repz unpacked to the .ncu-rep it holds, under the
    .ncu-rep name; a .ncu-rep as it is. Raises ValueError when the bytes are not a zstd stream of an .ncu-rep."""
    if not filename.endswith(".ncu-repz"):
        return data, filename
    try:
        import zstandard
    except ImportError as e:
        raise ValueError(f"this serve has no zstd decoder (zstandard): {e}") from None
    # ncu writes one zstd frame, and Nsight Compute also opens several, or skippable frames, so each frame that ends
    # starts the next. A 512-byte input step unpacks to at most 128 zstd blocks of 128 KiB, so the cap, checked before
    # each step's output is kept, holds memory within 16 MiB of it, and each frame's end mark tells a whole stream
    # from a cut-short one.
    dec = zstandard.ZstdDecompressor()
    obj, out, at, rest = dec.decompressobj(), bytearray(), 0, b""
    try:
        while at < len(data) or rest:
            if rest:
                chunk, rest = rest, b""
            else:
                chunk, at = data[at:at + 512], at + 512
            if obj.eof:
                obj = dec.decompressobj()
            part = obj.decompress(chunk)
            if len(out) + len(part) > _PLAIN_MAX_BYTES:
                raise ValueError(f"it unpacks to more than {_PLAIN_MAX_BYTES} bytes")
            out += part
            if obj.eof:
                rest = obj.unused_data
    except zstandard.ZstdError as e:
        raise ValueError(f"it is not a zstd stream: {e}") from None
    except MemoryError:
        raise ValueError(f"this serve has no memory to unpack it ({len(out)} bytes so far)") from None
    if not obj.eof:
        raise ValueError("its zstd stream is cut short")
    if not out.startswith(NCU_REP_MAGIC):
        raise ValueError("what it unpacks to is not an .ncu-rep")
    # the buffer itself, not a copy: a copy of a large report could run out of memory after the checks above
    return out, filename[:-1]


def report_downloads(report: dict, run_id: str) -> dict:
    """Public links for recorded bytes and the page's unpacked file, without changing storage."""
    if not report.get("stored") or not report.get("download"):
        return report
    url = f"/api/profile_report?run_id={run_id}"
    return dict(report, download=url, plain_download=url + "&format=plain")


def report_filename(name: str, function: str, stack_version: str, run_id: str, ext: str) -> str:
    """A filename recognisable in Nsight's open dialog: artifact, kernel, patch stack, run id."""
    fn = _SAFE_NAME_RE.sub("_", function)[:48]
    art = _SAFE_NAME_RE.sub("_", name)[:32]
    return f"{art}-{fn}-{stack_version}-{run_id}{ext}"


def _decode_report(rep: dict, max_bytes: int) -> Optional[bytes]:
    """The worker's transported report -> raw .ncu-rep bytes, or None.

    The decompressed size is bounded too (compression is exactly what a 400 MB expansion would
    ride in on), with one byte of slack so an over-cap stream is detected, not truncated.
    """
    blob = rep.get("data_b64")
    if not isinstance(blob, str) or not blob:
        return None
    try:
        raw = base64.b64decode(blob, validate=True)
    except Exception:
        return None
    if rep.get("encoding") == "zlib+b64":
        try:
            d = zlib.decompressobj()
            out = d.decompress(raw, max_bytes + 1)
            if not d.eof or len(out) > max_bytes:
                return None
            raw = out
        except zlib.error:
            return None
    elif len(raw) > max_bytes:
        return None
    return raw


def _count(n) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n >= 0


def _mib(n: int) -> str:
    return f"{n / (1 << 20):.1f} MiB"


def too_big_why(size: int, cap: int, sink: str = "volume") -> str:
    """Why a report over ``cap`` was not kept, with the limit and what makes it fit, in this serve's words: an
    older KernelBox's own reason named a byte count and no way out."""
    from .profile_request import report_ceiling
    most = report_ceiling(sink)                           # the largest report this KernelBox returns on the sink
    raise_it = (f"raise 'report_max_bytes' (at most {_mib(most)}), or " if cap < most else "")
    return (f"the .ncu-rep is {_mib(size)}, over the {_mib(cap)} limit, so it was not kept (a report cut short "
            f"does not open in Nsight Compute): {raise_it}profile fewer sections or fewer launches "
            "('launch_count') so it fits, and run it again")


def _report_bytes(worker_report: dict, *, report_max_bytes: int,
                  report_sink: str = "inline",
                  res: Optional[dict] = None) -> Tuple[Optional[bytes], dict]:
    """``(raw .ncu-rep bytes | None, facts)``: the one fetch of a returned report.

    ``facts`` carries ``why`` (and the worker's size fields) when there are no bytes, and
    ``artifact_id`` for a volume-staged report.
    """
    wr = worker_report if isinstance(worker_report, dict) else {}
    out: dict = {}
    if wr.get("omitted"):
        om = wr["omitted"]
        size, cap = om.get("bytes"), om.get("max_bytes")
        out["why"] = (too_big_why(size, cap, report_sink) if _count(size) and _count(cap) and size > cap
                      else "the worker refused to return the report: " + str(om.get("reason", "unspecified")))
        for k in ("bytes", "max_bytes", "expected_bytes"):
            if k in om:
                out[k] = om[k]
        return None, out
    if wr.get("error"):
        out["why"] = f"the worker could not read the report: {wr['error']}"
        return None, out
    if report_sink == "volume":
        raw, why = _fetch_volume_report(res or {})
        if raw is None:
            out["why"] = why or "the volume-staged report could not be read"
            return None, out
        if len(raw) > report_max_bytes:
            out["why"] = (f"the staged report is {len(raw)} bytes, over the "
                          f"requested report_max_bytes {report_max_bytes}")
            return None, out
        out["artifact_id"] = ((wr.get("artifact") or {}).get("id"))
    else:
        raw = _decode_report(wr, report_max_bytes)
        if raw is None:
            out["why"] = ("the boundary returned no decodable report bytes "
                          "within report_max_bytes (data_b64 absent, corrupt, "
                          "or expanding past the cap)")
            return None, out
    return raw, out


# Retain the newest reports within both caps; pinned, noted and verdict runs are protected. A
# pruned report goes alone: its run and its per-instruction page stay.
_REPORT_KEEP = 40
_REPORT_KEEP_BYTES = 1024 * 1024 * 1024


def _over_caps(cfg: _OpConfig, keep_run: str, *, located=False) -> list:
    """Reports past the global cap, read by type and role without unrelated captures."""
    from ..items import typed
    reports = typed.located(cfg.data_dir, captures.CAPTURE, captures.NCU, role="report")
    kept_n = kept_b = 0
    over = []
    for doc, directory in reversed(reports):
        rid, size = doc["meta"].get("run_id"), doc["meta"].get("bytes") or 0
        if rid == keep_run or (kept_n < _REPORT_KEEP and kept_b + size <= _REPORT_KEEP_BYTES):
            kept_n += 1
            kept_b += size
        else:
            over.append((doc["id"], rid, os.path.basename(directory)) if located
                        else (doc["id"], rid))
    return over


def prune_reports(cfg: _OpConfig, keep_run: str = "") -> list:
    """Keep newest reports and protected runs; a new publication is never an old cap victim."""
    from rsi_core import serve_mode
    if serve_mode.is_private_backend():
        return []    # a person's size limit (serve/usage.py) is the one rule in their workspace
    doomed = _over_caps(cfg, keep_run, located=True)
    if not doomed:
        return []
    try:
        from lineinfo_split.items.run_items import protected_run_ids, protection_guard
        guard = protection_guard(cfg.data_dir, [rid for _iid, rid, _nonce in doomed])
        protected = protected_run_ids(cfg.data_dir, [rid for _iid, rid, _nonce in doomed])
    except Exception:                          # noqa: BLE001 - fail closed
        return []
    expected = {(captures.CAPTURE, iid): nonce for iid, rid, nonce in doomed if rid not in protected}
    if not expected:
        return []
    try:
        gone = items.remove(cfg.data_dir, expected, expected=expected, guard=guard, retire_readers=False)
    except items.ItemError as error:
        if error.code == "kernel_busy":
            return []
        raise
    return [rid for iid, rid, _nonce in doomed if (captures.CAPTURE, iid) in gone]


def _persist_report(cfg: _OpConfig, *, stage, run_id: str, name: str, function: str,
                    stack_version: str, worker_report: dict, requested: bool,
                    report_max_bytes: int, report_sink: str,
                    fetched: Tuple[Optional[bytes], dict]) -> dict:
    """Put the raw .ncu-rep in the run's report capture (``stage``, published after the run) and
    say why in every branch; ``fetched`` is a :func:`_report_bytes` result. The download route
    answers each outcome differently.
    """
    if not requested:
        return {"requested": False, "stored": False,
                "why": "the raw .ncu-rep was not requested — re-run the "
                       "profile with \"report\": true to keep it"}
    wr = worker_report if isinstance(worker_report, dict) else {}
    out: dict = {"requested": True, "stored": False,
                 "max_bytes": report_max_bytes, "sink": report_sink}
    raw, facts = fetched
    out.update(facts)
    if raw is None:
        return out
    fname = report_filename(name, function, stack_version, run_id, report_ext_of(wr.get("filename")))
    try:
        stage.add(fname, raw)
    except OSError as e:
        out["why"] = f"could not write the report to disk: {e}"
        return out
    stage.meta.update(role="report", run_id=run_id, bytes=len(raw))
    out.update({
        "stored": True,
        "filename": fname,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "download": f"/api/profile_report?run_id={run_id}",
        "worker_bytes": wr.get("file_bytes"),
        "why": "",
    })
    return out


SOURCE_EXT = ".source.json"
_SOURCE_ROW_KEYS = ("requested", "stored", "filename", "bytes", "sha256",
                    "function", "sass_sha256", "rows", "samples", "parser",
                    "code", "why", "hint", "offers",
                    # the default profile whose instrumented passes did not finish (profile_request.hardware_part)
                    "cut")


def _extract_report_bytes(raw: bytes, *, ext: str, cubin: bytes, symbol: str,
                          arch: Optional[str], meta: dict) -> dict:
    """The page of a report held as bytes, read through a private temp copy; raises NcuSourceError.

    ncu never opens the file in the report dir, which could be replaced after its check. The temp
    name keeps the worker's extension: ncu reads a .ncu-repz only under that name.
    """
    from .. import toolbox
    from . import ncu_source as ns
    # ncu needs the name, so no memfd
    with toolbox.tool_copy(raw, prefix="kscope_ncu_", suffix=ext) as tmp:
        return ns.extract(tmp, cubin=cubin, symbol=symbol, arch=arch, meta=meta)


def _persist_source(cfg: _OpConfig, *, run_id: str, name: str, function: str,
                    symbol: str, stack_version: str,
                    raw: Optional[bytes], fetch_facts: dict,
                    cubin_bytes: bytes, arch: Optional[str],
                    identity: dict, stage=None,
                    report_ext: str = ".ncu-rep") -> Tuple[dict,
                                                                Optional[dict]]:
    """Extract, prove and store one profile's per-instruction page in the run's page capture
    (``stage``; None stores nothing) -> ``(meta, sidecar)``.

    Without a page ``meta`` says why (ncu missing here, the page not lining up with the cubin, no
    report); the profile's numbers stay valid and the SASS pane says the page is missing.
    """
    from . import ncu_source as ns
    meta: dict = {"requested": True, "stored": False, "function": symbol}
    if raw is None:
        meta.update(code="report_unavailable",
                    why=fetch_facts.get("why")
                    or "the report did not come back, and the page lives in it")
        return meta, None
    try:
        doc = _extract_report_bytes(
            raw, ext=report_ext, cubin=cubin_bytes, symbol=symbol, arch=arch,
            meta={"run_id": run_id, "artifact": name,
                  "stack_version": stack_version, **identity})
    except ns.NcuSourceError as e:
        meta.update(code=e.code, why=str(e))
        if e.hint:
            meta["hint"] = e.hint
        if e.detail:
            meta["detail"] = e.detail
        return meta, None
    except Exception as e:
        meta.update(code="ncu_source_failed", why=f"{type(e).__name__}: {e}")
        return meta, None
    meta.update(sass_sha256=doc["sass_sha256"], rows=len(doc["rows"]),
                samples=(doc.get("totals") or {}).get("samples", 0),
                parser=doc.get("parser"), summary=ns.summary_of(doc))
    if stage is None:
        meta["why"] = ("not stored: a pending (phase-A) profile has no run row to hang the page on")
        return meta, doc
    try:
        # strict JSON: browsers reject NaN
        data = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    except ValueError as e:
        meta.update(code="ncu_source_parse", why=f"the page is not JSON: {e}")
        meta.pop("summary", None)
        return meta, None
    fname = report_filename(name, function, stack_version, run_id, SOURCE_EXT)
    try:
        stage.add(fname, data)
    except OSError as e:
        meta.update(code="write_failed", why=f"could not write the page to disk: {e}")
        return meta, doc
    stage.meta.update(role="source", run_id=run_id)
    meta.update(stored=True, filename=fname, bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(), why="")
    return meta, doc


def _read_stored_report(cfg: _OpConfig, rep: dict, run_id: str, *,
                        stage: str) -> Tuple[Optional[dict], Optional[dict]]:
    """A profile row's stored .ncu-rep, verified against its recorded size and sha256.

    ``({data, filename, sha256}, None)`` or ``(None, refusal)`` with the HTTP code in ``_code``.
    """
    # the recorded filename is sanitized again, for the path and for Content-Disposition
    def reject(status, code, error, **extra):
        return None, {"ok": False, "_code": status, "stage": stage,
                      "code": code, "run_id": run_id, "error": error, **extra}

    fname = os.path.basename(str(rep.get("filename") or ""))
    if not fname or not fname.endswith(_REPORT_EXTS) or _SAFE_NAME_RE.sub("_", fname) != fname:
        return reject(500, "bad_record",
                      f"stored report filename {fname!r} is not a "
                      "sanitized .ncu-rep name")
    want_n, want_sha = rep.get("bytes"), rep.get("sha256")
    if not isinstance(want_n, int) or isinstance(want_n, bool) or want_n < 0 \
            or not isinstance(want_sha, str) or not _SHA256_RE.match(want_sha):
        return reject(500, "bad_record",
                      f"the report record of {run_id} carries no "
                      "size and sha256 to verify its file against")
    path = _capture_file(cfg, report_capture_id(run_id), fname)
    if path is None:
        return reject(410, "report_gone",
                      f"the .ncu-rep recorded for {run_id} is no longer kept",
                      hint="re-run the profile with \"report\": true")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as e:
        return reject(410, "report_gone",
                      f"the .ncu-rep recorded for {run_id} is no "
                      f"longer readable at {fname}: {e}",
                      hint="re-run the profile with \"report\": true")
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return reject(410, "report_gone", f"{fname} is not a regular file")
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(want_n + 1)
    except OSError as e:
        return reject(500, "report_unreadable", f"could not read the .ncu-rep for {run_id}: {e}")
    finally:
        if fd >= 0:
            os.close(fd)
    got_sha = hashlib.sha256(data).hexdigest()
    if len(data) != want_n or got_sha != want_sha:
        return reject(410, "report_changed",
                      f"the .ncu-rep on disk no longer matches what "
                      f"this profile recorded ({len(data)} bytes / "
                      f"{got_sha[:16]} vs {want_n} / "
                      f"{want_sha[:16]}) — refusing to use it "
                      "under this run id",
                      hint="re-run the profile with \"report\": true")
    return {"data": data, "filename": fname, "sha256": got_sha}, None


# view controls change the reply; format=json alone keeps the UI's page
_VIEW_KEYS = ("top", "min_share", "reason", "with_text")
_VIEW_FORMATS = ("json", "text", "page")
_VIEW_MAX_TOP = 100_000
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _profiled_cubin(cfg: _OpConfig, name: str, row: dict) -> Optional[bytes]:
    """The bytes a stored profile ran, found by recorded sha256, or None when no candidate holds them."""
    want = row.get("cubin_sha256")
    if not isinstance(want, str):
        return None
    cands = []
    base = _find_cubin(cfg, name)
    if base:
        cands.append(base)
    pid = row.get("patch_id") or 0
    if pid:
        rec = (_load_patches(cfg.workdir, name).get("patches") or {}).get(str(pid))
        if isinstance(rec, dict) and isinstance(rec.get("cubin"), str):
            cands.append(os.path.join(cfg.workdir, name, os.path.basename(rec["cubin"])))
        cands.append(os.path.join(cfg.workdir, name, f"{name}.p{int(pid)}.cubin"))
    vid = row.get("version_id")
    if isinstance(vid, str):
        from ..versions import descriptor_of, resource_path
        p = resource_path(cfg.data_dir, descriptor_of(cfg.data_dir, vid, kernel=name), "cubin")
        if p is not None and p.startswith(os.path.realpath(cfg.data_dir) + os.sep):
            cands.append(p)
    for p in cands:
        try:
            with open(p, "rb") as f:
                data = f.read()
        except OSError:
            continue
        if hashlib.sha256(data).hexdigest() == want:
            return data
    return None


def _read_page(cfg: _OpConfig, src: dict, run_id) -> Optional[dict]:
    """Run ``run_id``'s stored page, verified against its row's size and hash; None when gone or
    changed."""
    fname = os.path.basename(str(src.get("filename") or ""))
    if not fname.endswith(SOURCE_EXT) or _SAFE_NAME_RE.sub("_", fname) != fname \
            or not isinstance(run_id, str):
        return None
    path = _capture_file(cfg, page_capture_id(run_id), fname)
    if path is None:
        return None
    try:
        data = read_bytes_nofollow(path)
    except OSError:
        return None
    if src.get("sha256") and hashlib.sha256(data).hexdigest() != src["sha256"]:
        return None
    try:
        doc = json.loads(data)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def _row_summary(row: dict) -> dict:
    rec = row.get("profile") or {}
    return {"run_id": row.get("id"), "created_at": row.get("created_at"),
            "function": row.get("function"),
            "stack_version": row.get("stack_version"),
            "patch_id": row.get("patch_id"),
            "profile_mode": row.get("profile_mode"),
            "cubin_sha256": row.get("cubin_sha256"),
            "gpu_type": row.get("gpu_type"), "gpu": row.get("gpu"),
            "version_id": rec.get("version_id"),
            "measured_version_id": row.get("measured_version_id")}


def _validated_view(body: dict) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    """The row view asked for (None for the page itself), or a 400, before any lookup."""
    fmt = body.get("format", "json")
    if fmt not in _VIEW_FORMATS:
        return None, req400(f"'format' must be one of {list(_VIEW_FORMATS)}: "
                             "json (the page, or the row view's rows as "
                             "objects) or text (a legend, then one TSV line "
                             "a row)")
    if fmt == "page" or (fmt == "json" and not any(k in body for k in _VIEW_KEYS)):
        return None, None
    top = body.get("top", 0)
    if isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= _VIEW_MAX_TOP:
        return None, req400(f"'top' must be an int 0..{_VIEW_MAX_TOP}: the "
                             "N hottest rows (0 = every matching row)")
    ms = body.get("min_share", 0)
    if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not 0 <= ms <= 1:
        return None, req400("'min_share' must be a number 0..1: drop rows "
                             "under this share of all samples")
    reason = body.get("reason")
    if reason is not None:
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 64:
            return None, req400("'reason' must be a stall reason the page "
                                 "names (long_sb, barrier, …)")
        reason = reason.strip()
        if reason.startswith("stall_"):
            reason = reason[len("stall_"):]
        from .ncu_source import _REASON_ALIASES
        reason = _REASON_ALIASES.get(reason, reason)
    wt = body.get("with_text")
    if wt is not None and not isinstance(wt, bool):
        return None, req400("'with_text' must be a boolean")
    return {"format": fmt, "top": top, "min_share": ms, "reason": reason,
            "with_text": (fmt == "text") if wt is None else wt,
            "text_asked": wt is True}, None


def _page_texts(cfg: _OpConfig, name: str, row: dict,
                doc: dict) -> Tuple[Optional[Dict[int, str]], Optional[dict]]:
    """``{addr: text}`` of the page's rows from the profiled cubin, proved to be the page's
    listing: ``(texts, None)`` or ``(None, refusal)``."""
    from . import ncu_source as ns
    cubin = _profiled_cubin(cfg, name, row)
    if cubin is None:
        return None, {"ok": False, "stage": "profile-source",
                      "code": "cubin_gone", "name": name,
                      "run_id": row.get("id"),
                      "error": "the cubin this profile ran is no longer on "
                               "disk, so its rows have no SASS text",
                      "hint": "with_text: false answers without it"}
    symbol = doc.get("function") or ((row.get("profile") or {}).get(
        "compare_key") or {}).get("kernel") or row.get("function")
    try:
        dis = ns.disasm_rows(cubin, str(symbol))
    except ns.NcuSourceError as e:
        return None, {"stage": "profile-source", "name": name,
                      "run_id": row.get("id"), **e.as_dict()}
    ident = [[a, f"{ic:032x}" if isinstance(ic, int) else str(ic)] for a, ic, _t in dis]
    if ns.sass_sha256(ident) != doc.get("sass_sha256"):
        return None, {"ok": False, "stage": "profile-source",
                      "code": "text_mismatch", "name": name,
                      "run_id": row.get("id"),
                      "error": "the profiled cubin's listing is not the one "
                               "this page was proved against, so its text "
                               "would sit on the wrong rows",
                      "hint": "with_text: false answers without it"}
    return {a: " ".join(str(t).split()) for a, _ic, t in dis}, None


def _source_view(cfg: _OpConfig, name: str, row: dict, doc: dict, head: dict,
                 v: dict) -> Tuple[int, dict]:
    """A page's sampled rows filtered, ranked and cut, as JSON rows or TSV text."""
    from . import ncu_source as ns
    reasons = ns.page_reasons(doc)
    reason = v["reason"]
    if reason is not None and reason not in reasons:
        return 200, {"ok": False, "stage": "profile-source",
                     "code": "unknown_reason", "name": name,
                     "run_id": row.get("id"),
                     "error": f"this page has no stall reason {reason!r}",
                     "detail": {"reasons": reasons},
                     "hint": "pick one of detail.reasons"}
    texts, text_missing = None, None
    if v["with_text"]:
        texts, bad = _page_texts(cfg, name, row, doc)
        if bad is not None:
            if v["text_asked"]:
                return 200, {**bad, "profile": _row_summary(row)}
            text_missing = f"{bad.get('code')}: {bad.get('error')}"
    with_text = texts is not None
    vr = ns.view_rows(doc, top=v["top"], min_share=v["min_share"], reason=reason, texts=texts)
    t = doc.get("totals") or {}
    out = {**head, "function": doc.get("function"),
           "sass_sha256": doc.get("sass_sha256"),
           "totals": {k: t.get(k, 0) for k in ("samples", "not_issued",
                                               "executed")},
           "reasons": reasons,
           "view": {"format": v["format"], "top": v["top"],
                    "min_share": v["min_share"], "reason": reason,
                    "with_text": with_text},
           **{k: vr[k] for k in ("rows_total", "rows_sampled",
                                 "rows_matched", "rows_shown", "rows_cut")}}
    if vr["rows_cut"]:
        out["more"] = (f"{vr['rows_cut']} more matching row(s) not shown: "
                       "top: 0 lists every one (or raise top); min_share or "
                       "reason narrows them")
    if text_missing:
        out["text_missing"] = text_missing
    if v["format"] == "text":
        # a page of counts alone sampled nothing: its None total reads as 0 samples
        out["text"] = ns.view_text(vr, samples=t.get("samples") or 0,
                                   reason=reason, with_text=with_text)
    else:
        out["rows"] = vr["rows"]
    return 200, out
