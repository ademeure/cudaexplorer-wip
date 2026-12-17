"""``/api/latency_recompute``: latency for the active (patched) cubin.

The stored ``latency`` section comes from the split cubin at recompile time, so
a patch that moves instructions or control bits leaves it describing the old
schedule. This op re-derives ``insns``, ``flow`` and ``latency`` together (a
patch can reorder rows, so joining fresh latency to old split_insns by index
would mislabel timings) from the stack top, else the split cubin: one nvdisasm
pass, no compile, no GPU. Callers that only need the listing can request
an empty list of optional sections to skip timing altogether.

A patch with an immutable snapshot is served from it instead: first the
in-process memo the inline-SASS tail publishes before the version's catalog
write (``version_pending`` until the write lands), then the persisted snapshot
(``versions.resolve_snapshot``), and only then a live recompute. A snapshot is
served only when the code that made its rows, flow and latency is today's
(:func:`analysis_code`); otherwise the patch is recomputed live from its cubin,
as the original always is. Its latency is served only when it was timed with
today's class table (the fingerprint of ``pipeline._latency_calibration``);
otherwise, when the latency is asked for, it is recomputed from the snapshot's
own rows and flow. So a patch and the original never answer from two different
codes or tables."""
from __future__ import annotations

import contextlib
import hashlib
import os
import threading
from rsi_core import forksafe
import time
from typing import Optional, Tuple

from .patches import (_active_cubin, _load_patches, _record_cubin_path,
                      _sha256_file, _verification_gate)
from .. import stages, toolbox
from ..occupancy import canon_arch
from .validate import (_ARCH_RE, _OpConfig, _exc_payload, _ms, _req_name,
                       _validated_arch, unknown_keys)

# every accepted key: an unknown `patchid` must not answer for the active cubin
_LATENCY_KEYS = frozenset({"name", "function", "sections", "arch", "gpu_type", "patch_id", "capture_file"})


# The in-process snapshot memo. The latency op runs in the artifact's lane
# worker, the process that made the patch (serve._lane_keys_for); a foreign
# process reads the persisted snapshot. Bounded: entries hold a few MB of tables.
_MEMO_LOCK = forksafe.fresh(threading.Lock())
_MEMO: dict = {}
_MEMO_CAP = 3


def _memo_key(name: str, pid) -> tuple:
    return (name, str(pid))


def analysis_code() -> Optional[str]:
    """What a cubin's rows, flow and latency are computed with besides the class
    table: the serve's code by content (``pipe_memo.content_digest``, which covers
    latency.py, latency_path, sassflow, the row join and rsi_core) and the
    disassembler (rsi_core.nvdisasm's identity). None when either cannot be named,
    and then no snapshot is served."""
    from rsi_core import nvdisasm as nvd
    from .pipe_memo import content_digest
    code = content_digest()
    if code is None:
        return None
    try:
        tool = nvd.identity()
    except Exception:                       # noqa: BLE001 - an unnamed tool serves no snapshot
        return None
    import hashlib
    return hashlib.sha256(f"{code} {tool.sha256} {tool.version}".encode()).hexdigest()


def publish_snapshot_analysis(name: str, pid, *, cubin_sha256: str, arch,
                              functions: dict, ms: Optional[dict] = None,
                              calibration: Optional[str] = None,
                              code: Optional[str] = None,
                              version_id: Optional[str] = None) -> None:
    """Remember a patch's snapshot tables before its version is written.
    ``functions`` is the derived artifact's map; the publisher may keep filling
    the ``ms`` step ledger. ``calibration`` is the fingerprint of the class
    table the latency was timed with and ``code`` the :func:`analysis_code` the
    tables were made with (None reads as another one). ``version_id`` names a version that already
    exists (latency_ops._rejudged); a freeze's lands later (:func:`land_snapshot_analysis`)."""
    entry = {"cubin_sha256": cubin_sha256, "arch": arch,
             "functions": functions, "version_id": version_id,
             "calibration": calibration, "code": code,
             "ms": ms if ms is not None else {}, "t": time.monotonic()}
    key = _memo_key(name, pid)
    with _MEMO_LOCK:
        _MEMO.pop(key, None)
        _MEMO[key] = entry
        while len(_MEMO) > _MEMO_CAP:
            _MEMO.pop(next(iter(_MEMO)))


def land_snapshot_analysis(name: str, pid, version_id) -> None:
    """Stamp the landed version id; no id drops the entry (fail closed)."""
    key = _memo_key(name, pid)
    with _MEMO_LOCK:
        entry = _MEMO.get(key)
        if entry is None:
            return
        if isinstance(version_id, str) and version_id:
            entry["version_id"] = version_id
        else:
            _MEMO.pop(key, None)


def drop_snapshot_analysis(name: str, pid) -> None:
    with _MEMO_LOCK:
        _MEMO.pop(_memo_key(name, pid), None)


def _memo_entry(name: str, pid) -> Optional[dict]:
    with _MEMO_LOCK:
        return _MEMO.get(_memo_key(name, pid))


def _function_entry(fdata, sha, target, vid):
    """One function's tables as ``functions[fn]``, or None when incomplete."""
    if not isinstance(fdata, dict):
        return None
    insns = fdata.get("split_insns")
    flow = fdata.get("flow")
    lat = fdata.get("latency")
    if (not isinstance(insns, list) or not insns
            or not isinstance(flow, dict) or not isinstance(lat, dict)):
        return None
    lat = dict(lat)
    lat["recomputed_from"] = {"cubin": target.get("cubin"),
                              "patch_id": target.get("patch_id"),
                              "sha256": sha, "snapshot": vid}
    return {"latency": lat, "flow": flow, "insns": insns,
            "attribution": fdata.get("attribution"),
            "register_map": fdata.get("register_map"),
            "attribution_source": "immutable-snapshot"}


def _memo_snapshot_entry(name: str, function: str, sha, target, arch):
    """The tables published in this process: ``{"version_id", "entry",
    "pending", "ms"}``, or None for other bytes, arch or an incomplete section."""
    if not isinstance(target, dict) or target.get("cubin") != "patched":
        return None
    memo = _memo_entry(name, target.get("patch_id"))
    if memo is None or not sha or memo.get("cubin_sha256") != sha:
        return None
    if canon_arch(memo.get("arch")) != canon_arch(arch):
        return None
    vid = memo.get("version_id")
    entry = _function_entry((memo.get("functions") or {}).get(function),
                            sha, target, vid)
    if entry is None:
        return None
    try:
        ms = dict(memo.get("ms") or {})
    except RuntimeError:           # the pipeline is still writing its ledger
        ms = {}
    return {"version_id": vid, "entry": entry, "pending": vid is None,
            "ms": ms, "calibration": memo.get("calibration"),
            "code": memo.get("code")}


def _disk_snapshot_entry(cfg: _OpConfig, name: str, function: str, sha,
                         target, arch):
    """The active patch's persisted snapshot: ``{"version_id", "entry"}`` or
    None on any mismatch. Its rows carry the cubin's own line-table join, so the
    patched view keeps source<->SASS mapping."""
    if not isinstance(target, dict) or target.get("cubin") != "patched":
        return None
    try:
        pj = _load_patches(cfg.workdir, name)
        rec = (pj.get("patches") or {}).get(str(target.get("patch_id"))) or {}
        vid = rec.get("version_id")
        if not isinstance(vid, str) or not vid:
            return None
        from ..versions import resolve_snapshot
        desc, art = resolve_snapshot(cfg.data_dir, vid, kernel=name)
        if not isinstance(art, dict):
            return None
        hashes = (desc or {}).get("hashes") or {}
        if not sha or hashes.get("cubin_sha256") != sha:
            return None
        if canon_arch(art.get("arch")) != canon_arch(arch):
            return None
        entry = _function_entry((art.get("functions") or {}).get(function),
                                sha, target, vid)
        if entry is None:
            return None
        variant = art.get("cubin_variant") or {}
        return {"version_id": vid, "entry": entry, "pending": False,
                "calibration": variant.get("latency_calibration"),
                "code": variant.get("analysis_code")}
    except Exception:
        return None


def _snapshot_entry(cfg: _OpConfig, name: str, function: str, sha, target,
                    arch):
    """The memo first, then disk."""
    return (_memo_snapshot_entry(name, function, sha, target, arch)
            or _disk_snapshot_entry(cfg, name, function, sha, target, arch))


NO_CODE = "the snapshot recorded no code identity"
OTHER_CODE = "the snapshot was analysed by other code or another disassembler"

# (name, patch id, version id, cubin sha) -> (the code that judged it, whether its tables were today's): a
# snapshot is analysed again once per process and code, not on every open, and a verdict outlives the
# memo's three entries. Bounded.
_REJUDGED: dict = {}
_REJUDGED_CAP = 64


def _rejudged(cfg: _OpConfig, name: str, pid, function: str, target, cubin_path: str, sha, arch,
              snap: dict) -> Optional[dict]:
    """``snap``, which recorded no code identity or another one, vouched for by today's code, or None.

    A new person's starting install wrote snapshots with no identity for a while, because its
    child could not name its code under the person's read jail (pipe_memo.stamp_child), and every
    person installed before then still has one as their start kernel's patch. A patch made before a
    release recorded the code of its day, and a release changes that identity even when the tables it
    makes are the same. Either way the page showed no
    source parts until the person built again.

    The analysis is made again from the patch's cubin with today's code, the way the install made it
    (edit._snapshot_cubin_variant, writing nothing). When its rows, flow, attribution and register map
    are the snapshot's, the patch keeps its version and is served with today's tables, latency included:
    the class table's fingerprint does not cover the latency code, so a stored latency may be older
    code's. Only a snapshot timed on a recorded class table is judged: the code that records the table
    records its own name whenever it can, so one without the table predates both and is
    refused at once, as before. A verdict stays in this process (_REJUDGED); after the memo dropped
    the tables, a vouched snapshot is served with its latency timed again from its rows and flow."""
    if not isinstance(snap.get("calibration"), str):
        return None
    now = analysis_code()
    if now is None:
        return None
    key = (name, str(pid), snap.get("version_id"), sha)
    with _MEMO_LOCK:
        judged = _REJUDGED.get(key)
    if judged is not None and judged[0] == now:
        # no fingerprint: _on_current_table times the snapshot's rows and flow on today's table
        return dict(snap, code=now, calibration=None) if judged[1] else None
    entry, fresh, evidence = None, {}, {}
    try:
        from ..versions import _canonical
        from ..versions import resolve_snapshot
        from .edit import _snapshot_cubin_variant
        desc, stored = resolve_snapshot(cfg.data_dir, snap["version_id"], kernel=name)
        # the stored lineage, so the rebuild judges its rows against the edit base the stored version named
        fresh, evidence = _snapshot_cubin_variant(cfg, name, cubin_path, label="", alias=[],
                                                  lineage=dict((desc or {}).get("lineage") or {}), analysis_only=True)
        if ((evidence or {}).get("analysis_code") == now and
                _canonical(_judged(fresh.get("functions"))) ==
                _canonical(_judged((stored or {}).get("functions")))):
            entry = _function_entry((fresh.get("functions") or {}).get(function), sha, target,
                                    snap["version_id"])
    except Exception:                       # noqa: BLE001 - not vouched for: the live recompute answers
        entry = None
    with _MEMO_LOCK:
        _REJUDGED.pop(key, None)
        _REJUDGED[key] = (now, entry is not None)
        while len(_REJUDGED) > _REJUDGED_CAP:
            _REJUDGED.pop(next(iter(_REJUDGED)))
    if entry is None:
        return None
    calibration = evidence.get("latency_calibration")
    publish_snapshot_analysis(name, pid, cubin_sha256=sha, arch=fresh.get("arch"),
                              functions=fresh.get("functions") or {}, calibration=calibration,
                              code=now, version_id=snap["version_id"])
    return dict(snap, entry=entry, code=now, calibration=calibration)


def _judged(functions) -> dict:
    """``functions`` without their latency tables, which depend on the class table too, nor their orig_insns, which
    no served entry reads and which an older snapshot took from its build."""
    return {fn: {k: v for k, v in (fd or {}).items() if k not in ("latency", "orig_insns")}
            if isinstance(fd, dict) else fd for fn, fd in (functions or {}).items()}


def _snapshot_code_why(snap: dict) -> Optional[str]:
    """Why ``snap`` was not made by today's code, so its rows and flow may not be
    what a live recompute gives; None when it was."""
    now = analysis_code()
    if now is None:
        return ("the serve cannot name the code it runs (a file is newer than the "
                "process, or the disassembler does not answer)")
    recorded = snap.get("code")
    if not isinstance(recorded, str):
        return NO_CODE
    if recorded != now:
        return OTHER_CODE
    return None


def _on_current_table(snap: dict, arch) -> Optional[dict]:
    """``snap`` with its latency timed on today's class table for ``arch``.
    A snapshot timed with another table, or one that recorded no fingerprint,
    has its latency recomputed from its own rows and flow (today's code made
    them, :func:`_snapshot_code_why`), so it answers from the table a live
    recompute of the original uses. None when the recompute gives no latency
    section."""
    from ..pipeline import _latency_calibration, _latency_json
    current = _latency_calibration(arch)
    recorded = snap.get("calibration")
    if isinstance(recorded, str) and recorded == current.fingerprint:
        return snap
    entry = snap["entry"]
    lat, notes = _latency_json(entry["insns"], entry["flow"], arch=arch,
                               calibration=current)
    if not isinstance(lat, dict):
        return None
    was = (entry.get("latency") or {}).get("recomputed_from") or {}
    lat = dict(lat, recomputed_from=dict(was, class_table="recomputed"))
    why = ("the snapshot recorded no class-table fingerprint"
           if not isinstance(recorded, str) else
           "the snapshot was timed with another class table")
    notes = list(notes) + [f"latency recomputed on the current class table "
                           f"from the snapshot's rows and flow: {why}"]
    return dict(snap, entry=dict(entry, latency=lat, latency_notes=notes))


# `insns` and `flow` always travel (they are the join); these are optional, and
# a reply names the ones it left out so a pane reads "not fetched", not "not there".
_OPTIONAL_SECTIONS = ("latency", "attribution", "register_map")


def _parse_sections(sections):
    """The optional section names to keep, or None for all."""
    if sections is None:
        return None, None
    if isinstance(sections, str):
        sections = [s for s in sections.split(",") if s]
    if not isinstance(sections, list) or not all(isinstance(s, str)
                                                 for s in sections):
        return None, (400, {"ok": False, "stage": "request",
                            "error": "'sections' must be a list of names or a "
                                     "comma-separated string"})
    bad = sorted(set(sections) - set(_OPTIONAL_SECTIONS) - {"insns", "flow"})
    if bad:
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"unknown section(s) {bad} — pick from "
                                     f"{sorted(_OPTIONAL_SECTIONS)} "
                                     f"('insns' and 'flow' always travel)"})
    return set(sections), None


def _narrow(entry, keep):
    """Drop unrequested optional sections and say so."""
    if keep is None:
        return entry
    out = {k: v for k, v in entry.items()
           if k not in _OPTIONAL_SECTIONS or k in keep}
    omitted = sorted(k for k in _OPTIONAL_SECTIONS
                     if k not in keep and entry.get(k) is not None)
    if omitted:
        out["sections_omitted"] = omitted
    return out


def _inspect_cubin(cfg: _OpConfig, name: str, pid: int):
    """``(path, sha, target, refusal)`` for a retained node, without activating
    it: ktime shards are retained patches, and opening one must not change the
    edit target (docs/KTIME_PLAN.md D12). The record must pass the verification
    gate and its file still hash to the record (``_record_cubin_path``)."""
    from .patches import _find_cubin, _no_cubin_refusal
    base = _find_cubin(cfg, name)
    if base is None:
        return None, None, None, _no_cubin_refusal(name, cfg)
    if not pid:
        return base, _sha256_file(base), {"cubin": "base", "patch_id": 0,
                                          "inspect": True}, None
    pj = _load_patches(cfg.workdir, name)
    rec = (pj.get("patches") or {}).get(str(pid))
    if not isinstance(rec, dict):
        from .patches import unknown_patch_refusal
        code, body = unknown_patch_refusal(cfg, name, pid, pj.get("patches", {}), "retained")
        return None, None, None, (code, {**body, "name": name})
    gate = _verification_gate(cfg, name, rec, pid, action="inspect")
    if gate is not None:
        return None, None, None, gate
    path, why = _record_cubin_path(cfg, name, rec)
    if why is not None:
        refusal = {"ok": False, "stage": "resolve-cubin", "name": name,
                   "error": f"cannot inspect p{pid}: {why}"}
        return None, None, None, (200, refusal)
    stack = pj.get("stack") or []
    return path, _sha256_file(path), {
        "cubin": "patched", "patch_id": pid,
        "recorded_sha256": rec.get("sha256"), "matches_stack": True,
        # looked at, not the edit target unless it is also the stack top
        "inspect": True,
        "active": bool(stack) and stack[-1] == pid}, None


def _inspect_capture_cubin(cfg: _OpConfig, name: str, rel):
    """``(path, sha, target, refusal)`` for an instrumented cubin a capture keeps
    (captures.py:measured_cubin), read as ``_inspect_cubin`` reads a retained node."""
    from .. import captures
    path, sha, why = captures.measured_cubin(cfg.data_dir, name, rel)
    if why is not None:
        return None, None, None, (404, {"ok": False, "stage": "request", "name": name,
                                        "code": "unknown_capture_file", "error": why})
    return path, sha, {"cubin": "capture", "capture_file": rel, "inspect": True}, None


@contextlib.contextmanager
def _tool_readable(path: str, sha: str, target: dict):
    """``path`` as the op's tools may open it. A capture's kept cubin lives in the data store, which a
    sandboxed op's tools cannot read (they read its kernel dir and its temp dir, toolbox.op_scope), so
    nvdisasm gets a copy where they may (toolbox.tool_copy), checked again against the hash the capture
    names. Every other cubin lies in the kernel dir and is read where it is."""
    if target.get("cubin") != "capture":
        yield path
        return
    try:
        with open(path, "rb") as f:
            data = f.read()
    except FileNotFoundError:
        # a prune since captures.measured_cubin checked it
        raise ValueError("this capture's instrumented cubin is no longer kept") from None
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("this capture's instrumented cubin changed while it was read")
    with toolbox.tool_copy(data, prefix="kscope_shard_", suffix=".cubin") as copy:
        yield copy


# A version artifact bigger than this, decoded, keeps the lane: the serve parses a snapshot it reads, which holds
# its GIL (16 MiB, about 150 ms, is felt by every serve request: serve/artifact_parse.py BIG_PARSE_BYTES)
SERVE_READ_MAX_BYTES = 4 << 20


def snapshot_read(cfg: _OpConfig, body) -> Optional[dict]:
    """The persisted snapshot that answers this request whole, as ``{"arch", "sha", "target", "snap"}``, or None.

    It answers when the request asks for the active cubin's rows plainly and that cubin is a patch whose version
    snapshot is small enough to read in the serve (SERVE_READ_MAX_BYTES), was made by today's code and, when the
    latency is asked for, was timed on today's class table. Then the request reads stored files only: the serve runs
    it itself and answers from exactly this snapshot (serve/op_reads.py:as_read, :func:`_op_latency_recompute`), so
    the patched rows a page asks for after a patch never wait for the kernel's lane behind a GPU run of it. Anything
    else keeps the lane's worker: the memo, a rejudge, a capture file, a patch_id, an arch named in the
    request, the base cubin, a refusal."""
    try:
        if not isinstance(body, dict) or unknown_keys(body, _LATENCY_KEYS, "latency_recompute") is not None:
            return None
        name, err = _req_name(body)
        function = body.get("function")
        if err is not None or not isinstance(function, str) or not function:
            return None
        if any(body.get(k) is not None for k in ("capture_file", "arch", "patch_id")):
            return None
        keep, err = _parse_sections(body.get("sections"))
        if err is not None:
            return None
        # the kernel's history too, read whole by _load_patches: one that keeps many retained edits is
        # big
        from ..patch_stack import _patches_path
        if os.path.getsize(_patches_path(cfg.workdir, name)) > SERVE_READ_MAX_BYTES:
            return None
        pj = _load_patches(cfg.workdir, name)
        arch = canon_arch(pj.get("arch"))
        if not (arch and _ARCH_RE.match(arch)):
            return None
        # Only the active patch's, and only small files: nothing here hashes, decodes or parses more than
        # SERVE_READ_MAX_BYTES of a file before the lane could answer instead
        top = (pj.get("stack") or [0])[-1]
        rec = (pj.get("patches") or {}).get(str(top)) if top else None
        if not isinstance(rec, dict):
            return None
        # sized by a stat, before _active_cubin checks the record and hashes the file
        rel = rec.get("cubin")
        if not isinstance(rel, str) or not rel or os.path.isabs(rel) \
                or os.path.getsize(os.path.join(cfg.workdir, name, rel)) > SERVE_READ_MAX_BYTES:
            return None
        if not _small_snapshot(cfg, name, rec):
            return None
        _path, sha, target, refusal = _active_cubin(cfg, name)
        # the patch sized above, not one made active since: another's artifact was never sized
        if refusal is not None or not isinstance(target, dict) or target.get("cubin") != "patched" \
                or target.get("patch_id") != top:
            return None
        snap = _disk_snapshot_entry(cfg, name, function, sha, target, arch)
        if snap is None or _snapshot_code_why(snap) is not None:
            return None
        if keep is None or "latency" in keep:
            from ..pipeline import _latency_calibration
            if snap.get("calibration") != _latency_calibration(arch).fingerprint:
                return None
        return {"arch": arch, "sha": sha, "target": target, "snap": snap}
    except Exception:                       # noqa: BLE001 - the lane's worker answers, as before
        return None


def _small_snapshot(cfg: _OpConfig, name: str, rec: dict, limit: int = SERVE_READ_MAX_BYTES) -> bool:
    """Are the version artifact and frozen cubin of the patch record ``rec`` each at most ``limit`` bytes
    (SERVE_READ_MAX_BYTES, or a share link's own bound, serve/share_ops.py _with_active_patch)?
    The artifact counts on disk too, because a gzip header can be any length, and decoded: the
    length its trailer claims only refuses early, and the answer is measured (items.payload_exceeds), at most that
    much decoding."""
    from .. import items
    from ..versions import descriptor_of, resource_path
    vid = rec.get("version_id")
    if not isinstance(vid, str) or not vid:
        return False
    desc = descriptor_of(cfg.data_dir, vid, kernel=name)
    path = resource_path(cfg.data_dir, desc, "artifact")
    cubin = resource_path(cfg.data_dir, desc, "cubin")
    if path is None or cubin is None:
        return False
    return (os.path.getsize(cubin) <= limit
            and os.path.getsize(path) <= limit
            and items.payload_claimed_size(path) <= limit
            and not items.payload_exceeds(path, limit))


def _snapshot_payload(name: str, function: str, arch, sha, target, snap: dict, keep, t0: float) -> dict:
    """The reply a snapshot gives: "immutable-snapshot" only once its version exists; while the version's write is
    in flight it can still fail, so "snapshot-analysis" and version_pending."""
    pending = bool(snap.get("pending"))
    payload = {"ok": True, "stage": "done", "name": name,
               "arch": arch, "cubin_sha256": sha, "target": target,
               "attribution_source": ("snapshot-analysis" if pending
                                      else "immutable-snapshot"),
               "snapshot_version_id": snap["version_id"],
               "functions": {function: _narrow(snap["entry"], keep)},
               "elapsed_ms": _ms(t0)}
    if pending:
        payload["version_pending"] = True
    if snap.get("ms"):
        payload["snapshot_ms"] = snap["ms"]
    return payload


def _op_latency_recompute(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Recompute the latency model of the artifact's SASS (docs/LATENCY_MODEL.md) after a settings or table change; nothing runs."""
    err = unknown_keys(body, _LATENCY_KEYS, "latency_recompute")
    if err is not None:
        return err
    name, err = _req_name(body)
    if err is not None:
        return err
    function = body.get("function")
    if not function or not isinstance(function, str):
        return 400, {"ok": False, "stage": "request",
                     "error": "'function' is required (a non-empty string) — "
                              "the recompute is per-function so the response "
                              "stays bounded"}
    keep, err = _parse_sections(body.get("sections"))
    if err is not None:
        return err
    checked = getattr(body, "snapshot", None)
    if isinstance(checked, dict):
        # a read the dispatcher checked (snapshot_read) answers from exactly that snapshot, in the serve: never a
        # second resolve, which a patch or an undo since could turn into a recompute there
        return 200, _snapshot_payload(name, function, checked["arch"], checked["sha"], checked["target"],
                                      checked["snap"], keep, time.monotonic())
    rec_arch = None
    if body.get("arch") is None:
        # The artifact's recorded arch beats the serve default, or a per-request
        # arch build gets the wrong tables; canon_arch first, since `SM103a`
        # fails _ARCH_RE silently.
        rec_arch = canon_arch(_load_patches(cfg.workdir, name).get("arch"))
        if not (rec_arch and _ARCH_RE.match(rec_arch)):
            rec_arch = None
    if rec_arch is not None:
        # nothing runs, so the boundary's GPU is not consulted
        arch = rec_arch
    else:
        arch, err = _validated_arch(body, cfg)
        if err is not None:
            return err
    # `patch_id` reads that node, active or not; absent means what the panes show
    raw_pid = body.get("patch_id")
    if body.get("capture_file") is not None:
        if raw_pid is not None:
            return 400, {"ok": False, "stage": "request", "name": name,
                         "error": "name a cubin by 'capture_file' or by 'patch_id', not both"}
        with stages.span("resolve_cubin"):
            path, sha, target, refusal = _inspect_capture_cubin(cfg, name, body["capture_file"])
    elif raw_pid is None:
        with stages.span("resolve_cubin"):
            path, sha, target, refusal = _active_cubin(cfg, name)
    elif isinstance(raw_pid, bool) or not isinstance(raw_pid, int) \
            or raw_pid < 0:
        return 400, {"ok": False, "stage": "request", "name": name,
                     "error": "'patch_id' must be a retained patch id (int), "
                              "0 for the original cubin, or absent for the "
                              "active one"}
    else:
        with stages.span("resolve_cubin"):
            path, sha, target, refusal = _inspect_cubin(cfg, name, raw_pid)
    if refusal is not None:
        return refusal
    t0 = time.monotonic()
    patched = isinstance(target, dict) and target.get("cubin") == "patched"
    pid = target.get("patch_id") if patched else None
    wait_ms = None
    snap = None
    if patched:
        # An inline-SASS patch replies before its version exists. Join its
        # background pipeline, bounded, up to the analysis milestone where the
        # tables are published; a timeout falls to disk, then live.
        tj = time.monotonic()
        try:
            from ..inline_sass_bg import wait_snapshot_analysis
            with stages.span("snapshot_join"):
                wait_snapshot_analysis(name, pid, data_dir=cfg.data_dir)
        except Exception:
            pass
        with stages.span("snapshot_read"):
            snap = _memo_snapshot_entry(name, function, sha, target, arch)
        if snap is None:
            # no in-process tables: wait for the persisted version
            try:
                from ..inline_sass_bg import wait_version_snapshot
                with stages.span("snapshot_join"):
                    wait_version_snapshot(name, pid, data_dir=cfg.data_dir)
            except Exception:
                pass
            with stages.span("snapshot_read"):
                snap = _disk_snapshot_entry(cfg, name, function, sha, target,
                                            arch)
        wait_ms = _ms(tj)
    not_used = None
    if snap is not None:
        not_used = _snapshot_code_why(snap)
        if not_used in (NO_CODE, OTHER_CODE):
            with stages.span("snapshot_rejudge"):
                vouched = _rejudged(cfg, name, pid, function, target, path, sha, arch, snap)
            if vouched is not None:
                snap, not_used = vouched, None
        if not_used is not None:
            snap = None
    if snap is not None and (keep is None or "latency" in keep):
        # a request for rows only drops the latency, so it needs no table check
        try:
            with stages.span("latency"):
                snap = _on_current_table(snap, arch)
        except Exception as e:                # never a traceback to the client
            return 200, _exc_payload("latency", e, name=name, function=function)
    if snap is not None:
        payload = _snapshot_payload(name, function, arch, sha, target, snap, keep, t0)
        if wait_ms is not None:
            payload["snapshot_wait_ms"] = wait_ms
        return 200, payload
    from .. import nvtools, sassflow
    from ..pipeline import _insns_json, _latency_json
    try:
        with stages.span("disasm"), _tool_readable(path, sha, target) as listed:
            by_fn = nvtools.by_function(
                nvtools.disasm(listed, include_labels=True, encodings=True))
            tables, errors = sassflow.disasm_plr(listed)
    except Exception as e:                    # never a traceback to the client
        return 200, _exc_payload("disasm", e, name=name)
    if function not in by_fn:
        return 200, {"ok": False, "stage": "request", "name": name,
                     "error": f"unknown function {function!r} in the active "
                              "cubin", "available": sorted(by_fn)}
    recs = by_fn[function]
    try:
        with stages.span("flow"):
            flow, flow_notes = sassflow.compute_flow(
                recs, tables.get(function),
                errors.get(function, errors.get("*")), func=function)
        if flow is None:                      # sassflow is fail-closed
            entry = {"latency": None, "flow": None, "insns": None,
                     "flow_notes": flow_notes,
                     "error": "sassflow fail-closed (no flow)"}
        else:
            split_json = _insns_json(recs)
            entry = {"flow": flow, "insns": split_json, "flow_notes": flow_notes}
            if keep is None or "latency" in keep:
                with stages.span("latency"):
                    lat, notes = _latency_json(split_json, flow, arch=arch)
                if lat:
                    lat = dict(lat, recomputed_from={"cubin": target.get("cubin"),
                                                     "patch_id": target.get("patch_id"), "sha256": sha})
                entry.update(latency=lat, latency_notes=notes)
            else:
                entry["sections_omitted"] = ["latency"]
    except Exception as e:
        return 200, _exc_payload("latency", e, name=name, function=function)
    ok = bool(entry.get("latency")) if "latency" in entry else entry["flow"] is not None
    payload = {"ok": ok, "stage": "done" if ok else "flow", "name": name,
               "arch": arch, "cubin_sha256": sha, "target": target,
               "functions": {function: _narrow(entry, keep)},
               **({"snapshot_wait_ms": wait_ms} if wait_ms is not None
                  else {}),
               **({"snapshot_not_used": not_used} if not_used else {}),
               "elapsed_ms": _ms(t0)}
    if not ok:
        payload["error"] = ("sassflow fail-closed for " + function
                            if entry["flow"] is None
                            else "no latency model for " + function)
    if target.get("matches_stack") is False:
        payload["stale_warning"] = (
            f"the p{target['patch_id']} cubin on disk no longer matches the "
            "patch-stack record — this model is for the ON-DISK cubin, not "
            "the recorded stack state")
    return 200, payload
