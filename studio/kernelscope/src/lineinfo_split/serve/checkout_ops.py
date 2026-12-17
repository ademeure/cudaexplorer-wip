"""Work from here: make an earlier state of one single-file target the working
copy (docs/ux/HISTORY_STATE_CONTRACTS.md §2.2). A state is one target at one
version: a source build, or a SASS patch on one. A project target's source build
comes back through the project instead: the files its build read go back into
the project document and the target builds (reset_ops._reset_project, mode
"checkout"), so only a person moves it.

``checkout {name, version_id, expect}``: (1) the UI saved the editor text; (2)
``<workdir>/<name>/.checkout/<id>/`` gets a copy of ``patches.json``, then the
``begun`` marker naming the previous working state; (3) the base is rebuilt from
its frozen source with its arch, nvcc flags and lineinfo mode (launch_spec.json
and ktime marks untouched); (4) a derived state's patch record
and ancestry are re-adopted from the live ``patches.json``, the copy saved in
(2), or the patch history the state's version item carries, with the next
generation and activated; (5) identity is exact, the same cubin under a new
id, or drift; (6) the marker goes and the reply's ``version_id`` makes the
dispatcher record the ``checkout`` event, and each launch plan the state was made
under comes back where it differs (serve/plan_versions.py), best effort and
reported as ``plans_back``. A failure at 3-5 rolls back from the
previous state's frozen version, then its ``patches.json``, then its patch; if
that fails too, the marker stays and the dispatcher refuses the target
``checkout_incomplete`` until ``checkout_repair``.

The op holds the target's build lock (non-blocking) throughout and refuses 409
while phase B, a pending verification or an incomplete checkout exists, or when
``expect`` is not the working state. Only a person moves a person's working copy:
an agent's checkout lands on its own copy ``<name>--agent-<id>``
(serve/agent_copy.py), which a first checkout makes with the target's launch plans
and reference, unless the agent made the target itself. Across targets a state comes back as its source, since a
cubin embeds its own source path.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import secrets
import shutil
import time
from typing import Optional, Tuple

from rsi_core.io import atomic_open

from ..items import CHECKOUT_DIR as MARKER_DIR
from ..plan_defines import token_pairs
from .validate import _OpConfig, _req_name

# the documentation of each op's keys is serve/op_schemas.py
CHECKOUT_KEYS = frozenset({"name", "version_id", "expect", "via"})
CHECKOUT_REPAIR_KEYS = frozenset({"name", "id"})

BEGUN = "begun"
FAILED = "failed"
MARKER_SCHEMA = "kernelscope/checkout@1"
_ID_RE = re.compile(r"co_[0-9a-f]{8,32}")
# the one refusal of a state itself; everything else rebuilds
NO_SOURCE = "this state's source is not on this server"
# derived kinds whose edit lives in the source and re-applies by itself
_SOURCE_BORNE = ("inline-sass",)
_VID_RE = re.compile(r"v_[0-9a-f]{24}")

# Ops refused while a checkout of the target is incomplete; reads pass.
GATED_OPS = frozenset((
    "recompile", "recompile_upgrade", "inline_sass", "sass_textedit",
    "kbox_reschedule", "patch_history", "sassrun", "profile", "ktime",
    "sass_trace", "trace", "compileiq_apply", "ref_compare", "sweep",
    "reset", "bench_pair", "sweep_plan_edit"))


class _Fail(Exception):
    """A step that failed: ``code`` to branch on, ``why`` in words."""

    def __init__(self, code: str, why: str):
        super().__init__(why)
        self.code = code
        self.why = why


def _missing(cfg, vid: str, kernel: Optional[str]) -> _Fail:
    """``no_source``, or ``thinned`` when version retention deleted the state's files (``kernel``'s
    instance of it)."""
    from ..versions import thinned_of
    th = thinned_of(cfg.data_dir, vid, kernel=kernel)
    if not isinstance(th, dict):
        return _Fail("no_source", NO_SOURCE)
    when = time.strftime("%Y-%m-%d", time.gmtime(th.get("t") or 0))
    return _Fail("thinned", f"version retention deleted {vid}'s files on {when} "
                            f"({th.get('reason') or 'thinned'}); History keeps its row, and "
                            "building the same source again brings it back")


def _sha256_path(path: str) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _short(vid) -> str:
    """A state id cut to its first 10 characters; a pending name (PENDING) whole, since it has no id."""
    return "?" if not vid else str(vid) if str(vid).startswith(PENDING) else str(vid)[:10]


def _marker_root(workdir: str, name: str) -> str:
    return os.path.join(workdir, name, MARKER_DIR)


def incomplete_ids(workdir: str, name: str) -> list:
    """Checkouts of ``name`` that began and never finished, oldest first."""
    root = _marker_root(workdir, name)
    try:
        ids = sorted(os.listdir(root))
    except OSError:
        return []
    return [i for i in ids if _ID_RE.fullmatch(i)
            and os.path.isfile(os.path.join(root, i, BEGUN))]


def _read_marker(workdir: str, name: str, mid: str) -> Optional[dict]:
    try:
        with open(os.path.join(_marker_root(workdir, name), mid, BEGUN)) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _incomplete_payload(workdir: str, name: str, mid: str) -> dict:
    m = _read_marker(workdir, name, mid) or {}
    prev = (m.get("prev") or {}).get("state")
    tgt = m.get("target")
    why = ""
    try:
        with open(os.path.join(_marker_root(workdir, name), mid, FAILED)) as f:
            why = (json.load(f) or {}).get("why") or ""
    except (OSError, ValueError, AttributeError):
        pass
    return {
        "ok": False, "stage": "checkout", "code": "checkout_incomplete",
        "name": name, "checkout_id": mid, "previous": m.get("prev"),
        "target": tgt,
        "error": (f"{name}'s files are partly {_short(tgt)}, partly "
                  f"{_short(prev)}: a Work from here could not be undone"
                  + (f" ({why})" if why else "")
                  + ". Nothing builds, applies or runs on it until "
                  + _short(prev) + " is put back (checkout_repair)."),
        "hint": "POST /api/checkout_repair {\"name\": %s, \"id\": %s}"
                % (json.dumps(name), json.dumps(mid))}


def incomplete_refusal(workdir: str, op_name: str,
                       body) -> Optional[Tuple[int, dict]]:
    """The dispatcher's gate: 409 ``checkout_incomplete`` for an op writing or
    executing a target whose checkout never finished, else None. Never raises."""
    try:
        if op_name not in GATED_OPS or not isinstance(body, dict):
            return None
        if op_name == "sass_textedit" and (body.get("dump_only")
                                           or body.get("dry_run")):
            return None
        if op_name == "sweep_plan_edit" and body.get("save") is not True:
            return None                         # a preview reads
        raw = body.get("name")
        if not isinstance(raw, str) or not raw:
            return None
        name, err = _req_name(body)
        if err is not None or not name:
            return None
        ids = incomplete_ids(workdir, name)
        if not ids:
            return None
        return 409, _incomplete_payload(workdir, name, ids[0])
    except Exception:
        return None


def working_state(cfg: _OpConfig, name: str) -> dict:
    """``{version, patch, patch_version, state}`` (patch_stack.working_state), refusing
    ``patches_corrupt`` when the stack cannot be read."""
    from ..patch_stack import PatchesCorrupt, working_state as _working_state
    from . import patches
    try:
        return _working_state(cfg.data_dir, cfg.workdir, name, patches._load_patches)
    except PatchesCorrupt as e:
        raise _Fail("patches_corrupt", str(e)) from None


def _last_mover(data_dir: str, name: str, since: Optional[str] = None) -> dict:
    """Who made the target's newest history event, from its event items. With ``since`` (an
    actor), only when another actor made it after ``since``'s own newest one, else {}: what
    moved the working version under that actor since it last built or checked it out, with the
    event's ``seq``, which orders events."""
    from .. import items
    evs = [e["meta"] for e in items.list_items(data_dir, "event", kernel=name)
           if isinstance(e.get("meta"), dict) and e["meta"].get("name") == name]
    if not evs:
        return {}
    e = evs[-1]
    if since is not None and (e.get("actor") in (None, since)
                              or not any(x.get("actor") == since for x in evs)):
        return {}
    keys = ("actor", "created_at", "op", "version_id") + (("seq",) if since is not None else ())
    return {k: e.get(k) for k in keys if e.get(k) is not None}


# A state whose version is not recorded yet: a patch's (pending:p<N>) while its snapshot is still to
# come, and a build's (pending:<upgrade_token>) while it waits for its proof
PENDING = "pending:"


def expect_now(cfg, name: str, ws: Optional[dict] = None) -> dict:
    """``name``'s working state as a write's ``expect`` names it and a reply's ``working`` shows it,
    ``{version, patch, patch_version, state}`` (``ws``, read now when not given; ``cfg``: anything with
    the serve's ``workdir`` and ``data_dir``). Its patch_version is pending:p<N> while patch N's version
    is still to come. While a build waits for its proof its version is pending:<upgrade_token>, because
    that build is what the next write is for, and the dispatcher lands it first. Raises _Fail."""
    from .phased import read_pending
    tok = (read_pending(cfg.workdir, name) or {}).get("token")
    if isinstance(tok, str) and tok:
        return {"version": PENDING + tok, "patch": 0, "patch_version": None, "state": None}
    ws = working_state(cfg, name) if ws is None else ws
    return dict(ws, patch_version=(ws["patch_version"] or f"{PENDING}p{ws['patch']}") if ws["patch"] else None)


def note_working(cfg, op_name: str, payload) -> None:
    """Give a write's reply, and each target row of a project build's, the working state it left as
    ``working``, so the next write sends it as its ``expect`` without a state read. A phase A's names
    its own build, the one waiting. Advisory: a state that cannot be read leaves the row without one."""
    from .exptree import WORKING_WRITES
    if op_name not in WORKING_WRITES or not isinstance(payload, dict):
        return
    rows = payload.get("builds") if isinstance(payload.get("builds"), list) else []
    for row in (payload, *rows):
        name = row.get("name") if isinstance(row, dict) else None
        if row.get("ok") is not True or not isinstance(name, str):
            continue
        try:
            row["working"] = expect_now(cfg, name)
        except Exception:                    # noqa: BLE001 — the write stands either way
            pass


def patch_named(pv, patch: int, patch_version) -> bool:
    """Whether an ``expect``'s ``pv`` names active patch ``patch`` (0: none) whose version is
    ``patch_version``. pending:p<N> names patch N before its version is recorded and after, since the
    patch is the same one."""
    if not patch:
        return pv is None
    return pv is not None and pv in (patch_version, f"{PENDING}p{patch}")


def expect_guard(cfg, name: str, expect, ws: Optional[dict] = None, *,
                 stage: str = "checkout") -> Optional[Tuple[int, dict]]:
    """The one "only if it is still what I read" check of a write of the working copy: None when
    ``expect`` names the working state (``ws``, read now when not given), else the refusal, 400 without
    an ``expect`` and 409 ``expect_mismatch`` at ``stage`` naming who moved the kernel."""
    if ws is None and isinstance(expect, dict):
        try:
            ws = working_state(cfg, name)
        except _Fail as f:
            return 409, {"ok": False, "stage": stage, "code": f.code, "name": name,
                         "nothing_changed": True, "error": "Nothing changed: " + f.why}
    bad = _expect_refusal(cfg, name, expect, ws, stage=stage)
    if bad is None:
        return None
    bad["nothing_changed"] = True
    return (400 if bad["stage"] == "request" else 409), bad


def _expect_refusal(cfg, name: str, expect, ws: dict, *, stage: str = "checkout") -> Optional[dict]:
    # an agent reads the token where the page holds it, so each refusal says where that is
    read = (f"state {{name: {json.dumps(name)}}} returns the working copy now as `working`, as every "
            "write's reply does for the state it left")
    if not isinstance(expect, dict):
        return {"ok": False, "stage": "request", "code": "bad_request",
                "error": "'expect' is required: the working state you see, "
                         "{version: current:<name>'s id, patch_version: the "
                         "active SASS patch's version id or null}",
                "hint": read + ": send it as `expect`"}
    # while a build waits for its proof, only its own name names the state the next write is for
    want = expect_now(cfg, name, ws)
    version, pv = expect.get("version"), expect.get("patch_version")
    if isinstance(version, str) and version.startswith(PENDING) and version != want["version"]:
        # a build that had no version when the request left: the version its landing recorded
        from .phase_a_runs import committed
        version = (committed(cfg.workdir, name, version[len(PENDING):]) or {}).get("version_id") or PENDING
    if version == want["version"] and patch_named(pv, want["patch"], want["patch_version"]):
        return None
    mover = _last_mover(cfg.data_dir, name)
    who = ""
    if mover:
        who = " (moved by %s%s)" % (mover.get("actor") or "someone",
                                    " at " + mover["created_at"]
                                    if mover.get("created_at") else "")
    return {"ok": False, "stage": stage, "code": "expect_mismatch",
            "name": name, "working": want, "expected": expect,
            "moved_by": mover or None,
            "error": (f"the working copy of {name} is {_short(want['state'] or want['version'])}"
                      f"{' (SASS patch p%d)' % want['patch'] if want['patch'] else ''}, not "
                      f"{_short(expect.get('patch_version') or expect.get('version'))}, the state this "
                      f"write was asked for{who}. Nothing changed: reload the page or read state to "
                      "see it."),
            "hint": read + " (this refusal's `working` is it): look at it before you send it as `expect` "
                           "again"}


def _owner(desc: dict, al: dict, vid: str, names) -> Optional[str]:
    """The first of ``names`` that version ``vid`` belongs to, or None."""
    for t in names:
        if ((desc.get("resources") or {}).get("original_artifact")
                == t + ".json") or vid in (
                    al.get(t + ".json"), al.get("current:" + t)) or any(
                    k.startswith(f"patch:{t}:p") and v == vid
                    for k, v in al.items()):
            return t
    return None


def _state_of(cfg, name: str, vid: str, names=None):
    """``(desc, base_desc, base_art, derived, src, owner)`` of a state that may
    land on ``name`` (a version of it, of the target it copies, or of that
    target's copies), or raise ``_Fail``: everything that can refuse does so
    before a write."""
    from ..versions import artifact_of, descriptor_in, holders, resolve_snapshot
    from . import agent_copy
    family = names or agent_copy.family(cfg.workdir, name)
    # the state is a version of one member of the family: that member's own instance of it
    desc = descriptor_in(cfg.data_dir, vid, [name, *family])
    if not isinstance(desc, dict) and holders(cfg.data_dir, vid):
        raise _Fail("not_this_target", f"{vid} is not a version of {name}")
    if not isinstance(desc, dict):
        # a version retention removed is gone with its item: say when and why
        raise _missing(cfg, vid, name)
    # _owner reads only the family's own aliases
    al = agent_copy.family_aliases(cfg.data_dir, family)
    owner = _owner(desc, al, vid, family)
    if owner is None:
        raise _Fail("not_this_target",
                    f"{vid} is not a version of {name}")
    lin = desc.get("lineage") or {}
    caps = desc.get("capabilities") or {}
    derived = bool(lin.get("parent_id")) and caps.get(
        "source_recompilable") is False
    base_vid = lin.get("parent_id") if derived else vid
    if derived and not (isinstance(base_vid, str)
                        and _VID_RE.fullmatch(base_vid)):
        raise _Fail("no_base", f"{vid} names no source build it was made on")
    # the base is a build of the kernel that made the state
    kern = artifact_of(desc)
    base_desc, base_art = resolve_snapshot(cfg.data_dir, base_vid, kernel=kern)
    if not isinstance(base_art, dict):
        # without its frozen cubin, the hash-valid artifact's source still rebuilds
        base_desc, base_art = resolve_snapshot(cfg.data_dir, base_vid,
                                               require_cubin=False, kernel=kern)
    if not isinstance(base_art, dict):
        # a slim version's seed holds its source and build settings, and the build makes it whole
        from ..versions import seed_of
        base_art = seed_of(cfg.data_dir, base_desc)
    if not isinstance(base_art, dict):
        raise _missing(cfg, base_vid, kern)
    if base_art.get("origin") == "import":
        raise _Fail("imported", "an imported binary comes back by importing "
                                "it again: Work from here for it comes later")
    form = _form_refusal(base_art, owner)
    if form is not None:
        raise _Fail("multi_file", form)
    files = base_art.get("files") or []
    src = (files[0].get("orig_source") if files and isinstance(
        files[0], dict) else None) or base_art.get("orig_source")
    if not isinstance(src, str) or not src.strip():
        raise _Fail("no_source", NO_SOURCE)
    # ptxas -O3 and no focus are all a recompile builds; a state built otherwise
    # rebuilds anyway and the reply says the settings changed
    return desc, base_desc, base_art, derived, src, owner


def _form_refusal(art: dict, name: str) -> Optional[str]:
    """Why a frozen artifact cannot come back through the single-file
    ``source`` form (several files, or one not named ``<name>.cu``), or None."""
    files = art.get("files") or []
    if len(files) > 1:
        return f"{name} is a multi-file target: Work from here for it comes later"
    if files and isinstance(files[0], dict) and files[0].get("path") not in (
            None, name + ".cu"):
        return (f"{name} was built from {files[0].get('path')!r} (the files "
                "form): Work from here for it comes later")
    return None


def toolchain_change(base_desc: dict) -> dict:
    """``{then, now, changed}``: the nvcc release that built the base (None when
    unrecorded) and this serve's. Words only: it explains a drift."""
    from .buildmemo import toolchain_record
    tc = ((base_desc or {}).get("build") or {}).get("toolchain") or {}
    then = tc.get("nvcc") if isinstance(tc, dict) else None
    now = toolchain_record().get("nvcc")
    return {"then": then, "now": now,
            "changed": bool(then and now and then != now)}


def _sass_rows(art, key: str = "sass") -> dict:
    out = {}
    for fn, f in ((art or {}).get("functions") or {}).items():
        rows = (f or {}).get("split_insns") or []
        # `{"label": ...}` records are not instructions
        out[fn] = [str((r or {}).get(key) or "") for r in rows
                   if isinstance(r, dict) and r.get("sass") is not None]
    return out


def sass_differs(old_art, new_art) -> dict:
    """``{n, by_function, encodings}``: SASS rows differing between two builds
    per function (difflib over ``split_insns``), and same-text rows whose
    encodings differ."""
    import difflib
    a, b = _sass_rows(old_art), _sass_rows(new_art)
    ca, cb = _sass_rows(old_art, "ic"), _sass_rows(new_art, "ic")
    by, ctrl = {}, 0
    for fn in sorted(set(a) | set(b)):
        sm = difflib.SequenceMatcher(None, a.get(fn, []), b.get(fn, []),
                                     autojunk=False)
        n = 0
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                n += max(i2 - i1, j2 - j1)
                continue
            # same text: do the encodings (control words included) differ?
            xa, xb = ca.get(fn, []), cb.get(fn, [])
            ctrl += sum(1 for k in range(i2 - i1)
                        if i1 + k < len(xa) and j1 + k < len(xb)
                        and xa[i1 + k] != xb[j1 + k])
        if n:
            by[fn] = n
    return {"n": sum(by.values()), "by_function": by, "encodings": ctrl}


def _frozen_body(name: str, src: str, desc: dict, art: dict) -> dict:
    """The build request that made a frozen state: its source, arch, flags, line-info mode and verify
    mode, and its recorded defines as validated sugar. The safe policy refuses a raw -D, so only the
    -D tokens the defines folded into the frozen flags leave the flags (both a rebuild and an exact
    put-back need this, or a state built with defines cannot be put back). A verbatim state rebuilds
    verbatim, never under the serve's default, whose split cubin would differ from it (a drift)."""
    from .look_measure import verify_of
    body = {"name": name, "source": src,
            "arch": art.get("arch") or (desc.get("target") or {}).get("arch"),
            "nvcc_flags": list(art.get("nvcc_flags") or []),
            "lineinfo_mode": art.get("lineinfo_mode") or "project-first",
            "verify": verify_of(art)}
    toks = ((desc or {}).get("build") or {}).get("defines")
    if isinstance(toks, list) and toks and all(isinstance(t, str) for t in toks):
        folded = {"-D" + t for t in toks}
        body["nvcc_flags"] = [f for f in body["nvcc_flags"] if f not in folded]
        body["defines"] = token_pairs(toks)
    # the state's own set and nothing more: today's plans never add a define to a put-back
    # (docs/PLAN_DEFINES.md §7.3)
    body["_frozen_defines"] = True
    return body


def _build_base(cfg, name: str, base_desc: dict, base_art: dict, src: str,
                lk) -> dict:
    """Build a state's base from its frozen source under the held build lock ->
    ``{version_id, cubin_sha256, memo, drift, inline_sass}``, or raise ``_Fail``.
    It records no event and moves no head."""
    from . import recompile
    body = _frozen_body(name, src, base_desc, base_art)
    code, payload = recompile._op_recompile_locked(cfg, body, lk)
    if not (isinstance(payload, dict) and payload.get("ok") is True):
        why = (payload or {}).get("error") if isinstance(payload, dict) \
            else None
        raise _Fail("build_failed", "the build of %s failed: %s" % (
            _short(base_desc.get("id")), str(why or code)[:300]))
    got = _sha256_path(os.path.join(cfg.workdir, name, name + ".cubin"))
    want = (base_desc.get("hashes") or {}).get("cubin_sha256")
    # drift is an answer, not a failure: the rebuilt source becomes the working copy
    return {"version_id": payload.get("version_id"), "cubin_sha256": got,
            "memo": payload.get("memo"), "drift": not got or got != want,
            "inline_sass": payload.get("inline_sass")}


def _replay_base(cfg, name: str, desc: dict, art: dict) -> None:
    """Put a frozen base back exactly (recompile._replay_frozen_locked) and
    check it, or raise ``_Fail``."""
    from . import recompile
    files = art.get("files") or []
    src = (files[0].get("orig_source") if files and isinstance(
        files[0], dict) else None) or art.get("orig_source")
    body = _frozen_body(name, src, desc, art)
    code, p = recompile._replay_frozen_locked(cfg, body, desc, art)
    if not (isinstance(p, dict) and p.get("ok") is True):
        raise _Fail("rollback", "putting %s back failed: %s" % (
            _short(desc.get("id")),
            (p or {}).get("error") if isinstance(p, dict) else code))
    got = _sha256_path(os.path.join(cfg.workdir, name, name + ".cubin"))
    if got != (desc.get("hashes") or {}).get("cubin_sha256"):
        raise _Fail("rollback", f"the cubin on disk is not {_short(desc.get('id'))}'s")
    from ..versions import alias_version_id, content_id
    if content_id(alias_version_id(cfg.data_dir, name + ".json")) != desc.get("id"):
        raise _Fail("rollback", f"{_short(desc.get('id'))} did not come back "
                                "byte-for-byte")


def _find_record(doc, vid: str) -> Optional[int]:
    from .patches import SHARD_PATCH_KIND
    for k, rec in ((doc or {}).get("patches") or {}).items():
        if (isinstance(rec, dict) and rec.get("version_id") == vid
                and rec.get("kind") != SHARD_PATCH_KIND and str(k).isdigit()):
            return int(k)
    return None


def _archived_tree(cfg, name: str, vid: str, saved: Optional[dict]):
    """``(doc, patch_id)``: the patch history this checkout saved first, when it holds ``vid``'s
    record, else the slice of history the version itself carries (versions.patch_tree)."""
    pid = _find_record(saved, vid)
    if pid is not None:
        return saved, pid
    from ..versions import patch_tree
    return patch_tree(cfg.data_dir, vid, kernel=name)


def _ensure_cubin(cfg, name: str, rec: dict) -> None:
    """Ensure a record's ``.pN.cubin``, restoring it from its version's
    frozen cubin when missing and its sha256 matches."""
    from .patches import _record_cubin_path
    path, why = _record_cubin_path(cfg, name, rec)
    if path is not None:
        return
    if not (why and "missing" in why):
        raise _Fail("patch_cubin", f"p{rec.get('id')}: {why}")
    vid = rec.get("version_id")
    want = str(rec.get("sha256") or "").lower()
    from ..versions import frozen_cubin
    src = (frozen_cubin(cfg.data_dir, vid, kernel=name)
           if isinstance(vid, str) and _VID_RE.fullmatch(vid) else None)
    data = None
    if src:
        # one read: the bytes hashed are the bytes written, even when the version's item is
        # replaced or removed meanwhile
        try:
            with open(src, "rb") as f:
                data = f.read()
        except OSError:
            data = None
    if data is None or hashlib.sha256(data).hexdigest() != want:
        raise _Fail("patch_cubin", f"p{rec.get('id')}'s cubin is missing and "
                                   "no frozen copy with its bytes exists")
    rel = rec.get("cubin")
    dest = os.path.join(cfg.workdir, name, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    from ..nofollow import atomic_output
    with atomic_output(dest, "wb") as f:
        f.write(data)
    path, why = _record_cubin_path(cfg, name, rec)
    if path is None:
        raise _Fail("patch_cubin", f"p{rec.get('id')}: {why}")


def _activate(cfg, name: str, pid: int) -> None:
    from .patches import _op_patch_history
    code, p = _op_patch_history(cfg, {"name": name, "op": "activate",
                                      "patch_id": int(pid)})
    if not (isinstance(p, dict) and p.get("ok") is True):
        raise _Fail("activate", "activating p%d failed: %s" % (
            pid, (p or {}).get("error") if isinstance(p, dict) else code))


def _readopt(cfg, name: str, desc: dict, saved: Optional[dict],
             mid: str) -> int:
    """Re-adopt a derived state's patch (§2.5) and activate it -> its id. Only
    its record and ancestry enter the live history, with the next generation."""
    from .patches import (_active_cubin, _generation, _load_patches,
                          _locked_patches_update, _path_to_patch, _record_interrupted)
    vid = desc["id"]
    want = (desc.get("hashes") or {}).get("cubin_sha256")
    live = _load_patches(cfg.workdir, name)
    pid = _find_record(live, vid)
    if pid is None:
        doc, pid = _archived_tree(cfg, name, vid, saved)
        if doc is None:
            raise _Fail("no_patch_record",
                        f"no recorded patch history holds {_short(vid)}'s "
                        "SASS edit, so it cannot be applied again")
        path, why = _path_to_patch(doc, pid)
        if path is None:
            raise _Fail("no_patch_record", f"{_short(vid)}: {why}")
        recs = {str(p): copy.deepcopy(doc["patches"][str(p)]) for p in path}
        for p in path:
            _ensure_cubin(cfg, name, recs[str(p)])
        old_gen = _generation(doc)
        box: dict = {}
        orphaned = [(p, recs[str(p)]) for p in path
                    if recs[str(p)].get("verification") == "pending"]

        def _mutate(cur: dict):
            pats = cur.setdefault("patches", {})
            for k, rec in recs.items():
                have = pats.get(k)
                if isinstance(have, dict) and have.get("sha256") != rec.get(
                        "sha256"):
                    box["why"] = f"p{k} already names other bytes"
                    return False
            gen = _generation(cur) + 1
            for k, rec in recs.items():
                if rec.get("verification") == "pending":
                    # its producer is gone: it can never earn a verdict, and the outcome its
                    # check may have left belongs to the bytes (verifications), so it hides none
                    rec["verification"] = "interrupted"
                rec["generation"] = gen
                rec["readopted"] = {"checkout": mid,
                                    "from_generation": old_gen}
                pats[k] = rec
            cur["generation"] = gen
            cur["next_id"] = max(int(cur.get("next_id") or 1),
                                 int(doc.get("next_id") or 1),
                                 max(path) + 1)
            return True

        if _locked_patches_update(cfg.workdir, name, _mutate, cfg) is None:
            raise _Fail("readopt", "re-adopting %s failed: %s" % (
                _short(vid), box.get("why") or "the history changed"))
        _record_interrupted(cfg, name, orphaned, "checkout")
    _activate(cfg, name, pid)
    _p, sha, _t, refusal = _active_cubin(cfg, name)
    if refusal is not None or sha != want:
        raise _Fail("drift", f"the active cubin is not {_short(vid)}'s "
                             f"(sha {(sha or '?')[:12]})")
    return pid


def _rollback(cfg, name: str, lk, mark: dict, mdir: str, built: bool) -> list:
    """Put the previous working state back -> the steps done, or raise
    ``_Fail``. Order (§2.2): its base, then the saved patches.json with the
    next generation, then its patch; then checked."""
    from ..versions import resolve_snapshot
    from .patches import (_active_cubin, _generation, _load_patches,
                          _locked_patches_update)
    prev = mark.get("prev") or {}
    done = []
    pbase = prev.get("version")
    if pbase is None:
        # an agent's first checkout of its copy: putting it back removes the copy
        from . import agent_copy
        if agent_copy.read_marker(cfg.workdir, name) is None:
            raise _Fail("rollback", f"{name} is not an agent's copy and names "
                                    "no previous state: nothing is removed")
        gone = _remove_copy(cfg, name)
        if gone["left"]:
            raise _Fail("rollback", "removing the unfinished copy left "
                                    + ", ".join(gone["left"]))
        return [f"removed the unfinished copy {name}"]
    cur = working_state(cfg, name)
    if built or cur["version"] != pbase:
        # From the frozen bytes, as a memo hit republishes: a rebuild could
        # drift exactly like the forward one, and "Nothing changed" must hold.
        pdesc, part = resolve_snapshot(cfg.data_dir, pbase, kernel=name)
        if not isinstance(part, dict):
            raise _Fail("rollback", f"the frozen build of {_short(pbase)} "
                                    "cannot be read")
        _replay_base(cfg, name, pdesc, part)
        done.append(f"put {_short(pbase)} back from its frozen build")
    saved = None
    sp = os.path.join(mdir, "patches.json")
    if os.path.isfile(sp):
        with open(sp) as f:
            saved = json.load(f)
    if isinstance(saved, dict):
        def _put(curdoc: dict):
            doc = copy.deepcopy(saved)
            doc["generation"] = max(_generation(curdoc),
                                    _generation(saved)) + 1
            doc["next_id"] = max(int(curdoc.get("next_id") or 1),
                                 int(saved.get("next_id") or 1))
            curdoc.clear()
            curdoc.update(doc)
            return True
        _locked_patches_update(cfg.workdir, name, _put, cfg)
        done.append("put the saved patch history back")
    if prev.get("patch"):
        _activate(cfg, name, int(prev["patch"]))
        done.append(f"activated p{prev['patch']}")
    else:
        live = _load_patches(cfg.workdir, name)
        if live.get("stack"):
            _activate(cfg, name, 0)
    ws = working_state(cfg, name)
    if ws["version"] != pbase or ws["patch"] != int(prev.get("patch") or 0):
        raise _Fail("rollback", f"the working copy is {_short(ws['state'])},"
                                f" not {_short(prev.get('state'))}")
    want = prev.get("cubin_sha256")
    if want:
        _p, sha, _t, refusal = _active_cubin(cfg, name)
        if refusal is not None or sha != want:
            raise _Fail("rollback", "the active cubin is not the previous "
                                    "working copy's")
    return done


def _write_marker(cfg, name: str, mid: str, mark: dict) -> str:
    from .patches import _patches_path
    from ..nofollow import atomic_output
    mdir = os.path.join(_marker_root(cfg.workdir, name), mid)
    os.makedirs(mdir, exist_ok=False)
    pp = _patches_path(cfg.workdir, name)
    if os.path.isfile(pp):
        with open(pp, "rb") as src, atomic_open(os.path.join(mdir, "patches.json"),
                                                fsync_dir=True) as out:
            shutil.copyfileobj(src, out)
    # begun is published only after the patch tree is copied.
    with atomic_output(os.path.join(mdir, BEGUN)) as stream:
        json.dump(mark, stream, indent=1)
    return mdir


def _note_failed(mdir: str, why: str) -> None:
    try:
        with open(os.path.join(mdir, FAILED), "w") as f:
            json.dump({"why": why, "t": int(time.time())}, f)
    except OSError:
        pass


def _actor_refusal(cfg, what: str, name: Optional[str] = None,
                   version_id: Optional[str] = None) -> Optional[dict]:
    actor = getattr(cfg, "actor", None) or "unknown"
    if isinstance(actor, str) and actor.startswith("human:"):
        return None
    # Say how an agent gets back: a kernel of its own from that state's source,
    # since propose_version under this name would move the person's copy.
    vid = json.dumps(version_id or "<version_id>")
    nm = json.dumps(name or "<name>")
    # the version's own defines: kernel_new would otherwise use the original's current record
    dfn = "<that version's defines>"
    if version_id:
        try:
            from ..versions import resolve_snapshot
            desc, _art = resolve_snapshot(cfg.data_dir, version_id,
                                          require_cubin=False, kernel=name)
            if isinstance(desc, dict):
                toks = (desc.get("build") or {}).get("defines") or []
                dfn = json.dumps({k: (v if eq else None) for k, eq, v in
                                  (str(t).partition("=") for t in toks)})
        except Exception:
            pass
    # resolve_actor's "unknown": what the request lacked, since agents connected through the repo's
    # .mcp.json with KERNELSCOPE_MCP_TOKEN unset (and no agent.token its headersHelper sends the box's own
    # serve) send an empty bearer and could not tell why (23 of 23 checkouts in a week of transcripts)
    why = (" The serve found neither a valid door signature nor a bearer token that it lists in "
           "KSCOPE_ACTOR_TOKENS_JSON: a request with an X-KScope-Actor header is judged by that "
           "header's signature alone, and an empty 'Authorization: Bearer ' counts as no token."
           if actor == "unknown" else "")
    own_copy = (f"checkout {{name: {nm}, version_id: {vid}}} lands on your own copy "
                f"{(name or '<name>')}--agent-<id>")
    own_kernel = (f"get_version {{id: {vid}, include: [\"source\"]}}, then kernel_new {{name: "
                  f"\"<a new name>\", copy_from: {nm}, source: <that source>, defines: {dfn}}} (a "
                  f"__sass__ block that reads a plan's [sass_defines] patches only once the plans "
                  f"are copied, so then send inline_sass {{name: \"<the new name>\", function, "
                  f"expect: <that reply's working>}})")
    if actor == "unknown":
        # no agent id at all: lead with the route that needs none, never the checkout that just
        # refused as it was sent
        hint = (f"to work from that state with no token, make a kernel of your own: {own_kernel}. "
                f"A checkout needs an agent token that the serve's operator listed in "
                f"KSCOPE_ACTOR_TOKENS_JSON, sent as 'Authorization: Bearer <token>' (this repo's "
                f".mcp.json sends $KERNELSCOPE_MCP_TOKEN, or at the box's own serve, 127.0.0.1:8321, "
                f"the owner's ~/.config/kscope-agents/agent.token); with it, {own_copy}")
    else:
        hint = (f"with an agent token (principal agent:<id>), {own_copy}; without one, make a "
                f"kernel of your own from that state: {own_kernel}")
    return {"ok": False, "stage": "trust", "code": "person_only",
            "error": f"{what} moves a person's working copy; this request's "
                     f"principal is {actor!r}.{why} A checkout by an agent token "
                     "goes to the agent's own copy (<name>--agent-<id>); this "
                     "principal has none, and a person's copy is never taken.",
            "hint": hint}


def _first_copy_interrupted(workdir: str, name: str, ids: list) -> bool:
    """Is every incomplete checkout of ``name`` an agent copy's first one?"""
    from . import agent_copy
    if agent_copy.read_marker(workdir, name) is None:
        return False
    return all(((_read_marker(workdir, name, i) or {}).get("prev") or {})
               .get("version", "x") is None for i in ids)


def removes(cfg, op: str, body) -> set:
    """The names that this checkout, reset or checkout_repair may remove whole
    (:func:`_remove_copy`). These are destinations only, never a state's source. A checkout or
    reset by an agent may remove the copy it lands on while that copy is new, has no saved state
    yet, or had its first checkout interrupted, and a repair of such a first checkout removes its
    copy. The removal needs the family alone, so the request's admission holds these
    exclusively (serve/op_worker.py:_creating)."""
    from . import agent_copy
    name, err = _req_name(body) if isinstance(body, dict) else (None, True)
    if err is not None or not name:
        return set()
    if op == "checkout_repair":
        mid = body.get("id")
        mark = (_read_marker(cfg.workdir, name, mid)
                if isinstance(mid, str) and _ID_RE.fullmatch(mid) else None)
        first = mark is not None and (mark.get("prev") or {}).get("version", "x") is None
        return {name} if first else set()
    actor = getattr(cfg, "actor", None)
    if op not in ("checkout", "reset") or agent_copy.agent_id(actor) is None:
        return set()
    vid = body.get("version_id") if op == "checkout" else None
    land, copy_base, taken = agent_copy.landing(cfg.workdir, name, actor, cfg.data_dir,
                                                version_id=vid if isinstance(vid, str) else None)
    if taken is not None or not copy_base:
        return set()
    if agent_copy.read_marker(cfg.workdir, land) is None:
        return {land}                                # a new copy
    ids = incomplete_ids(cfg.workdir, land)
    if ids and _first_copy_interrupted(cfg.workdir, land, ids):
        return {land}
    try:
        from ..versions import has_artifact
        saved = working_state(cfg, land)["version"] and has_artifact(cfg.data_dir, land)
    except _Fail:
        return set()                     # the checkout itself refuses a stack it cannot read
    return set() if saved else {land}


def _remove_copy(cfg, name: str) -> dict:
    """Remove an agent's copy whole under the caller's build lock, only when its
    marker proves it one -> ``{"done", "error", "left"}``. Restore its claim only
    when the previous deletion has retired, so cleanup cannot recreate erased data."""
    from . import agent_copy
    from .catalog_ops import _undo_create
    from ..items import ItemError
    m = agent_copy.read_marker(cfg.workdir, name)
    if m is None:
        return {"done": False, "error": "not an agent's copy",
                "left": [name]}
    out = _undo_create(cfg, name, wd_existed=False)
    try:
        agent_copy.write_marker(cfg.workdir, name, m["owner"], m["copy_of"], data_dir=cfg.data_dir)
    except ItemError as error:
        if error.code != "kernel_busy":
            raise
    except OSError:
        pass
    return out


def _active_sha(cfg, name: str) -> Optional[str]:
    from .patches import _active_cubin
    _p, sha, _t, refusal = _active_cubin(cfg, name)
    return None if refusal is not None else sha


def _op_checkout(cfg: _OpConfig, body: dict, *, plans_back: bool = True) -> Tuple[int, dict]:
    """Make an earlier state (version_id) your working copy: a single-file target rebuilds its base and re-applies its SASS patch, a project target writes that build's files back and builds; `expect` is the working state you see; a failure puts everything back."""
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    raw = body.get("name")
    if not name or not (isinstance(raw, str) and raw.strip()):
        # never the "live" default: the lane and the op resolve one name
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": "'name' is required: the target"}
    vid = body.get("version_id")
    if not (isinstance(vid, str) and _VID_RE.fullmatch(vid)):
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": "'version_id' must be a saved version id "
                              "(v_ and 24 hex)"}
    if body.get("via") not in (None, "undo", "redo"):
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": "'via' must be \"undo\" or \"redo\" when given"}
    # an agent's checkout lands on its own copy; any other non-person refuses
    from . import agent_copy
    actor = getattr(cfg, "actor", None)
    agent = agent_copy.agent_id(actor) is not None
    if not agent:
        refusal = _actor_refusal(cfg, "Work from here", name, vid)
        if refusal is not None:
            return 403, refusal
    # ownership is the copy's marker, never its name
    land, copy_base, taken = agent_copy.landing(cfg.workdir, name, actor,
                                                cfg.data_dir, version_id=vid)
    if taken is not None:
        return 409, {"ok": False, "stage": "checkout", "code": "copy_name_taken",
                     "name": land, "nothing_changed": True,
                     "error": "Nothing changed: " + taken}
    from .artifact_ops import _project_owner
    owner = _project_owner(cfg, name)
    if owner is not None:
        if agent:
            # it rewrites the project's shared files, which have no agent copy
            return 403, {"ok": False, "stage": "trust", "code": "project_person_only",
                         "name": name, "nothing_changed": True,
                         "error": f"Nothing changed: {name} is target {owner[1]!r} of "
                                  f"project {owner[0]!r}; Work from here rewrites the "
                                  "project's files, so only a person does it"}
        # the files that state's build read go back into the project, and the target builds
        from .reset_ops import _reset_project
        return _reset_project(cfg, name, owner, vid, body.get("expect"), actor,
                              mode="checkout", via=body.get("via"))
    try:
        # a copy's family is its person target's (a fresh copy has no marker yet)
        fam = [land] + [n for n in agent_copy.family(cfg.workdir,
                                                     copy_base or land)
                        if n != land]
        desc, base_desc, base_art, derived, src, owner = _state_of(
            cfg, land, vid, fam)
    except _Fail as f:
        return 409, {"ok": False, "stage": "checkout", "code": f.code,
                     "name": land, "nothing_changed": True,
                     "error": "Nothing changed: " + f.why}
    name = land
    # An incomplete checkout says so first. An agent copy whose first checkout
    # was interrupted is removed below and made again.
    ids = incomplete_ids(cfg.workdir, name)
    redo_first = agent and ids and _first_copy_interrupted(cfg.workdir, name,
                                                           ids)
    if ids and not redo_first:
        return 409, _incomplete_payload(cfg.workdir, name, ids[0])
    from . import phased
    from ..items.buildlock import build_lock
    with build_lock(cfg.data_dir, name, blocking=False) as lk:
        if lk.busy:
            return 409, {"ok": False, "stage": "checkout", "code": "build_busy",
                         "name": name, "nothing_changed": True, "retry": True,
                         "error": f"Nothing changed: a build of {name} is "
                                  "running; try again when it is done"}
        lk.hold()
        try:
            if redo_first:
                gone = _remove_copy(cfg, name)
                if gone["left"]:
                    return 409, _incomplete_payload(cfg.workdir, name, ids[0])
            return _checkout_locked(cfg, body, name, vid, desc, base_desc,
                                    base_art, derived, src, lk, phased,
                                    owner=owner, own_copy=agent,
                                    copy_base=copy_base, plans_back=plans_back)
        finally:
            lk.unhold()


def _checkout_locked(cfg, body, name, vid, desc, base_desc, base_art,
                     derived, src, lk, phased, owner=None,
                     own_copy=False, copy_base=None, plans_back=True) -> Tuple[int, dict]:
    """``owner``: the target ``vid`` belongs to (another one: the state comes
    back as source). ``own_copy``: ``name`` is the agent's own copy of
    ``copy_base``, so ``expect`` is not read and a fresh copy is made here.
    ``plans_back`` false: the caller puts the plans back itself (a reset to a
    tutorial's original restores its shipped files)."""
    owner = owner or name
    cross = owner != name
    if cross and body.get("via") in ("undo", "redo"):
        return 409, {"ok": False, "stage": "checkout", "code": "not_exact",
                     "name": name, "nothing_changed": True,
                     "error": f"Nothing changed: {_short(vid)} is {owner}'s "
                              f"state; it comes to {name} only from its source"}
    ids = incomplete_ids(cfg.workdir, name)
    if ids:
        return 409, _incomplete_payload(cfg.workdir, name, ids[0])
    if phased.read_pending(cfg.workdir, name) is not None or \
            phased.running_jobs(name):
        return 409, {"ok": False, "stage": "checkout", "code": "build_busy",
                     "name": name, "nothing_changed": True, "retry": True,
                     "error": f"Nothing changed: {name}'s last build is still "
                              "being checked in the background; try again "
                              "when that check is done"}
    from .patches import _load_patches
    live = _load_patches(cfg.workdir, name)
    if live.get("_load_error"):
        return 409, {"ok": False, "stage": "checkout", "code": "patches_corrupt",
                     "name": name, "nothing_changed": True,
                     "error": "Nothing changed: " + str(live["_load_error"])}
    busy = sorted(int(k) for k, r in (live.get("patches") or {}).items()
                  if isinstance(r, dict) and r.get("verification") == "pending"
                  and str(k).isdigit())
    if busy:
        return 409, {"ok": False, "stage": "checkout", "code": "verify_busy",
                     "name": name, "nothing_changed": True, "retry": True,
                     "error": f"Nothing changed: the verification of "
                              f"p{busy[0]} is running; try again when it "
                              "is done"}
    ws = working_state(cfg, name)
    # no one else's work stands on the agent's own copy
    bad = expect_guard(cfg, name, expect_now(cfg, name, ws) if own_copy else body.get("expect"), ws)
    if bad is not None:
        return bad
    # a fresh copy (the artifact decides; a removed copy can leave old aliases)
    from ..versions import has_artifact
    fresh = own_copy and bool(copy_base) and (not ws["version"]
                                              or not has_artifact(cfg.data_dir, name))
    if fresh:
        # the claim first: only this marker makes it the agent's copy
        from . import agent_copy
        from ..items import ItemError
        try:
            agent_copy.write_marker(cfg.workdir, name, getattr(cfg, "actor", ""),
                                    copy_base or owner, data_dir=cfg.data_dir)
        except ItemError as error:
            if error.code != "kernel_busy":
                raise
            return 409, {"ok": False, "stage": "checkout", "code": error.code,
                         "name": name, "retry": True, "nothing_changed": True,
                         "error": "The previous unfinished copy is still being erased; try again shortly"}
        # nothing of a fresh copy is trusted, an old alias included
        ws = {"version": None, "patch": 0, "patch_version": None,
              "state": None}
    if not ws["version"] and not fresh:
        return 409, {"ok": False, "stage": "checkout", "code": "no_working_state",
                     "name": name, "nothing_changed": True,
                     "error": f"Nothing changed: {name}'s working copy has no "
                              "saved version to come back to; build it first"}
    from ..versions import resolve_snapshot as _rs
    _pd, _part = _rs(cfg.data_dir, ws["version"], kernel=name) if not fresh else (None, {})
    pform = _form_refusal(_part, name) if isinstance(_part, dict) else (
        f"the frozen build of your working copy {_short(ws['version'])} "
        "cannot be read, so it could not be put back")
    if pform is not None:
        return 409, {"ok": False, "stage": "checkout", "code": "multi_file",
                     "name": name, "nothing_changed": True,
                     "error": "Nothing changed: " + pform}
    if own_copy and not fresh and not body.get("via"):
        from . import agent_copy
        cm = agent_copy.read_marker(cfg.workdir, name) or {}
        if cm.get("from_state") == vid and cm.get("version") == ws["state"]:
            return 200, {"ok": True, "stage": "done", "op": "checkout",
                         "name": name, "state": vid, "unchanged": True,
                         "copy_of": copy_base, "working": ws,
                         "apply_chain": False,
                         "note": f"{name} already holds {_short(vid)}"}
    if ws["state"] == vid and not fresh:
        return 200, {"ok": True, "stage": "done", "op": "checkout",
                     "name": name, "state": vid, "unchanged": True,
                     "working": ws, "apply_chain": False,
                     "note": f"{_short(vid)} is already your working copy"}
    mid = "co_" + format(int(time.time()), "x") + secrets.token_hex(4)
    prev = dict(ws, cubin_sha256=_active_sha(cfg, name)) if not fresh else {
        "version": None, "patch": 0, "patch_version": None, "state": None,
        "cubin_sha256": None}
    mark = {"schema": MARKER_SCHEMA, "id": mid, "name": name,
            "actor": getattr(cfg, "actor", None), "t": int(time.time()),
            "target": vid, "prev": prev}
    mdir = _write_marker(cfg, name, mid, mark)
    saved = None
    try:
        with open(os.path.join(mdir, "patches.json")) as f:
            saved = json.load(f)
    except (OSError, ValueError):
        saved = None
    base_vid = base_desc.get("id")
    done, built, memo = [], False, None
    new_base = ws["version"]
    pid = 0
    from ..versions import alias_names, resolve_snapshot
    from .agent_copy import family_aliases
    lin = desc.get("lineage") or {}
    pid_of_state = next((int(k.rsplit(":p", 1)[1]) for k in family_aliases(cfg.data_dir, [owner])
                         if k.startswith(f"patch:{owner}:p") and k.rsplit(":p", 1)[1].isdigit()
                         and alias_names(cfg.data_dir, k, desc)), None)
    from_source = None           # why the exact way back was not taken
    not_reapplied = None         # the SASS edit a source rebuild could not carry
    inline = None                # {applied, why?} of an inline-SASS re-apply
    restored = None              # the plans brought back before an inline-SASS re-apply
    plans_before = None          # the plan files as they were then, which a failure puts back
    carried = None               # a fresh copy's plans and pin, carried before its re-apply
    try:
        # (3) the base, unless it already is the working base
        via = body.get("via")
        replayed = False
        from ..versions import is_slim, slim_error
        if ws["version"] != base_vid and via in ("undo", "redo") and is_slim(base_desc):
            # an arrow is exact or refused, and a slim state's listing is
            # built again only by Work from here
            raise _Fail("not_exact", slim_error(base_desc))
        if ws["version"] != base_vid and via in ("undo", "redo"):
            # Undo/redo returns to a state the person stood on: its frozen
            # bytes come back exactly, never a rebuild that could drift.
            built = True
            try:
                _replay_base(cfg, name, base_desc, base_art)
            except _Fail as f:
                # an arrow is exact or refused (§2.3); look mode can rebuild it
                raise _Fail("not_exact", f"{_short(vid)}'s exact machine code "
                                         f"cannot be put back here ({f.why})")
            new_base, replayed = base_vid, True
            done.append(f"put {_short(base_vid)} back from its frozen build")
        if ws["version"] != base_vid and not replayed:
            built = True
            b = _build_base(cfg, name, base_desc, base_art, src, lk)
            new_base, memo = b["version_id"], b.get("memo")
            done.append(f"rebuilt {_short(base_vid)}"
                        + (" (memo hit)" if memo == "hit" else ""))
            if b["drift"]:
                from_source = "the machine code differs"
            if cross:
                # a SASS edit stays with the machine code it was made on
                from_source = f"it is {owner}'s state"
        # (4) the patch: re-adopted exactly when the base is; otherwise an
        # inline-SASS state re-applies from the source and other edits stay behind
        if derived and from_source is None:
            try:
                pid = _readopt(cfg, name, desc, saved, mid)
                done.append(f"applied p{pid} again")
            except _Fail as f:
                from_source = f.why
        if from_source is not None and via in ("undo", "redo"):
            raise _Fail("not_exact", f"{_short(vid)} would not come back exactly "
                                     f"({from_source})")
        if derived and from_source is not None:
            # the source's own inline SASS comes back first: a rebuilt marker
            # twin is never left active when its blocks can apply
            has_inline = bool((base_art.get("inline_sass") or {}).get("blocks"))
            if working_state(cfg, name)["patch"]:
                _activate(cfg, name, 0)
            if lin.get("kind") in _SOURCE_BORNE or has_inline:
                # the plans come back first, so the #NAME rows bind with this state's
                # [sass_defines] (docs/PLAN_DEFINES.md §4), not today's: a fresh copy's from
                # its target, then the state's own
                if fresh:
                    carried = _carry_into_copy(cfg, copy_base, name)
                if plans_back:
                    plans_before = _plan_files(cfg, name)
                    restored = _plans_back(cfg, owner, name, vid)
                inline = _reapply_inline(cfg, name, lin if lin.get(
                    "kind") in _SOURCE_BORNE else {})
                if inline.get("applied"):
                    pid = inline["patch_id"]
                    done.append(f"re-applied the inline SASS as p{pid}")
                elif working_state(cfg, name)["patch"]:
                    _activate(cfg, name, 0)
            if lin.get("kind") not in _SOURCE_BORNE:
                not_reapplied = pid_of_state or lin.get("patch_id") or "?"
        elif not derived and ws["patch"] and not built:
            _activate(cfg, name, 0)
            done.append("deactivated the SASS patch")
        # (5) identity
        same_base = None
        same_as = None
        if from_source is not None:
            identity = "rebuilt_from_source"
            ws_now = working_state(cfg, name)
            state_now = ws_now["state"]
        elif derived:
            state_now = vid
            # the state's own patch bytes on a base with only the same cubin
            if new_base != base_vid:
                identity, same_as, same_base = "same_cubin", vid, new_base
            else:
                identity = "exact"
        else:
            state_now = new_base
            identity = "exact" if new_base == vid else "same_cubin"
            same_as = vid if identity == "same_cubin" else None
        ws2 = working_state(cfg, name)
        if not state_now or ws2["state"] != state_now:
            raise _Fail("internal", f"the working copy ended at "
                                    f"{_short(ws2['state'])}, not "
                                    f"{_short(state_now)}")
    except Exception as e:
        f = e if isinstance(e, _Fail) else _Fail(
            "internal", f"{type(e).__name__}: {e}")
        if fresh:
            # a copy this request made has nothing to put back: remove it whole
            gone = _remove_copy(cfg, name)
            return 409, {"ok": False, "stage": "checkout", "code": f.code,
                         "name": name, "reason": f.why, "done": done,
                         "removed": not gone["left"], "left": gone["left"],
                         "apply_chain": False,
                         "error": f"{name} was not made from {_short(vid)}: "
                                  f"{f.why}" + ("" if not gone["left"] else
                                  "; left on disk: " + ", ".join(gone["left"]))}
        return _fail_and_roll_back(cfg, name, lk, mark, mdir, built, f, done, plans_before)
    # (6) commit: the marker goes; the dispatcher records the event
    shutil.rmtree(mdir, ignore_errors=True)
    if own_copy:
        from . import agent_copy
        cm = agent_copy.read_marker(cfg.workdir, name)
        if cm is not None:
            agent_copy.write_marker(cfg.workdir, name, cm["owner"],
                                    cm["copy_of"], data_dir=cfg.data_dir, from_state=vid,
                                    version=state_now)
    if fresh and carried is None:
        carried = _carry_into_copy(cfg, copy_base, name)
    # the state's own launch plans come back with it, a copy's from its target
    plans_back = (restored if restored is not None else _plans_back(cfg, owner, name, vid) if plans_back
                  else {"back": [], "errors": []})
    tc = toolchain_change(base_desc)
    out = {"ok": True, "stage": "done", "op": "checkout", "name": name,
           "version_id": state_now, "state": vid, "identity": identity,
           "exact": identity == "exact",
           "base_version_id": ws2["version"], "patch_id": pid,
           "arch": base_art.get("arch"), "previous": prev,
           "rebuilt": built, "done": done,
           "toolchain": {"then": tc["then"], "now": tc["now"]},
           # the browser's apply chain never runs on a checkout reply
           "apply_chain": False,
           **({"via": body.get("via")} if body.get("via") else {}),
           **({"copy_of": copy_base} if own_copy and copy_base else {}),
           "note": (f"now working from {_short(state_now)}"
                    + (f" · same cubin as {_short(same_as)}" if same_as
                       else ""))}
    if carried is not None:
        out["copied_from"] = carried
    if plans_back["back"] or plans_back["errors"]:
        out["plans_back"] = plans_back
        if plans_back["back"]:
            out["note"] += " · " + _plans_back_line(plans_back["back"])
    if memo:
        out["memo"] = memo
    if same_as:
        out["same_cubin_as"] = same_as
    if same_base:
        out["same_cubin_base"] = same_base
        out["note"] += f" · its base is {_short(same_base)}, the same cubin as {_short(base_vid)}"
    if from_source is not None:
        _p, old_art = resolve_snapshot(cfg.data_dir, vid, kernel=owner)
        # a slim original has its cubin but no listing to count instructions against (versions.slim), so the reply
        # and History carry no count for it (exptree reads differs.n)
        slim_old = old_art is None and is_slim(_p)
        differs = None if slim_old else sass_differs(old_art, resolve_snapshot(cfg.data_dir, state_now, kernel=name)[1])
        why = ("toolchain changed" if tc["changed"] else
               "build settings changed" if tc["then"] else
               "toolchain or build settings changed")
        n, by = (0, {}) if slim_old else (differs["n"], differs["by_function"])
        kept = "the original's cubin is kept" if slim_old else "the original stays viewable in look mode"
        if slim_old:
            count = "the original's listing was kept slim, so its instructions are not counted"
        elif n:
            count = f"{n} instruction{'s differ' if n != 1 else ' differs'}" + (
                f" in {next(iter(by))}" if len(by) == 1 else "")
        elif differs.get("encodings"):
            e = differs["encodings"]
            count = (f"no instruction text differs ({e} encoding"
                     f"{'s do' if e != 1 else ' does'})")
        else:
            count = "no instruction text differs (the cubin's layout does)"
        if cross:
            from . import agent_copy
            om = agent_copy.read_marker(cfg.workdir, owner)
            whose = (agent_copy.label(owner, om["copy_of"]) if om else None) \
                or owner
            line = (f"Built {name} from {_short(vid)} of {whose}, as its "
                    f"source: {count} from that build; {kept}.")
            if own_copy and copy_base:
                line = (f"{name} is your own copy of {copy_base} (work on it "
                        f"by that name), built from {_short(vid)} of {whose}, "
                        f"as its source: {count} from that build."
                        + (_carried_line(carried, copy_base) if carried else ""))
        else:
            line = (f"Rebuilt from this state's source; machine code differs "
                    f"from the original build ({why}): {count}; {kept}.")
        if not_reapplied is not None:
            line += (f" SASS edit p{not_reapplied} was not re-applied (it was "
                     "made on " + (f"the machine code of {whose}" if cross
                                   else "the original machine code") + ").")
        if inline is not None and not inline.get("applied"):
            # one line: the refusal's words may run to several lines and end in their own period
            why_inline = " ".join(str(inline.get("why") or "refused").split()).rstrip(".")
            line += f" Its inline SASS did not apply on the new machine code: {why_inline}."
        out.update({"rebuilt_from_source": True, "from_state": vid,
                    **({"from_target": owner} if cross else {}),
                    "differs": differs, "line": line, "note": line,
                    "toolchain_changed": tc["changed"]})
        if not_reapplied is not None:
            out["patch_not_reapplied"] = not_reapplied
        if inline is not None:
            out["inline_sass_reapplied"] = bool(inline.get("applied"))
        # durable: the state bar's "rebuilt from" chip reads this alias
        try:
            _note_rebuilt(cfg, name, state_now, vid)
        except Exception as e:
            out["rebuilt_alias_warning"] = f"{type(e).__name__}: {e}"
    return 200, out


def _fresh_acceptance(cfg, base: str) -> Tuple[Optional[dict], Optional[str]]:
    """``(predicate, None)`` when the base's acceptance predicate was authored for the pin the base holds
    now, so a copy may take it; ``(None, why it stays behind)`` when it is stale for the base, as ref_config's
    ``stale`` judges it (the stored ``authored_for_version_id`` against the stored pin); ``(None, None)`` with
    no predicate. Written again for the copy, a stale predicate would claim to be fresh for the copy's pin.
    One read of the base's aliases head, so the pin and the predicate are of one moment."""
    from .. import items
    from ..versions import ref_state
    try:
        pin, rc = ref_state(cfg.data_dir, base)
    except items.ItemError as e:
        if e.code == "head_unreadable":         # as ref_config_shown: the view shows no predicate
            return None, None
        raise
    pred = (rc or {}).get("acceptance")
    if pred is None:
        return None, None
    authored = rc.get("authored_for_version_id")
    if authored and authored == pin:
        return pred, None
    return None, ("the base's acceptance predicate is stale (it was written for another reference than the "
                  "base's pin), so the copy does not take it")


def _carry_into_copy(cfg, base: str, copy: str) -> dict:
    """A new copy runs as ``base`` does: its TOML launch plans, the version a person or an agent pinned as its
    reference and that pin's acceptance predicate while it is fresh for the base (:func:`_fresh_acceptance`). Each is
    best effort and reported. A pin of ``base``'s own reference twin is not carried: the copy's counterpart is its own
    source's reference, which a compare builds on demand and which needs no pin (docs/COMPARISONS.md section 1)."""
    from ..versions import alias_descriptor
    from .catalog_ops import _copy_plans
    from .ref_blocks_build import twin_of, version_artifact
    from .ref_ops import _op_ref_config, _op_ref_set, shown_alias
    out = {"name": base}
    try:
        out["plans"], out["plans_skipped"] = _copy_plans(cfg, base, copy)
    except Exception as e:                      # noqa: BLE001 — the copy itself stands
        out["plans"], out["plans_skipped"] = [], [{"why": f"{type(e).__name__}: {e}"[:300]}]
    try:
        # the base's own aliases head, read as the version view shows it, not the whole view
        ref = shown_alias(cfg.data_dir, "ref:" + base)
        pred, stale = _fresh_acceptance(cfg, base)
        if stale:
            out["acceptance_skipped"] = stale
        pinned = version_artifact(alias_descriptor(cfg.data_dir, "ref:" + base)) if ref else None
        if ref and isinstance(pinned, str) and twin_of(cfg, pinned) == base:
            out["ref_skipped"] = "the base's own reference twin: the copy's own source states its reference"
            if pred is not None and not stale:
                out["acceptance_skipped"] = ("the base's acceptance predicate was written for its own reference twin, "
                                             "which the copy does not take")
            ref = None
        if ref:
            # and the function of it the base's pin names, when it names one (ref_set's `function`)
            from ..versions import ref_pin
            function = ref_pin(cfg.data_dir, base)[2]
            code, rep = _op_ref_set(cfg, {"name": copy, "version": ref,
                                          **({"function": function} if function else {})})
            out["ref"] = ref if code == 200 and rep.get("ok") else None
            if out["ref"] is None:
                out["ref_error"] = str(rep.get("error") or f"HTTP {code}")[:300]
            if out["ref"] and pred is not None:
                code, rep = _op_ref_config(cfg, {"name": copy, "acceptance": pred})
                if code != 200 or not rep.get("ok"):
                    out["acceptance_error"] = str(rep.get("error") or f"HTTP {code}")[:300]
    except Exception as e:                      # noqa: BLE001
        out["ref_error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def _plan_files(cfg, name: str) -> dict:
    """``{path: bytes}`` of every file of the artifact's ``plans/`` and its plan ledger, so a checkout
    that brought a state's plans back and then failed puts them back (:func:`_restore_plan_files`)."""
    from .plan_versions import _path as ledger_path
    root = os.path.join(cfg.workdir, name, "plans")
    paths = [ledger_path(cfg.workdir, name)]
    if not os.path.islink(root):
        for d, _dirs, files in os.walk(root):
            paths += [os.path.join(d, f) for f in files]
    out = {}
    for p in paths:
        try:
            if not os.path.islink(p):
                with open(p, "rb") as fh:
                    out[p] = fh.read()
        except OSError:
            pass
    return out


def _restore_plan_files(cfg, name: str, before: dict) -> None:
    """Make the artifact's plan files exactly ``before`` again (:func:`_plan_files`)."""
    from .validate import _atomic_output
    now = _plan_files(cfg, name)
    for p in set(now) - set(before):
        os.unlink(p)
    for p, data in before.items():
        if now.get(p) != data:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with _atomic_output(p, "wb") as fh:
                fh.write(data)


class _KeepOwn(Exception):
    """A state's own plan stays unrestored but recorded (checkout_ops._plans_back)."""


def _plans_back(cfg, src: str, dst: str, vid: str) -> dict:
    """Bring back each plan state ``vid`` of ``src`` was made under (serve/plan_versions.py)
    onto the same function of ``dst``, where it launches otherwise than ``dst``'s plan now.
    A plan whose launch is the same stays as it is, other edits included, and a plan the
    checked-out build has no function for, or that no longer evaluates, is reported, not
    saved. Best effort: ``{"back": [...], "errors": [...]}``."""
    from . import plan_files, plan_ops, plan_versions
    back, errors = [], []
    for key, rows in sorted(plan_versions.ledger(cfg.workdir, src).items()):
        own = plan_versions.plan_of(rows, vid)
        if own is None or not isinstance(own.get("text"), str) or not own.get("launch"):
            continue
        fn, pname, sub = own.get("function"), own.get("plan_name") or "main", None
        body = {"name": dst, "function": fn,
                **({"plan_name": pname} if pname != "main" else {})}
        try:
            sub, err = plan_files.subject_of(cfg, body)
            if err is not None or sub.get("symbol_note") or sub.get("function") != fn:
                # the build has no such function: never another function's plan
                continue
            now, got = None, None
            if plan_files.plan_format_of(sub) is not None:
                key = plan_versions.plan_key(sub)
                got = plan_versions._plan_file(sub["dir"], key)
                if got is not None:
                    now = plan_versions.evaluated_launch(sub["dir"], key, got[0], got[2])
            # no plan file (an in-file #plan layer alone is none): bring it back; one whose
            # evaluation is stale: its launch is unknown, so it stays, and the state's own plan is
            # recorded again below
            keys = (plan_versions.launch_differs(own["launch"], now) if now
                    else ["plan"] if got is None else None)
            if keys == []:
                continue
            if keys is None:
                errors.append({"function": fn, "why": "the plan in force has a stale "
                               "evaluation, so whether it launches otherwise is unknown"})
                raise _KeepOwn()
            code, rep = plan_ops._op_plan(cfg, dict(body, source=own["text"],
                                                    format=own.get("fmt") or "toml"))
            if code == 200 and rep.get("saved", rep.get("ok")):
                back.append({"function": fn, "plan_name": pname, "differs": keys,
                             "hash8": own["sha"][:8], "saved_for": own.get("for"),
                             "launch": own.get("launch"), "was": now})
                continue
            errors.append({"function": fn, "why": str(rep.get("error") or f"HTTP {code}")[:300]})
        except _KeepOwn:
            pass
        except Exception as e:                  # noqa: BLE001 — the checkout itself stands
            errors.append({"function": fn, "why": f"{type(e).__name__}: {e}"[:300]})
        try:
            if src == dst or sub is not None:
                plan_versions.note_kept(cfg, dst, key if src == dst
                                        else plan_versions.plan_key(sub), own)
        except Exception:                       # noqa: BLE001
            pass
    return {"back": back, "errors": errors}


def _plans_back_line(back: list) -> str:
    one = back[0]
    shape = ", ".join(f"{k} {(one.get('launch') or {}).get(k)}" for k in one.get("differs") or ()
                      if k in (one.get("launch") or {}))
    return (f"its launch plan came back too ({shape})" if len(back) == 1 and shape else
            f"its launch plan{'s' if len(back) != 1 else ''} came back too")


def _carried_line(carried: dict, base: str) -> str:
    n = len(carried.get("plans") or [])
    what = ([f"{n} launch plan{'s' if n != 1 else ''}"] if n else []) + (
        ["its reference"] if carried.get("ref") else [])
    left = len(carried.get("plans_skipped") or []) + bool(
        carried.get("ref_error") or carried.get("acceptance_error"))
    return ((f" It runs with {base}'s {' and '.join(what)}." if what else
             f" {base} had no launch plan to bring along.")
            + (" Not everything came along: see copied_from." if left else "")
            + f" {base} itself did not move.")


def rebuilt_alias(name: str, vid: str) -> str:
    """``rebuilt:<target>:<version>``: the vindex alias naming the state a
    version was rebuilt from."""
    return f"rebuilt:{name}:{vid}"


def _note_rebuilt(cfg, name: str, new_vid: str, from_vid: str) -> None:
    from ..versions import set_aliases
    set_aliases(cfg.data_dir, {rebuilt_alias(name, new_vid): from_vid})


def _reapply_inline(cfg, name: str, lin: dict) -> dict:
    """Re-apply an inline-SASS state's blocks on new machine code through the
    ordinary apply op -> ``{applied, patch_id?, why?}``. The new record earns
    its own verification."""
    from ..inline_sass.errors import refusal_words
    from .inline_sass_ops import _op_inline_sass
    # verify inline: the verdict and its version snapshot land before the reply
    body = {"name": name, "verify": "inline"}
    if isinstance(lin.get("mode"), str) and lin["mode"]:
        # a state stored before the presets names exact_safe: it re-applies as nvidia_mimicry
        from ..inline_sass.syntax import canonical_mode
        body["mode"] = canonical_mode(lin["mode"])
    try:
        # this checkout holds the build lock and made the state the patch lands on
        code, p = _op_inline_sass(cfg, dict(body, expect=expect_now(cfg, name)))
    except Exception as e:
        return {"applied": False, "why": f"{type(e).__name__}: {e}"}
    if not (isinstance(p, dict) and p.get("ok") is True):
        return {"applied": False,
                "why": refusal_words(p) if isinstance(p, dict) else code}
    ws = working_state(cfg, name)
    if not ws["patch"]:
        return {"applied": False, "why": "no patch became active"}
    if not ws["patch_version"]:
        return {"applied": False, "why": "the applied patch has no saved version"}
    return {"applied": True, "patch_id": ws["patch"]}


def _fail_and_roll_back(cfg, name, lk, mark, mdir, built, f: _Fail,
                        done: list, plans_before: Optional[dict] = None) -> Tuple[int, dict]:
    """Roll the working copy back after a failed checkout, the plan files ``plans_before`` holds
    (:func:`_plan_files`, taken before the checkout brought a state's plans back) included."""
    try:
        undone = _rollback(cfg, name, lk, mark, mdir, built)
        if plans_before is not None:
            _restore_plan_files(cfg, name, plans_before)
            undone.append("put the plans back as they were")
    except Exception as e:
        why = e.why if isinstance(e, _Fail) else f"{type(e).__name__}: {e}"
        _note_failed(mdir, f"{f.why}; then the rollback failed: {why}")
        pay = _incomplete_payload(cfg.workdir, name, mark["id"])
        pay.update({"nothing_changed": False, "reason": f.why,
                    "reason_code": f.code, "done": done,
                    "rollback_error": why})
        return 500, pay
    shutil.rmtree(mdir, ignore_errors=True)
    prev = mark.get("prev") or {}
    return 409, {"ok": False, "stage": "checkout", "code": f.code,
                 "name": name, "nothing_changed": True, "reason": f.why,
                 "done": done, "undone": undone, "working": prev,
                 "apply_chain": False,
                 "error": f"Nothing changed: {f.why}. {_short(prev.get('state'))}"
                          " is your working copy again."}


def _op_checkout_repair(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Put the previous working copy back after a Work from here that could not be undone (409 checkout_incomplete names the id)."""
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    mid = body.get("id")
    if not name or not (isinstance(mid, str) and _ID_RE.fullmatch(mid)):
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": "'name' and 'id' (the checkout_incomplete "
                              "reply's checkout_id) are required"}
    from . import agent_copy
    actor = getattr(cfg, "actor", None)
    cm = agent_copy.read_marker(cfg.workdir, name)
    if not (cm is not None and agent_copy.agent_id(actor) is not None
            and cm["owner"] == actor):
        refusal = _actor_refusal(cfg, "checkout_repair")
        if refusal is not None:
            refusal["error"] = (
                f"checkout_repair puts back a person's working copy, or an "
                f"agent's own copy for that agent; this request's principal "
                f"is {actor or 'unknown'!r}, and {name} is not its copy.")
            return 403, refusal
    mdir = os.path.join(_marker_root(cfg.workdir, name), mid)
    from ..items.buildlock import build_lock
    with build_lock(cfg.data_dir, name, blocking=False) as lk:
        if lk.busy:
            return 409, {"ok": False, "stage": "checkout", "code": "build_busy",
                         "retry": True,
                         "error": f"a build of {name} is running; try again"}
        # The marker is read and removed under the writer lock, so a repair that finished
        # first, and any checkout after it, are never put back by a repair that waited.
        mark = _read_marker(cfg.workdir, name, mid)
        if mark is None:
            return 404, {"ok": False, "stage": "request", "code": "not_found",
                         "error": f"no incomplete checkout {mid} of {name}"}
        lk.hold()
        try:
            undone = _rollback(cfg, name, lk, mark, mdir, built=True)
            shutil.rmtree(mdir, ignore_errors=True)
        except Exception as e:
            why = e.why if isinstance(e, _Fail) else f"{type(e).__name__}: {e}"
            _note_failed(mdir, "the repair failed: " + why)
            pay = _incomplete_payload(cfg.workdir, name, mid)
            pay["rollback_error"] = why
            return 500, pay
        finally:
            lk.unhold()
    prev = mark.get("prev") or {}
    return 200, {"ok": True, "stage": "done", "op": "checkout_repair",
                 "name": name, "working": prev, "undone": undone,
                 "note": f"{_short(prev.get('state'))} is your working copy "
                         "again"}
