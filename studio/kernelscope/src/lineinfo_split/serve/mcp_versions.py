"""The version tools: get_version, propose_version (whole source or line edits) and their build replies."""
from __future__ import annotations

import base64
import json
import os
import time
from typing import Optional, Tuple

from .mcp_pages import _bad
from .validate import _MAX_BODY
from rsi_core import mcp as _mcp


_INCLUDE = ("source", "artifact", "plan", "cubin", "cubin_ref")


def _runnable_status(srv, rows: list) -> None:
    """``status: built`` only where a verb can run it: the artifact's cubin is on disk.

    A listed artifact without one says ``no_cubin``, the verbs' refusal code. A batch-built listing
    is not rebuilt under its own name (propose_version refuses to clobber it), so its row names
    ``build_as``, the ``_live`` twin the web UI builds too.
    """
    from .patches import _find_cubin, batch_twin
    op_config = getattr(srv, "_op_config", None)
    if op_config is None:                   # a bare subjects source (tests)
        return
    from .validate import _sanitize_name
    cfg = op_config()
    for r in rows:
        name = r.get("artifact_name")
        if r.get("status") != "built" or not isinstance(name, str) or not name:
            continue
        # a catalog name is data: one that is not a verb's artifact name is never looked up on disk
        found = None if _sanitize_name(name) != name else _find_cubin(cfg, name)
        if found is not None:
            # ...and never through a symlink out of the workdir
            root = os.path.realpath(cfg.workdir)
            try:
                inside = os.path.commonpath((root, os.path.realpath(found))) == root
            except ValueError:
                inside = False
            if inside:
                continue
        r["status"] = "no_cubin"
        if _sanitize_name(name) != name:
            continue
        twin = batch_twin(cfg, name)
        if twin is None:
            continue
        if twin.get("blocked"):
            r["build_as_blocked"] = twin["blocked"]
        else:
            r["build_as"] = twin["name"]
            if twin["built"]:
                r["built_as"] = twin["name"]


def _tool_get_version(handler, args: dict) -> Tuple[int, dict]:
    """One version plus the requested resources, each through ``/api/version/<id>/<r>``'s helper."""
    from ..versions import resolve_snapshot
    from . import (version_cubin_payload, version_plan_payload, version_source_payload)
    token = args.get("id")
    if not isinstance(token, str) or not token:
        return _bad("'id' (a version id or catalog alias) is required")
    include = args.get("include")
    if include is None:
        include = ["source"]
    if not isinstance(include, list) or any(i not in _INCLUDE for i in include):
        return _bad("'include' must be a list drawn from " + "/".join(_INCLUDE))
    srv = handler.server
    # this runs in the serve process, so only a request for the artifact parses it
    need = "artifact" if "artifact" in include else "source" if "source" in include else "proof"
    # a token names no kernel: a version id names its one build, an alias its own kernel's
    desc, art = resolve_snapshot(srv.data_dir, token, kernel=None, need=need)
    resolved_from = None
    if desc is None:
        # an artifact name: its current version, as sass_diff takes it
        from ..versions import alias_version_id
        from .validate import _sanitize_name
        vid = (alias_version_id(srv.data_dir, token + ".json")
               if _sanitize_name(token) == token else None)
        if vid:
            desc, art = resolve_snapshot(srv.data_dir, vid, kernel=token, need=need)
            resolved_from = {"artifact": token, "version_id": vid}
        if desc is None and not vid:
            # then a unique id prefix, as the page shows it; too short or ambiguous refuses
            from ..versions import resolve_prefix
            full, perr = resolve_prefix(srv.data_dir, token)
            if perr is not None and perr[1].get("code") != "unknown_version":
                return perr
            if perr is None and full != token:
                desc, art = resolve_snapshot(srv.data_dir, full, kernel=None, need=need)
        if desc is None and not token.startswith("v_"):
            # an unknown v_ id keeps the HTTP route's refusal word for word (the parity test)
            return 404, {"ok": False, "stage": "request", "code": "unknown_version",
                         "error": f"unknown version {token!r}: no version id, "
                                  "alias or built artifact of that name",
                         "hint": "exp_tree {name, compact: true} lists an "
                                 "artifact's versions (v_…)"}
    if desc is None:
        return 404, {"ok": False, "stage": "request", "code": "unknown_version",
                     "error": f"unknown version {token!r}"}
    if art is None:
        from ..versions import is_slim, slim_refusal
        if is_slim(desc):
            return slim_refusal(desc)          # its artifact, asked for: the HTTP route's reply
        return 409, {"ok": False, "stage": "integrity",
                     "error": f"version {desc.get('id')} failed integrity "
                              "re-verification; refusing to serve its "
                              "resources"}
    if "cubin_ref" in include:
        from .validate import advanced_arch_refusal
        refused = advanced_arch_refusal("cubin_ref", (desc.get("target") or {}).get("arch"))
        if refused:
            return refused
    out = {"ok": True, "stage": "done", "version": desc,
           **({"resolved_from": resolved_from} if resolved_from else {})}
    # Of several resources, a missing one is named in `missing` and the rest still come back. One
    # resource keeps the HTTP route's refusal, and nothing present refuses with the first.
    missing: dict = {}
    first_miss = None
    asked = [r for r in _INCLUDE if r in include]

    def _absent(rsrc, code, p):
        nonlocal first_miss
        if code != 404 or len(asked) < 2:
            return True
        missing[rsrc] = p.get("error") or f"no {rsrc}"
        first_miss = first_miss or (code, p)
        return False

    if "source" in include:
        code, p = version_source_payload(desc, art)
        if code != 200:
            if _absent("source", code, p):
                return code, p
        else:
            out["source"] = p["source"]
    if "artifact" in include:
        out["artifact"] = art
    if "plan" in include:
        code, p = version_plan_payload(srv._op_config(), desc)
        if code != 200:
            if _absent("plan", code, p):
                return code, p
        else:
            out["plan"] = p
    cub = None
    if "cubin" in include or "cubin_ref" in include:
        code, cub = version_cubin_payload(srv.data_dir, desc, workdir=getattr(srv, "workdir", None))
        if code != 200:
            for r in ("cubin", "cubin_ref"):
                if r in include and _absent(r, code, cub):
                    return code, cub
            cub = None
    if "cubin" in include and cub is not None:
        p = cub
        # the bytes' verdict, whole, ahead of them (a paged outline shows it)
        out["verdict"] = p["verdict"]
        out["cubin_b64"] = base64.b64encode(p["cubin"]).decode()
    if "cubin_ref" in include and cub is not None:
        # the cubin staged on this serve's KernelBox, named by sha256, which makes it runnable
        # there: a SASS patch's bytes are staged only through its verification gate. The raw
        # bytes (include cubin) are a download, not a run, and carry their verdict instead.
        from ..versions import is_cubin_derived
        from .patches import frozen_version_gate, public_import_state_refusal
        # a build passes the gate unread, so the serve process makes it no op config, except on a public serve, where
        # an import's saved state is the cubin a person uploaded and is never staged to run
        from .server import public_switch
        gate = (frozen_version_gate(srv._op_config(), desc, action="export") if is_cubin_derived(desc)
                else public_import_state_refusal(srv._op_config(), desc, "export") if public_switch() else None)
        if gate is not None:
            return gate
        p = cub
        from . import cubin_ref as _cref
        where = args.get("boundary")       # checked by the binding against the boundary list
        if not where:
            with _mcp.using(None):
                where = _mcp.current_boundary_name()
        # pinned by name: the process default may switch while this stages; shared, because the
        # ref goes to an agent, another KernelBox client
        with _mcp.using(where if where else _mcp.UNNAMED):
            recs, bad = _cref.export_refs([p["cubin"]], boundary=where, share=True)
        if bad is not None:
            return bad
        out["verdict"] = p["verdict"]
        out["cubin_ref"] = dict(_cref.public(recs[0]), how=_cref.how(recs[0]["sha256"], where))
    if missing:
        if len(missing) == len(asked):
            return first_miss          # nothing asked for is here
        out["missing"] = missing
    return 200, out


def _source_refusal(error: str, hint: str, code: str = "source_required") -> Tuple[int, dict]:
    return 400, {"ok": False, "stage": "request", "code": code, "error": error, "hint": hint}


_SOURCE_HOW = ("send it: source (the .cu text), or files {relpath: text} with "
               "main; an artifact's own: artifact_slice {name, fields: [\"%s\"]}")


# A source-less rebuild builds the latest version's text over the kernel's saved work, so it refuses
# whenever that work is something else: a person's text is never overwritten by a tool.
def _default_build_source(srv, name: str):
    """The source a ``propose_version`` without ``source`` builds: ``(source, source_from)``,
    ``(None, refusal)``, or ``(None, None)`` for a name the op refuses itself. ``source`` is the
    version's posted tree (posted_tree.py, ``{files, main, include_dirs}``) for a files build.

    The default is the artifact's own: the latest version of ``name`` (re-verified), else
    ``<name>.json``'s recorded source; for a ``<k>_live`` twin not built yet, the batch listing
    ``k``'s. A build from several files defaults only to its version's whole posted tree, never
    one text, so one built before posted trees were kept refuses.
    """
    import hashlib
    from .. import items
    from .. import posted_tree
    from ..versions import (alias_version_id, artifact_claimed, artifact_path, posted_tree_of,
                            resolve_snapshot)
    from . import version_source_payload
    from .patches import batch_twin
    from .validate import _sanitize_name
    if _sanitize_name(name) != name:
        return None, None
    dd = srv.data_dir
    cands = [(name, f"the latest version of {name!r}")]
    base = name[:-len("_live")] if name.endswith("_live") else ""
    if base and not artifact_claimed(dd, name):
        twin = batch_twin(srv._op_config(), base)
        if twin is not None and twin.get("name") == name:
            cands.append((base, f"the batch listing {base!r} (the first build of its live twin)"))
    from .artifact_slice import confined_path
    unreadable = None                # a listing that is here but cannot be read
    for art_name, why in cands:
        art, vid = None, alias_version_id(dd, art_name + ".json")
        if vid:
            desc, art = resolve_snapshot(dd, vid, kernel=art_name)
            if art is None:
                # a version that fails re-verification is never swapped for the file's text
                return None, _source_refusal(
                    f"no source sent, and {art_name!r}'s latest version {vid} "
                    "failed integrity re-verification", _SOURCE_HOW % "orig_source")
        else:
            # no version, which only a data dir without an item store has: the artifact file's
            # recorded source, never through a link out
            try:
                real = confined_path(dd, artifact_path(dd, art_name))
            except FileNotFoundError:
                continue
            if real is None:
                continue
            why = why.replace("the latest version of", "the recorded source of")
            try:
                art = json.loads(items.read_payload(real))
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as e:
                unreadable = unreadable or f"{art_name}.json: {type(e).__name__}"
                continue
        if not isinstance(art, dict):
            unreadable = unreadable or f"{art_name}.json is not a JSON object"
            continue
        tree, source = posted_tree_of(dd, desc, art, kernel=art_name) if vid else (None, None)
        if tree is None and isinstance(art.get("posted_tree"), dict):
            return None, _source_refusal(
                f"no source sent, and {art_name!r}'s version {vid} names the tree it was posted with, "
                "but this serve no longer holds it whole", _SOURCE_HOW % "files",
                code="posted_tree_missing")
        if tree is not None:
            tree = dict(tree, defines=((source or {}).get("build") or {}).get("defines"))
            return tree, {"artifact": art_name, "version_id": vid, "files": sorted(tree["files"])[:64],
                          "sha256": posted_tree.digest_sha(tree)[:16],
                          "why": f"no source sent: built the tree {why} was posted with, with this "
                                 "serve's nvcc flags (nvcc_flags says which)"}
        files = art.get("files")
        if isinstance(files, list) and len(files) > 1:
            return None, _source_refusal(
                f"no source sent, and {art_name!r} was built from {len(files)} "
                "files: a default of one text would drop the rest",
                _SOURCE_HOW % "files")
        code, p = version_source_payload({"id": vid or art_name}, art)
        if code != 200:
            return None, _source_refusal(
                f"no source sent, and {art_name!r} records no source text",
                _SOURCE_HOW % "orig_source")
        src = p["source"]
        return src, {"artifact": art_name, "version_id": vid,
                     "sha256": hashlib.sha256(src.encode()).hexdigest()[:16],
                     "why": f"no source sent: built {why}, with this serve's "
                            "nvcc flags (nvcc_flags says which)"}
    if unreadable:
        return None, _source_refusal(
            f"no source sent, and {name!r}'s listing cannot be read ({unreadable})",
            _SOURCE_HOW % "orig_source", code="artifact_unreadable")
    # the code every "not here" refusal carries, so a deployment's after-restart hint rides it
    return None, _source_refusal(
        f"no source sent, and there is no artifact {name!r} (or batch listing "
        "behind it) to take one from", _SOURCE_HOW % "orig_source",
        code="unknown_artifact")


def _current_version(srv, name) -> Optional[dict]:
    """``{version_id, created_at}`` of the version ``name`` resolves to now, or None (a note only)."""
    from .validate import _sanitize_name
    if not isinstance(name, str) or not name or _sanitize_name(name) != name:
        return None
    try:
        from ..versions import alias_version_id, descriptor_of
        vid = alias_version_id(srv.data_dir, f"{name}.json")
        if not isinstance(vid, str) or not vid:
            return None
        desc = descriptor_of(srv.data_dir, vid, kernel=name) or {}
    except Exception:                       # noqa: BLE001 — a note only
        return None
    return {"version_id": vid, "created_at": desc.get("created_at")}


def _artifact_arch(srv, name) -> Optional[str]:
    from .validate import artifact_arch
    return artifact_arch(srv.data_dir, name)


# Refusals an arch this adapter filled in can cause where the request without it builds (a box
# whose only GPU, or a compile-only pick, names another arch): the build then goes ahead as asked.
_KEPT_ARCH_REFUSALS = ("arch_mismatch", "compile_only")


def _head_insert(p: dict, extra: dict) -> dict:
    """``p`` with ``extra``'s keys right after ok/stage, where an agent reads first."""
    head = {k: p[k] for k in ("ok", "stage") if k in p}
    return {**head, **extra, **{k: v for k, v in p.items() if k not in head and k not in extra}}


def _reapply_inline_sass(handler, args: dict, name: str, p: dict) -> dict:
    """Patch a rebuilt artifact's ``__sass__`` blocks again, as ``kernel_new`` does.

    The rebuild reset the patch stack and left the marker twin's cubin, which does not run the SASS
    the source shows. The reply gains ``inline_sass_patch``, and its blocks' own warnings join its own
    (catalog_ops.block_warnings).
    When the blocks did not patch, the build stands (the source may be mid-edit) with ``build_ok``,
    but ``ok`` goes false: scripts read ``ok`` as "the artifact runs what was asked".
    """
    from .catalog_ops import _inline_blocks, _patch_info, block_warnings, census_of_patch
    if not _inline_blocks(p):
        return p
    if p.get("upgrade_token"):
        # phase B builds the cubin again and would reset a patch made now
        return {**p, "inline_sass_patch": {
            "ok": False, "code": "phased",
            "next": f"after recompile_upgrade: inline_sass {{name: {name!r}, expect: its reply's "
                    "working}}"}}
    # The manifest store this build wrote, from its own reply: a later body-only build changes only
    # this, and a read of the file now could already be that build's.
    store_sha = p.get("inline_sass_store_sha256")
    # the state this build left: one that moved since refuses rather than patch another state
    expect = p.get("working")
    body = {"name": name, "verify": "inline", "expect": expect}
    for k in ("boundary", "lock_wait", "cancel_id", "req_id"):
        if args.get(k) is not None:
            body[k] = args[k]
    t_patch = time.monotonic()
    out = _patch_this_build(handler, body, args.get("lock_wait") is None)
    if isinstance(p.get("server_ms"), int):
        # the reply's server_ms covers the patch step too, not the build op alone
        p = {**p, "server_ms": p["server_ms"] + int((time.monotonic() - t_patch) * 1000)}
    if out.get("ok"):
        # the patch moved the working copy: the next write's expect is the patch's
        p = {**p, "working": out.get("working")}
    built, base = p.get("cubin_sha256"), out.get("base_sha256")
    landed = "another build landed between this build and its patch"
    moved = []
    if isinstance(built, str) and isinstance(base, str) and built != base:
        moved.append(f"it is on cubin {base[:12]}..., not this build's {built[:12]}... ({landed})")
    if not isinstance(store_sha, str):
        moved.append("this build's reply names no manifest store to tie it to")
    elif out.get("manifest_sha256") != store_sha:
        moved.append(f"it read __sass__ blocks other than this build's ({landed})")
    if out.get("ok") and moved:
        # The build lock was released between the two ops (one lock across both is the design
        # fix): say so, never claim the patch.
        why = (f"patch {out.get('patch_id')} cannot be tied to this build of "
               f"{name!r}: " + "; ".join(moved))
        nxt = f"propose_version {{name: {name!r}}} again, or patches {{name: {name!r}}}"
        return _unpatched_reply(p, "built_over", why, nxt, why, **_patch_info(out))
    if out.get("ok"):
        # every detail level returns this reply, most of them whole: drop the patch step it now did
        from .inline_sass_build import without_done_patch_note
        done = {**p, "inline_sass_patch": _patch_info(out), **census_of_patch(p, out.get("patch_id"))}
        if isinstance(done.get("notes"), list):
            done["notes"] = without_done_patch_note(done["notes"], done)
        if block_warnings(out):
            done["warnings"] = list(p.get("warnings") or []) + block_warnings(out)
        return done
    from ..inline_sass.errors import refusal_words
    why = refusal_words(out)
    # an explained scheduling refusal's fix may be a setting (sb_scope), which is a key of that call
    call = f"inline_sass {{name: {name!r}, expect: {json.dumps(expect)}}}"
    nxt = (f"apply the fix, then call {call}, passing sb_scope if the fix names "
           "one" if out.get("hint") else f"fix the __sass__ blocks and build again, which patches them, "
           f"or {call} to patch this build again")
    warn = (f"its __sass__ blocks did not patch, so the artifact runs the "
            f"marker build until they do ({nxt}): {why}")
    return _unpatched_reply(p, out.get("code") or out.get("stage"), why, nxt, warn, **_patch_info(out))


# the code of a build that compiled but whose __sass__ blocks did not patch (_unpatched_reply)
UNPATCHED = "inline_sass_unpatched"


def _patch_this_build(handler, body: dict, queue: bool) -> dict:
    """The ``inline_sass`` reply for a build's patch step. The step is part of the build, so while
    ``queue`` it stays in line behind the serve's parallel-op limit for as long as the op may run,
    one ``lock_wait`` (60 s at most) per try, rather than hand back ``busy``. The reply's
    ``busy_wait_ms`` is the time those busy tries took before the one that answered."""
    from .lanes import WARM_UNAVAILABLE
    timeout_for = getattr(handler.server, "_op_timeout_for", None)
    start = time.monotonic()
    deadline = start + (timeout_for("inline_sass", body) if queue and callable(timeout_for) else 0)
    out = None
    while True:
        now = time.monotonic()
        left = deadline - now
        if out is not None and left <= 0:
            # busy, and no time left: never start a patch past the deadline
            return dict(out, busy_wait_ms=int((now - start) * 1000))
        # each try waits only what is left (r1, r2)
        one = dict(body, lock_wait=min(left, 60.0)) if queue and left > 0 else dict(body)
        try:
            _code, out = _dispatch(handler, "inline_sass", one)
        except Exception as e:              # a crash is a refusal, not a pass
            out = {"ok": False, "stage": "inline-sass", "error": f"{type(e).__name__}: {e}"}
        out = out if isinstance(out, dict) else {"ok": False, "error": "no reply"}
        # a worker its serve could not fork answers at once: a fork that fails at once (the tasks cap, no memory)
        # tried again at once until the deadline made thousands of dispatches of one call
        if out.get("stage") != "busy" or out.get("code") == WARM_UNAVAILABLE:
            return dict(out, busy_wait_ms=int((now - start) * 1000))


def _unpatched_reply(p: dict, code, why: str, nxt: str, warn: Optional[str], **patch) -> dict:
    """The build reply ``p`` when its ``__sass__`` blocks did not patch: the build stands, ``ok`` is false,
    because a script reads ``ok`` as "the artifact runs what was asked". Its code is UNPATCHED and the
    patch's own ``code`` is its inline_sass_patch's: a build that compiled never answers with the code of a request
    that ran nothing, which the personal front gives a build's count back for."""
    return {**p, "ok": False, "build_ok": True, "stage": "inline-sass", "code": UNPATCHED,
            "error": f"the build succeeded, but its __sass__ blocks did not patch: {why}", "next": nxt,
            "inline_sass_patch": {"ok": False, "code": code, "error": why, "next": nxt, **patch},
            "warnings": list(p.get("warnings") or []) + ([warn] if warn else [])}


def unpatched_kernel_new(p):
    """kernel_new's reply over MCP: one whose posted ``__sass__`` blocks did not patch is not ok. The page
    reads the same op over /api and shows its warning instead."""
    if not isinstance(p, dict):
        return p
    ip = p.get("inline_sass_patch")
    if p.get("ok") is not True or not isinstance(ip, dict) or ip.get("ok") is not False:
        return p
    return _unpatched_reply(p, ip.get("code") or ip.get("stage"), str(ip.get("error") or ""),
                            str(ip.get("next") or ""), None)


# said when a ``files`` build left out files the last one had (a dropped header: "No such file")
FILES_NOTE = ("propose_version {files} builds exactly the files sent: send "
              "every file, the unchanged ones too (project_build {files} "
              "merges into a project's stored files instead)")


def _previous_tree(srv, name) -> Optional[set]:
    """The relpaths of ``name``'s last ``files`` build, or None; read only, no link followed."""
    from .validate import _sanitize_name
    if not isinstance(name, str) or not name or _sanitize_name(name) != name:
        return None
    try:
        workdir = srv._op_config().workdir
    except Exception:                       # noqa: BLE001 — a note only
        return None
    parent = os.path.join(workdir, name)
    tree = os.path.join(parent, "tree")
    if os.path.islink(parent) or os.path.islink(tree) or not os.path.isdir(tree):
        return None
    if os.path.realpath(tree) != os.path.join(os.path.realpath(workdir), name, "tree"):
        return None                         # never list outside the workdir
    out = set()
    for root, dirs, files in os.walk(tree, followlinks=False):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        for fn in files:
            rel = os.path.relpath(os.path.join(root, fn), tree)
            out.add(rel.replace(os.sep, "/"))
        if len(out) > 4096:
            return None
    return out


# propose_version {edits} caps: 330 builds sent 7.8 MB of source, median 22 KB, for mostly
# one-line fixes. The edited text is capped where a sent source is.
EDITS_MAX = 256
EDITS_MAX_BYTES = 1 << 20
EDITS_MAX_BUILT = _MAX_BODY
# an empty edit list's refusal adds where a settings-only rebuild is: the source-less one, whose
# text is the latest version's (_default_build_source), refused when the saved work is not that text
_SETTINGS_ONLY_HOW = (
    "; to rebuild with other settings only, send propose_version with no edits, source or "
    "files, naming the setting, such as {name, defines: {\"BLOCK\": \"128\"}} (defines "
    "replaces the recorded set as a whole). That builds the latest version's text (for a kernel "
    "built from files, its posted tree), and refuses, writing nothing, when the saved work is "
    "not that text, such as a newer edit or a failed build's (unbuilt_work); then send source or files")


_EDITS_HOW = ("the text edits apply to: artifact_slice {name, fields: "
              "[\"orig_source\"]}, or get_version {id, include: [\"source\"]}")
_EDITS_HOW_FILES = ("each file's text edits apply to is the file as it was posted; the files the "
                    "compile read are in artifact_slice {name, fields: [\"files\"]} (orig_source)")


def _match_lines(text: str, needle: str, cap: int = 12) -> list:
    """The 1-based lines where ``needle`` starts in ``text`` (each once, ascending), at most ``cap``."""
    out, at = [], text.find(needle)
    while at >= 0 and len(out) < cap:
        out.append(text.count("\n", 0, at) + 1)
        nl = text.find("\n", at)
        if nl < 0:
            break
        at = text.find(needle, nl + 1)
    return out


# counting every overlap of a long needle in a long run of one character costs needle x matches
_MATCH_COUNT_CAP = 100


def _match_count(text: str, needle: str, cap: int = _MATCH_COUNT_CAP) -> int:
    """How many places ``needle`` starts in ``text``, overlaps included, up to ``cap``.

    str.find stays linear where a per-position regex lookahead scanned source x needle.
    """
    n, at = 0, text.find(needle)
    while at >= 0 and n < cap:
        n += 1
        at = text.find(needle, at + 1)
    return n


def _edits_source(srv, args: dict):
    """propose_version {name, edits: [{old, new}], base_version?}: put the edited text in
    ``args["source"]`` -> ``(None, None)``, ``(None, edited_from)`` or ``((code, refusal), None)``.

    The base is ``base_version`` (a version of this name) or the current one. Each ``old`` must
    match exactly once in the text the edits before it left: no regex, no fuzzy match.

    A base built from files takes ``{file, old, new}`` edits instead, each applied to that file's
    text in the tree the base version was posted with (versions.posted_tree_of). The edited tree
    goes in ``args["files"]``, with the base's main, ``include_dirs`` and defines unless the request
    sent its own, and every file no edit names is sent as posted, so the build is a full resend of
    the edited tree. Edits whose shape does not fit the base refuse ``edits_multi_file``.
    """
    from .validate import _sanitize_name, refuse
    edits, base = args.pop("edits", None), args.pop("base_version", None)
    if edits is None and base is None:
        return None, None
    name = args.get("name")

    def no(code, error, http=400, **kw):
        return refuse(http, "request", code, error, **kw), None
    if edits is None:
        return no("bad_request", "base_version names the version edits apply "
                  "to: send edits [{old, new}] with it")
    if args.get("source") is not None or args.get("files") is not None:
        return no("edits_with_source", "edits build the artifact's text with "
                  "the edits applied: send edits, or source/files, not both")
    if not isinstance(name, str) or not name or _sanitize_name(name) != name:
        return no("bad_request", "edits need name: the artifact whose text they edit")
    if not isinstance(edits, list) or not edits:
        return no("bad_request", "edits must be a non-empty list of {old, new}"
                  + (_SETTINGS_ONLY_HOW if isinstance(edits, list) else ""))
    if len(edits) > EDITS_MAX:
        return no("edits_too_large", f"{len(edits)} edits; the cap is {EDITS_MAX}: "
                  "send the whole source instead")
    sent = filed = 0
    for i, e in enumerate(edits):
        keys = set(e) if isinstance(e, dict) else None
        if not (keys in ({"old", "new"}, {"file", "old", "new"})
                and isinstance(e["old"], str) and isinstance(e["new"], str)
                and (isinstance(e.get("file"), str) and e["file"] or "file" not in keys)):
            return no("bad_request", f"edit {i} must be {{old, new}} (two strings), "
                      "or {file, old, new} for a build from several files")
        filed += "file" in keys
        if not e["old"]:
            return no("bad_request", f"edit {i}: old is empty; it must quote "
                      "text that occurs exactly once")
        try:
            sent += len(e["old"].encode()) + len(e["new"].encode())
        except UnicodeEncodeError:
            return no("bad_request", f"edit {i}: old or new is not valid "
                      "Unicode text (an unpaired surrogate)")
    if filed and filed != len(edits):
        return no("edits_multi_file", f"{filed} of {len(edits)} edits name a file: "
                  "for a build from several files every edit names its file "
                  "({file, old, new}), and for a one-source build none does")
    if sent > EDITS_MAX_BYTES:
        return no("edits_too_large", f"edits carry {sent} bytes; the cap is "
                  f"{EDITS_MAX_BYTES}: send the whole source instead")
    if base is not None and (not isinstance(base, str) or not base):
        return no("bad_request", "base_version must be a version id (v_<hex>)")
    from ..versions import alias_names, alias_version_id, resolve_snapshot
    from . import version_source_payload
    dd = srv.data_dir
    cur = alias_version_id(dd, name + ".json")
    vid = base if base is not None else cur
    if vid is None:
        return no("no_version", f"{name!r} has no version for edits to apply "
                  f"to: build it once with source (propose_version {{name, "
                  "source}} or kernel_new)", http=404)
    desc, art = resolve_snapshot(dd, vid, require_cubin=False, kernel=name)
    if not isinstance(desc, dict):
        # another kernel's one build of it, read only to say whose it is
        desc, art = resolve_snapshot(dd, vid, require_cubin=False, kernel=None)
    if not isinstance(desc, dict):
        # "unknown version" first: the restart hint keys on those words as well as the code
        return no("unknown_version", f"unknown version {vid!r}: not in this serve's "
                  f"catalog (base_version must be a version of {name!r})", http=404)
    vid = desc.get("id") or vid
    owner = (desc.get("resources") or {}).get("original_artifact")
    # the ownership rule checkout uses (checkout_ops._state_of), exact by instance
    if owner != name + ".json" and not any(alias_names(dd, a, desc)
                                           for a in (name + ".json", "current:" + name)):
        whose = owner[:-5] if isinstance(owner, str) and owner.endswith(".json") else owner
        return no("not_this_artifact", f"version {vid} is {whose!r}'s, not "
                  f"{name!r}'s: edits apply to a version of the artifact they build")
    if not isinstance(art, dict):
        # a slim version's seed holds the source and files the edits apply to (versions.slim), as checkout reads it
        from ..versions import seed_of
        art = seed_of(dd, desc)
    if not isinstance(art, dict):
        return no("version_unverified", f"version {vid} failed integrity "
                  "re-verification; send the whole source", http=409)
    # a files build's whole posted tree, as it was sent (lineinfo_split/posted_tree.py), never the
    # artifact's files, which hold only what the compile read
    from ..versions import posted_tree_of
    tree, source = posted_tree_of(dd, desc, art, kernel=name)
    multi = tree is not None
    files = art.get("files")
    if tree is None and isinstance(art.get("posted_tree"), dict):
        return no("posted_tree_missing", f"{vid} names the tree it was posted with, but this serve "
                  "no longer holds it whole: send files", http=409)
    if multi:
        texts, how = dict(tree["files"]), _EDITS_HOW_FILES
        if not filed and len(texts) > 1:
            return no("edits_multi_file", f"{vid} was built from {len(texts)} files: "
                      "name the file each edit applies to, {file, old, new} with "
                      "file one of detail.files (the rest are kept as posted), or "
                      "send files", detail={"files": sorted(texts)[:64]})
    elif isinstance(files, list) and len(files) > 1:
        return no("edits_multi_file", f"{vid} was built from several files before this serve "
                  "kept each version's posted tree, so its unread files are unknown: send "
                  "files once, and edits apply to the versions built from them")
    else:
        if filed:
            return no("edits_multi_file", f"edits name files, but {vid} was built "
                      "from one source: send {old, new} edits, without file")
        code, p = version_source_payload({"id": vid}, art)
        if code != 200:
            return no("source_required", f"version {vid} records no source text to "
                      "edit; send source", http=404)
        texts, how = {None: p["source"]}, _EDITS_HOW
    # a files build of one file takes {old, new} edits too
    only = tree["main"] if multi and len(texts) == 1 else None
    for i, e in enumerate(edits):
        old, rel = e["old"], e.get("file", only)
        if rel not in texts:
            return no("edit_file_unknown", f"edit {i}: {rel!r} is not one of the "
                      f"files {vid} was built from (detail.files)",
                      hint=how, detail={"edit": i, "files": list(texts)[:64]})
        text, where = texts[rel], f"{vid}'s " + (repr(rel) if multi else "text")
        at_file = {"file": rel} if multi else {}
        n = _match_count(text, old)
        if not n:
            first = next((ln for ln in old.splitlines() if ln.strip()), old)
            detail = {"edit": i, **at_file, "excerpt": old[:120],
                      "first_line_at": _match_lines(text, first, 5)}
            return no("edit_not_found", f"edit {i}: old is not in {where}"
                      + (f" after edits 0..{i - 1}" if i else "")
                      + " (exact match: whitespace and every line count); "
                      "first_line_at lists where its first line occurs",
                      hint=how, detail=detail)
        if n > 1:
            at = _match_lines(text, old)
            many = "at least " if n >= _MATCH_COUNT_CAP else ""
            return no("edit_ambiguous", f"edit {i}: old matches {many}{n} places "
                      f"in {where} (on lines {at}); add context so it matches once",
                      detail={"edit": i, **at_file, "matches": n, "lines": at})
        k = text.find(old)
        texts[rel] = text[:k] + e["new"] + text[k + len(old):]
    built = sum(len(t.encode()) for t in texts.values())
    if built > EDITS_MAX_BUILT:
        return no("edits_too_large", f"the edited text would be {built} bytes; "
                  f"the cap on a built source is {EDITS_MAX_BUILT} (as for a "
                  "sent one)")
    if multi:
        args["files"] = texts
        if args.get("main") is None:            # the request's own, else the base's
            args["main"] = tree["main"]
        if args.get("include_dirs") is None:
            args["include_dirs"] = list(tree["include_dirs"])
        if args.get("defines") is None:     # the base's, as the rebuild op sends them
            from .plan_build_defines import latest_layers
            from .rebuild_ops import recorded_defines
            toks = (source.get("build") or {}).get("defines")
            args["defines"] = recorded_defines(srv._op_config(), name, toks,
                                               latest_layers(srv._op_config(), name, toks))
    else:
        args["source"] = texts[None]
    edited = {"version_id": vid, "edits": len(edits), "bytes_sent": sent, "bytes_built": built}
    if multi:
        edited["files"] = sorted({e.get("file", only) for e in edits})
    if vid != cur:
        edited["not_current"] = cur
        edited["note"] = (f"edits applied to {vid}, which is not {name!r}'s "
                          f"current version ({cur})")
    return None, edited


def _project_artifact_refusal(srv, name):
    """A project target's artifact is built by its project: a build of it here (its own text by
    default, edits, source or files) would detach it into a file of its own, its provenance and
    trace labels off the project paths and the project's headers unresolved. Refused, with the
    project's own verbs; None for any other name."""
    from .project2_store import artifact_project_of
    from .validate import _sanitize_name, refuse
    if not isinstance(name, str) or not name:
        return None
    name = _sanitize_name(name)               # the name the build uses (_req_name)
    prov = artifact_project_of(srv._op_config(), name)
    if prov is None:
        return None
    pid, tid = prov
    return refuse(409, "request", "project_artifact",
                  f"{name!r} is the build of project {pid!r}'s target {tid!r}: propose_version "
                  "would rebuild it detached from the project, as one file named after the artifact",
                  hint=f'build it through the project: project_build {{id: "{pid}", target: "{tid}"}} '
                       'rebuilds it; add files: {"<path>": "<new text>"} to edit (merged into the '
                       f'project first; project_load {{id: "{pid}"}} reads its files)')


def _land_phased(handler, name, code, p: dict, args: Optional[dict] = None) -> Tuple[int, dict]:
    """A phased build's reply, landed: the upgrade's reply, with phase A's timings kept.

    A phased build's proof finishes and then waits for recompile_upgrade, which the web page sends
    on its own (``upgrade_auto``). An MCP caller is not the page and its default menu has no such
    tool, so its build never landed, and the next serve restart killed the parked worker (the reported case:
    eight builds of ATTN-KV's on 2026-11-09). So this tool sends the upgrade itself. A manual
    verify mode (``upgrade_auto`` false) is left parked, as its caller asked."""
    token = p.get("upgrade_token")
    # the name the op built under, which is "live" when the request named none
    name = p.get("name") if isinstance(p.get("name"), str) and p.get("name") else name
    if not (isinstance(token, str) and token and p.get("upgrade_auto") is not False
            and isinstance(name, str) and name):
        return code, p
    # the caller's own keys the upgrade reads go with it: its cancel id, so a cancel
    # still stops the build, and what it asked to have inline in the reply
    body = {k: args[k] for k in ("boundary", "lock_wait", "cancel_id", "req_id", "inline_artifact",
                                 "inline_slice", "panes_if_changed") if args and k in args}
    code2, up = _dispatch(handler, "recompile_upgrade", {**body, "name": name, "upgrade_token": token})
    if not isinstance(up, dict):
        return code2, up
    # phase A's timings and its early run's state or result, which only its reply carries
    for k in ("phase_a_stages", "early_run", "stored_runs"):
        if k in p and k not in up:
            up[k] = p[k]
    if up.get("ok") is not True and up.get("stage") != "upgrade_lost":
        # the upgrade did not take the token (a busy lane, a refused cancel): the build is still
        # parked, so the reply keeps its token and says how to land it
        up.setdefault("upgrade_token", token)
        up.setdefault("upgrade_pending", True)
        up.setdefault("next", f"the build of {name!r} compiled and is parked: send propose_version "
                              "again with the same source and no 'phased' to build and verify it in "
                              "one call")
        if up.get("code") == "serve_draining":
            # a release's drain refused only the landing: the build ran, so never "nothing was started"
            up["error"] = (f"The serve is restarting for a release, so the build of {name!r} compiled and is "
                           "parked but could not land.")
        from .lanes import WARM_UNAVAILABLE
        if up.get("code") == WARM_UNAVAILABLE:
            # the landing's worker could not be forked, but the build ran, so never "it did not run", nor the code
            # the personal front gives a build's count back for (people.py)
            up["code"] = "upgrade_not_landed"
            up["error"] = (f"The studio was too busy starting your workspace's tools to land the build of {name!r}, "
                           "so it compiled and is parked.")
            # an agent's words, not a page's, and fields that agree with next: the same phased call would compile
            # again, so it is no retry, and retry_after_s is the wait before next
            up["retry"] = False
            up["next"] = (f"after retry_after_s, send propose_version again with the same source and no 'phased' "
                          f"to build and verify {name!r} in one call")
            up.pop("hint", None)                # a run_result read's hint; a landing has its next instead
    return code2, up


def _tool_propose_version(handler, args: dict) -> Tuple[int, dict]:
    """The recompile op; without ``source`` and ``files`` the artifact's own source is built.

    A rebuild keeps what the artifact was built with: without ``arch`` and ``gpu_type`` it builds
    for the artifact's own arch, not the serve's default GPU (``arch_from``/``arch_changed`` say
    which), and its ``__sass__`` blocks are patched again.

    It deliberately does not write the working copy's launch-spec build record, so a working-copy
    ``defines`` reflects the last saved config (kernel_new); syncing it here raced the build lock
    (working-copy defines lag).
    """
    from ..occupancy import canon_arch
    args = dict(args)
    name = args.get("name")
    srv = handler.server
    refused = _project_artifact_refusal(srv, name)
    if refused is not None:
        return refused
    refused, edited = _edits_source(srv, args)
    if refused is not None:
        return refused
    # stored: the build is of a stored version's text (the one edits apply to, or its own)
    used, stored = None, edited is not None
    if args.get("source") is None and args.get("files") is None and isinstance(name, str) and name:
        src, used = _default_build_source(srv, name)
        stored = src is not None
        if src is not None:
            # the build refuses, writing nothing, where that would change the saved work; a
            # tree carries its version's own posted tree, which the request's main or include_dirs
            # may override
            from .. import posted_tree as _pt
            args["_settings_only"] = (
                {"posted_sha256": _pt.digest_sha(_pt.canonical(src["files"], src["main"],
                                                              src.get("include_dirs")))}
                if isinstance(src, dict) else True)
        if src is None:
            if used is not None:
                return used
        elif isinstance(src, dict):
            # a files build's own posted tree, with the request's main and include_dirs over its own
            args["files"] = src["files"]
            for key in ("main", "include_dirs"):
                if args.get(key) is None:
                    args[key] = src[key]
            if args.get("defines") is None:     # the version's, as the rebuild op sends them
                from .plan_build_defines import latest_layers
                from .rebuild_ops import recorded_defines
                args["defines"] = recorded_defines(srv._op_config(), name, src.get("defines"),
                                                   latest_layers(srv._op_config(), name, src.get("defines")))
        else:
            args["source"] = src
    if stored and args.get("verify") is None:
        # in the mode that version's build was asked for, as the rebuild op builds
        # (look_measure.kept_verify); none known, the serve's default
        from .look_measure import kept_verify
        mode = kept_verify(srv._op_config().data_dir, name, (edited or {}).get("version_id"))
        if mode is not None:
            args["verify"] = mode
    before =(_previous_tree(srv, name) if isinstance(args.get("files"), dict) else None)
    # sent text over a name that has a version replaces it as the current one: the reply says so
    prior = _current_version(srv, name) if used is None else None
    had = _artifact_arch(srv, name)
    if had is None and used is not None and used.get("artifact") != name:
        had = _artifact_arch(srv, used.get("artifact"))   # a _live twin's listing
    kept = None
    if had is not None and args.get("arch") is None and args.get("gpu_type") is None:
        args["arch"] = kept = had
    # a copy each time: the dispatcher pops its transport keys, and the retry and re-patch need them
    code, p = _dispatch(handler, "recompile", dict(args))
    if kept is not None and isinstance(p, dict) and p.get("ok") is False \
            and p.get("code") in _KEPT_ARCH_REFUSALS:
        args.pop("arch", None)
        kept = None
        code, p = _dispatch(handler, "recompile", dict(args))
    if not isinstance(p, dict):
        return code, p
    code, p = _land_phased(handler, name, code, p, args)
    extra = {}
    if edited is not None:
        extra["edited_from"] = edited
    if used is not None:
        extra["source_from"] = used
    dropped = sorted(before - set(args["files"])) if before else []
    if dropped:
        extra["files_dropped"] = dropped[:32]
        extra["files_note"] = FILES_NOTE
    built = p.get("arch") if p.get("ok") else None
    built = (canon_arch(built) or built) if isinstance(built, str) else None
    if kept is not None and built == kept:
        extra["arch_from"] = {
            "arch": kept,
            "why": f"no arch or gpu_type sent: kept the arch {name!r} was "
                   "built for, not the serve's default GPU; send arch or "
                   "gpu_type to build for another GPU"}
    elif had is not None and built is not None and built != had:
        how = ("this request's arch" if args.get("arch") is not None
               else "this request's gpu_type" if args.get("gpu_type") is not None
               else "the serve's compile-only arch"
               if getattr(srv, "compile_only_arch", None)
               else "the boundary's only GPU, which cannot load the old arch")
        extra["arch_changed"] = {
            "from": had, "to": built,
            "why": f"{name!r} was built for {had}; this build is for {built} "
                   f"(from {how})"}
    if prior is not None and p.get("ok") is True \
            and p.get("version_id") not in (None, prior["version_id"]):
        extra["replaced"] = prior
        extra["replaced_note"] = (
            f"{name!r} already had a version; this build replaced it as the "
            f"current one. The old one stays: get_version {{id: "
            f"{prior['version_id']!r}}}. Not yours? Build under a new name "
            "(kernel_new refuses a taken one)")
    if extra:
        p = _head_insert(p, extra)
    if p.get("ok") is True and isinstance(p.get("name"), str):
        # the name the build answered with (validated by the op), never the raw request string
        p = _with_arch_guide(_reapply_inline_sass(handler, args, p["name"], p))
    return code, p


def _with_arch_guide(p: dict) -> dict:
    """A built reply with the guide to read before optimizing for its GPU, when there is one: the
    moment an agent decides what to try. A refusal, such as __sass__ blocks that failed to patch,
    points only at its own fix."""
    if p.get("ok") is not True:
        return p
    from .mcp_help import arch_guide
    return {**p, **arch_guide(p.get("arch"))}


def brief_build_reply(p: dict) -> dict:
    """The compact answer to propose_version {detail: "brief"}.

    Version id, ok, registers, local memory, instruction count and opcodes line per kernel,
    inline-SASS block count and patch result, and the first note that matters; a failed build
    keeps its stage, code and error whole.
    """
    if not isinstance(p, dict):
        return p
    if p.get("upgrade_token") or p.get("pending"):
        return p            # a phased build's token and pending state are the reply
    out: dict = {"ok": p.get("ok")}
    for k in ("name", "version_id", "working", "arch", "guide", "stage", "code", "error", "next",
              "warning", "split_unproven", "split_differs", "storage_warning", "cluster_dims_warning",
              "hint"):
        if p.get(k) is not None:
            out[k] = p[k]
    if p.get("edited_from") is not None:
        out["edited_from"] = p["edited_from"]
    if p.get("source_from") is not None:
        out["source_from"] = p["source_from"]
    if p.get("ok") is False:
        for k in ("stderr", "reason", "detail"):
            if p.get(k):
                out[k] = p[k]
    ks = p.get("kernels")
    if isinstance(ks, list):
        out["registers"] = {
            str(k.get("function") or k.get("symbol")): k.get("registers")
            for k in ks if isinstance(k, dict) and k.get("registers") is not None}
        spills = {str(k.get("function") or k.get("symbol")): k["local_mem"]
                  for k in ks if isinstance(k, dict)
                  and isinstance(k.get("local_mem"), dict)}
        if spills:
            out["local_mem"] = spills
        # The static census, so "did my change make the LDG.E.128?" needs no nvdisasm | grep.
        for key in ("insns", "opcodes"):
            got = {str(k.get("function") or k.get("symbol")): k[key]
                   for k in ks if isinstance(k, dict) and k.get(key) is not None}
            if got:
                out[key] = got
        for key in ("census_note", "census_of"):
            if p.get(key):
                out[key] = p[key]
    isb = p.get("inline_sass")
    if isinstance(isb, dict) and isb.get("blocks") is not None:
        out["inline_sass_blocks"] = isb["blocks"]
    ip = p.get("inline_sass_patch")
    if isinstance(ip, dict):
        out["inline_sass_patch"] = {k: ip[k] for k in
                                    ("ok", "patch_id", "code", "error", "next",
                                     "schedule_verdict", "unverified_schedule")
                                    if ip.get(k) is not None}
    if p.get("math") is not None:
        out["math"] = p["math"]
    if p.get("compiler") is not None:
        out["compiler"] = p["compiler"]
    if p.get("nvcc_note"):
        # fast math, said in words: agents met an approximate divide without seeing the default
        out["nvcc_note"] = str(p["nvcc_note"])[:400]
    from .mcp_brief import build_notes
    notes, _boring = build_notes(p)
    if notes:
        out["note"] = notes[0][:400]
        if len(notes) > 1:
            out["more_notes"] = len(notes) - 1
    warns = [str(w)[:400] for w in p["warnings"]] if isinstance(p.get("warnings"), list) else []
    if len(warns) > 1:
        # every warning, not one behind a count
        out["warnings"] = warns
    out["brief"] = True
    return out


def _dispatch(handler, op_name: str, body: dict) -> Tuple[int, dict]:
    from .request_context import DispatchRequest
    return handler.server.dispatch(op_name, body, DispatchRequest.from_handler(handler))
