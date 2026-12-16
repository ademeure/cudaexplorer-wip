"""/api/ref_set and /api/ref_config: a kernel's comparison reference and its
acceptance predicate (docs/ACCEPTANCE.md). Both hermetic.

The reference is an alias in the kernel's ``aliases`` head (``ref:<name>`` ->
immutable version id), which vindex.json shows; pinning "current" freezes the
live artifact, so a rebuild cannot move it. Only a person's or an agent's ref_set
writes it: no build, install, reset or compare ever pins or clears it
(docs/COMPARISONS.md section 1). A pin may name the version's kernel
function a compare runs as the reference (``function``, kept in ``ref_function``
beside the pin), so another kernel's function of another name can be the
reference; without one the compare runs the same symbol. ``ref_config`` keeps the relaxation
a compare verdict may consume (default bit-identical) apart from the version
descriptor, since policy must not be welded to content identity, and stamps the
pin it was authored against. Both go through ``versions.aliases_head``.
"""
from __future__ import annotations

import contextlib
import time
from typing import Optional, Tuple

from ..acceptance import validate_predicate
from ..launch.base import RUN_DEFAULT_TOL
from ..names import twin_name
from ..versions import (alias_value, aliases_head, instance_of,
                        catalog_versions, ref_pin, ref_state, resolve_snapshot)
from .compare_ops import _resolve_artifact
from .ref_blocks_build import version_artifact
from .validate import _OpConfig, _ms, _req_name


def _ref_alias(name: str) -> str:
    return f"ref:{name}"


def _desc_summary(desc: dict) -> dict:
    return {
        "version_id": desc.get("id"), "label": desc.get("label"),
        "created_at": desc.get("created_at"),
        "arch": (desc.get("target") or {}).get("arch"),
        "kernel": (desc.get("target") or {}).get("kernel"),
        # the artifact it was built as, which a project target's kernel (its main file's stem) does not name
        "artifact": version_artifact(desc),
        "cubin": bool((desc.get("resources") or {}).get("cubin")),
        "lineage": (desc.get("lineage") or {}).get("kind"),
    }


def shown_alias(data_dir: str, alias: str) -> Optional[str]:
    """What the version view's ``aliases`` shows for ``alias`` (``versions.load_catalog``), from
    its own kernel's heads alone: the stored version reference, with an instance id shown as its
    content id while that exact instance is live. A head the view cannot read shows nothing, as
    the view skips it."""
    from .. import items
    from ..versions import alias_item_id, alias_version_id, content_id
    try:
        stored = alias_version_id(data_dir, alias)
        if stored is None:
            return None
        cid = content_id(stored)
        if cid is not None and cid != stored and alias_item_id(data_dir, alias) is not None:
            return cid
        return stored
    except items.ItemError as e:
        if e.code in ("bad_head", "head_unreadable"):
            return None
        raise


def ref_config_shown(data_dir: str, name: str) -> Optional[dict]:
    """What the version view's ``ref_config[name]`` holds (a dict, else None), from ``name``'s
    aliases head alone; a head the view cannot read shows nothing."""
    from .. import items
    from ..versions import ref_config_of
    try:
        return ref_config_of(data_dir, name)
    except items.ItemError as e:
        if e.code == "head_unreadable":
            return None
        raise


def _pin_target(cfg: _OpConfig, name: str, version: str):
    """``(descriptor, artifact)`` a ``ref_set`` version names for ``name``: an alias exactly, an
    instance id exactly, and a content id as ``name``'s own build, else its twin's, else the one
    build of those bytes there is (another kernel's copy is never taken for the caller's)."""
    for kernel in (name, twin_name(name)):
        desc, snap = resolve_snapshot(cfg.data_dir, version, kernel=kernel)
        if desc is not None:
            return desc, snap
    return resolve_snapshot(cfg.data_dir, version, kernel=None)


def patch_gate(cfg: _OpConfig, version: str, *, action: str) -> Optional[Tuple[int, dict]]:
    """The proof a patch version ``patch:<name>:p<n>`` needs before it is a reference: its background
    pipeline joined (its check may still run after the patch replied, and its version lands with it),
    then the verification gate on its live record (serve/patches.py:_verification_gate) or, once a
    rebuild has retired that record, on the version the alias names (frozen_version_gate). Both
    refuse bytes a check failed on or none passed. None when it passes, or when the alias names
    nothing to judge."""
    parts = version.split(":")
    if not (len(parts) == 3 and parts[1] and parts[2][:1] == "p"
            and parts[2][1:].isascii() and parts[2][1:].isdecimal()):
        return None
    pname, pid = parts[1], int(parts[2][1:])
    with contextlib.suppress(Exception):
        from ..inline_sass_bg import wait_patch_verification
        wait_patch_verification(pname, pid, data_dir=cfg.data_dir)
    from ..versions import alias_descriptor
    from .patches import _load_patches, _verification_gate, frozen_version_gate
    rec = (_load_patches(cfg.workdir, pname).get("patches") or {}).get(str(pid))
    if isinstance(rec, dict):
        return _verification_gate(cfg, pname, rec, pid, action=action)
    desc = alias_descriptor(cfg.data_dir, version)
    return frozen_version_gate(cfg, desc, action=action) if desc is not None else None


REF_SET_KEYS = frozenset({"name", "version", "clear", "function"})
REF_CONFIG_KEYS = frozenset({"name", "acceptance", "clear"})


def _op_ref_set(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Set or clear the artifact's diff reference (another version or artifact) for the SASS pane's diff-vs-ref mode.

    Every reply that reads the pin (a read, a pin, a clear, ``_stated``) also carries ``stated``, the reference twin
    the kernel's current build states (serve/ref_blocks_build.py:stated_twin) in the shape of ``ref``, whenever that
    twin is built, also when a person pinned that very version. Without such a twin there is no ``stated`` key. A
    clear always leaves nothing pinned. ``_stated: true`` (the page's ask) builds that twin without pinning it, and
    ``version: "stated"`` builds it when it is not built and pins it, by hand, as any other version."""
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    version = body.get("version")
    clear = body.get("clear", False)
    function = body.get("function")
    if function is not None and (version is None or not isinstance(function, str) or not function):
        return 400, {"ok": False, "stage": "request",
                     "error": "'function' names the pinned version's kernel function a compare runs as the "
                              "reference: a non-empty string, and only beside 'version'"}
    if body.get("_stated") is True:
        # the page asks for this source's reference (its chooser points at it, or "vs plain CUDA" shows it): build
        # it, pin nothing (serve/ref_blocks_build.py:build_stated)
        if clear or version is not None:
            return 400, {"ok": False, "stage": "request",
                         "error": "pass one of 'version', 'clear' and '_stated'"}
        from .ref_blocks_build import build_stated
        return build_stated(cfg, name)
    if not isinstance(clear, bool):
        return 400, {"ok": False, "stage": "request",
                     "error": "'clear' must be a boolean or absent"}
    if clear and version is not None:
        return 400, {"ok": False, "stage": "request",
                     "error": "pass 'version' or 'clear', not both"}
    if version == "stated":
        if function is not None:
            return 400, {"ok": False, "stage": "request",
                         "error": "'function' cannot be passed with version 'stated'"}
        from .ref_blocks_build import pin_stated
        return pin_stated(cfg, name)
    return _ref_set(cfg, name, body, t0)


def twin_stands(cfg: _OpConfig, twin: str, vid) -> bool:
    """Whether the twin ``twin`` opened as itself shows the version ``vid`` right now: its head is at ``vid`` with no
    patch on top, or ``vid`` is the snapshot of the patch on top of its stack, made over the head's own cubin. A
    request for the source's reference from any client can move the twin's head, so the page opens the twin
    itself only on this word, and ``vid`` in look mode otherwise (webui/refcompare.js:refOpenEntries)."""
    from .. import items
    from ..versions import alias_version_id, content_id, descriptor_of
    from .patches import _load_patches
    same = lambda a, b: isinstance(a, str) and (content_id(a) or a) == (content_id(b) or b)  # noqa: E731
    try:
        head = alias_version_id(cfg.data_dir, twin + ".json")
        if not isinstance(vid, str) or not head:
            return False
        pj = _load_patches(cfg.workdir, twin)
        stack = pj.get("stack") or []
        top = stack[-1] if isinstance(stack, list) and stack else 0
        if not top:
            return same(vid, head)
        rec = (pj.get("patches") or {}).get(str(top)) or {}
        desc = descriptor_of(cfg.data_dir, head, kernel=twin) or {}
        base = (desc.get("hashes") or {}).get("cubin_sha256")
        return bool(same(rec.get("version_id"), vid) and base and rec.get("base_cubin_sha256") == base)
    except (items.ItemError, OSError, ValueError):
        return False


def _with_stands(cfg: _OpConfig, name: str, summary: Optional[dict]) -> Optional[dict]:
    """``summary`` with ``stands`` (twin_stands) when it is a version of ``name``'s twin."""
    twin = twin_name(name)
    if isinstance(summary, dict) and not summary.get("missing") and summary.get("artifact") == twin:
        summary["stands"] = twin_stands(cfg, twin, summary.get("version_id"))
    return summary


def stated_summary(cfg: _OpConfig, name: str) -> Optional[dict]:
    """``stated`` in a ref_set reply: the stated twin as ``ref`` shows a version (_desc_summary), with its
    ``patch_id`` when the reference is the twin's patch, and ``stands`` (twin_stands), or None."""
    from .ref_blocks_build import stated_twin
    got = stated_twin(cfg, name)
    if got is None:
        return None
    rec, desc = got
    return _with_stands(cfg, name, {**_desc_summary(desc),
                                    **({"patch_id": rec["patch_id"]} if rec.get("patch_id") is not None else {})})


def _pin_function(cfg: _OpConfig, desc: dict, function: str):
    """``(symbol, None)``: the kernel entry of the version ``desc`` that ``function`` names, its mangled
    symbol (what the page sends) or else the demangled or qualified name of exactly one entry; or
    ``(None, refusal)`` naming the entries the version has."""
    from ..entries import entry_catalog
    from ..versions import resource_path
    path = resource_path(cfg.data_dir, desc, "cubin")
    no_cubin = (409, {"ok": False, "stage": "resolve", "code": "no_cubin",
                      "error": "the version's cubin cannot be read, so its kernel functions are unknown"})
    try:
        with open(path, "rb") as f:
            # the entries a compare can launch, as ref_signature.resolve reads them: no internal __lis_* helper
            entries = entry_catalog(f.read())
    except (OSError, TypeError, ValueError):        # unreadable, or no symbol table
        return None, no_cubin
    if any(e.get("symbol") == function for e in entries):
        return function, None
    for key in ("demangled", "qualified_name"):
        hits = [e for e in entries if e.get(key) == function]
        if len(hits) == 1:
            return hits[0]["symbol"], None
    names = sorted(str(e.get("demangled") or e.get("symbol")) for e in entries)
    return None, (404, {"ok": False, "stage": "resolve", "code": "unknown_function",
                        "error": f"the version has no kernel function {function!r} (or more than one by that "
                                 f"name); its functions: {', '.join(names[:20]) or 'none'}"})


def _ref_set(cfg: _OpConfig, name: str, body: dict, t0: float) -> Tuple[int, dict]:
    """_op_ref_set past its request checks: the pin, clear or read ``body`` asks for, and the reply. The
    pinned function (``ref_function``) changes with the pin: a pin without ``function`` or a clear drops it."""
    version = body.get("version")
    clear = body.get("clear", False)
    alias = _ref_alias(name)
    changed = False
    just_pinned = (None, None, None)
    if clear:
        with aliases_head(cfg.data_dir, name) as head:
            popped = head["aliases"].pop(alias, None)
            popped_fn = head["ref_function"].pop(name, None)
            changed = popped is not None or popped_fn is not None
    elif version is not None:
        if not isinstance(version, str) or not version:
            return 400, {"ok": False, "stage": "request",
                         "error": "'version' must be 'current', 'stated', or an "
                                  "immutable version id (v_…/patch:…)"}
        target = (name if version == "current"
                  else (version[len("current:"):]
                        if version.startswith("current:") and len(version) > len("current:")
                        else None))
        desc = snap = None
        resolved_via_patch = False
        if target is not None:
            from .patches import _load_patches
            from .run.gates import inline_sass_block_count, promoted_patch_id
            if inline_sass_block_count(cfg, target) > 0:
                top = promoted_patch_id(_load_patches(cfg.workdir, target))
                if top is not None:
                    patch_ver = f"patch:{target}:p{top}"
                    gate = patch_gate(cfg, patch_ver, action="pin as reference")
                    desc, snap = _pin_target(cfg, target, patch_ver)
                    if gate is not None:
                        return gate
                    resolved_via_patch = True
        if not resolved_via_patch and version == "current":
            got, err = _resolve_artifact(cfg, name, "reference")
            if err:
                return err
            desc, snap, _entry = got
        elif not resolved_via_patch:
            desc, snap = _pin_target(cfg, target or name, version)
            if version.startswith("patch:"):
                # A pin can land between a patch's optimistic reply and its
                # background pipeline: join it, re-resolve, and demand proof,
                # since compare runs dispatch the reference.
                gate = patch_gate(cfg, version, action="pin as reference")
                if desc is None:
                    desc, snap = _pin_target(cfg, name, version)
                if gate is not None:
                    return gate
            if desc is None:
                return 404, {"ok": False, "stage": "resolve", "code": "unknown_version",
                             "error": f"unknown version {version!r}"}
            if snap is None:
                from ..versions import is_slim, slim_error
                if is_slim(desc):
                    return 409, {"ok": False, "stage": "resolve", "code": "slim",
                                 "error": slim_error(desc)}
                # (desc, None) is an integrity failure: pinning unverifiable bytes would be fail-open
                return 409, {"ok": False, "stage": "resolve",
                             "error": f"version {version!r} failed immutable-"
                                      "snapshot validation (schema/id/hash "
                                      "mismatch) — refusing to pin "
                                      "unverifiable bytes"}
        if resolved_via_patch:
            if desc is None:
                return 404, {"ok": False, "stage": "resolve", "code": "unknown_version",
                             "error": f"unknown version {version!r}"}
            if snap is None:
                from ..versions import is_slim, slim_error
                if is_slim(desc):
                    return 409, {"ok": False, "stage": "resolve", "code": "slim",
                                 "error": slim_error(desc)}
                return 409, {"ok": False, "stage": "resolve",
                             "error": f"version {version!r} failed immutable-"
                                      "snapshot validation (schema/id/hash "
                                      "mismatch) — refusing to pin "
                                      "unverifiable bytes"}
        symbol = None
        if body.get("function") is not None:
            symbol, err = _pin_function(cfg, desc, body["function"])
            if err is not None:
                return err
        from .. import items
        # the pin names exactly the instance it was resolved to, so another kernel's version reads
        # as unavailable once that kernel is gone, never as a copy of its bytes (versions lane)
        try:
            # alias_value takes the write lock too, so it runs inside aliases_head's, never before it
            with aliases_head(cfg.data_dir, name) as head:
                vid = alias_value(cfg.data_dir, alias, instance_of(desc) or desc.get("id"))
                old_vid = head["aliases"].get(alias)
                old_fn = head["ref_function"].get(name)
                head["aliases"][alias] = vid
                if symbol:
                    head["ref_function"][name] = symbol
                else:
                    head["ref_function"].pop(name, None)
                changed = old_vid != vid or old_fn != symbol
        except items.ItemError as e:
            # the version went (a delete or retention) between its read and the pin
            return 409, {"ok": False, "stage": "request", "code": e.code, "error": str(e),
                         "hint": "nothing was pinned; pin a version that is still here",
                         "elapsed_ms": _ms(t0)}
        just_pinned = (vid, desc, snap)

    ref_vid = shown_alias(cfg.data_dir, alias)
    ref = None
    if ref_vid:
        descriptors = catalog_versions(cfg.data_dir, vids=(ref_vid,))
        desc = next((v for v in descriptors if v.get('id') == ref_vid), None)
        ref = _desc_summary(desc) if desc else {"version_id": ref_vid,
                                                "missing": True}
        # whether the pin can run on a compare's side 0, from the exact instance the pin stores
        # (serve/ref_stamp.py; the view shows a live instance id as its content id); the version
        # just pinned is already read
        from .ref_stamp import read_stamp
        exact, _rc, function = ref_pin(cfg.data_dir, name)
        if function:
            ref["function"] = function           # the pinned version's function a compare runs, by its symbol
        exact = exact or ref_vid
        # a content id names its own kernel's instance: a twin pin's is the twin's, not name's
        from ..versions import artifact_of
        st = read_stamp(cfg.data_dir, exact, *(just_pinned[1:] if just_pinned[0] == exact
                                               else ()),
                        kernel=(artifact_of(desc) if desc else None) or name)
        if st is not None and st["runnable"] is not None:
            ref["runnable"] = st["runnable"]
            if not st["runnable"]:
                ref["runnable_why"] = st.get("why")
    # advisory (stale after a rebuild); execute and compare freeze for real
    cur = shown_alias(cfg.data_dir, name + '.json')
    ref = _with_stands(cfg, name, ref)
    stated = stated_summary(cfg, name)
    return 200, {
        "ok": True, "stage": "done", "name": name,
        "ref": ref, "changed": changed,
        # advisory, for the UI's "reference is the current version" hint
        "current_version_id": cur,
        "differs": (None if not (ref and cur)
                    else ref.get("version_id") != cur),
        **({"stated": stated} if stated else {}),
        "elapsed_ms": _ms(t0),
    }


def _op_ref_config(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Read, author or clear one kernel's acceptance predicate.

    Hermetic: one locked read-modify-write of the kernel's aliases head."""
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    pred = body.get("acceptance")
    clear = body.get("clear", False)
    if not isinstance(clear, bool):
        return 400, {"ok": False, "stage": "request",
                     "error": "'clear' must be a boolean or absent"}
    if clear and pred is not None:
        return 400, {"ok": False, "stage": "request",
                     "error": "pass 'acceptance' or 'clear', not both"}

    alias = _ref_alias(name)
    changed = False
    if clear:
        with aliases_head(cfg.data_dir, name) as head:
            changed = head["ref_config"].pop(name, None) is not None
    elif pred is not None:
        errors = validate_predicate(pred)
        if errors:
            # store nothing on refusal: an ignored key is a tolerance the author believes enforced
            return 400, {"ok": False, "stage": "invalid", "errors": errors}
        with aliases_head(cfg.data_dir, name) as head:
            # the pin is read inside the lock, so a concurrent ref_set cannot
            # leave the predicate recorded against a pin that never held
            authored = head["aliases"].get(alias)
            # a store always changes: re-authoring re-stamps set_at and the pin
            changed = True
            head["ref_config"][name] = {
                "acceptance": pred,
                "authored_for_version_id": authored,
                "set_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

    # this kernel's aliases head alone, read as the version view shows it
    stored = ref_config_shown(cfg.data_dir, name)
    cur_ref = shown_alias(cfg.data_dir, alias)
    authored = stored.get("authored_for_version_id") if stored else None
    # the pin as stored now against the pin stored when the predicate was authored: exact with exact
    pin_now, _rc = ref_state(cfg.data_dir, name)
    return 200, {
        "ok": True, "stage": "done", "name": name,
        "ref_config": stored, "changed": changed,
        "current_ref_version_id": cur_ref,
        # with no predicate, what a compare judges by (compare_outputs), for a panel with no compare to quote yet
        "tolerance_rule": (f"each output's tolerance from the plan, else atol {RUN_DEFAULT_TOL:g}, "
                           f"rtol {RUN_DEFAULT_TOL:g}"),
        # null without a predicate or pin, true with no pin, else the pin comparison
        "stale": (None if stored is None or not cur_ref
                  else True if not authored else authored != pin_now),
        "elapsed_ms": _ms(t0),
    }
