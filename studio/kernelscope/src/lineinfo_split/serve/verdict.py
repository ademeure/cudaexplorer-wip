"""A version's source, cubin and plan, and the verdict on cubin bytes: one resolution shared
by /api/version/<id>/* and the MCP get_version tool, so both refuse in the same words."""
from __future__ import annotations

import hashlib
import os
import sys
from typing import Optional, Tuple

from .validate import _OpConfig

#: the header on every reply of cubin bytes, including the served version's warning
#: (kerneltools.sassedit verdict_header: ``verified | below_contract | unverified; sha256=...``)
VERDICT_HEADER = "X-KernelScope-Verdict"
#: the verdict keys a reply carries (the full record stays in cubin_verdict)
VERDICT_BRIEF = ("state", "line", "header", "sha256", "why", "next")


def version_source_payload(desc: dict, art: dict) -> Tuple[int, dict]:
    """A version's recorded source as ``(code, payload)``."""
    src = art.get("orig_source")
    if not (isinstance(src, str) and src):
        files = art.get("files") or []
        src = (files[0].get("orig_source") if files and isinstance(files[0], dict) else None)
    if not (isinstance(src, str) and src):
        return 404, {"ok": False, "stage": "request",
                     "error": f"version {desc.get('id')} records no source "
                              "text (its artifact carries no orig_source)"}
    return 200, {"ok": True, "source": src}


def version_cubin_payload(data_dir: str, desc: dict, *, workdir=None) -> Tuple[int, dict]:
    """A version's stored cubin bytes, confined to the data dir, with their verdict."""
    from ..versions import resource_path
    base = os.path.realpath(data_dir)
    path = resource_path(data_dir, desc, "cubin")
    if path is None or os.path.commonpath((base, path)) != base:
        return 404, {"ok": False, "stage": "request",
                     "error": f"version {desc.get('id')} records no cubin"}
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        return 500, {"ok": False, "stage": "io", "error": f"cubin unreadable: {e}"}
    if workdir:
        verdict = data_cubin_verdict(data_dir, path, data, workdir=workdir, desc=desc)
    else:
        verdict = _version_verdict(desc, data)
    if verdict is None:
        return 409, {"ok": False, "stage": "integrity",
                     "error": f"version {desc.get('id')} cubin changed during download"}
    return 200, {"ok": True, "cubin": data, "verdict": verdict}


def schedule_warning(record, *, brief=False) -> dict:
    """The schedule marker on a patch record or a frozen version's lineage, when present."""
    uv = record.get("unverified_schedule") if isinstance(record, dict) else None
    if brief and isinstance(uv, dict):
        # Run rows and comparisons keep the warning. The publication owns its dependency list.
        from ..inline_sass.result import marker_kinds
        short = {k: uv[k] for k in ("kind", "sites", "reason", "line", "guaranteed",
                                    "law_digest", "deps_count") if k in uv}
        short["kinds"] = marker_kinds(uv)
        short["state"] = "below_contract" if "below_contract" in short["kinds"] else "unverified"
        # A frozen reference is stamped from this brief. Keep the marker even without its pairs.
        if isinstance(uv.get("also"), dict):
            short["also"] = {"kind": uv["also"].get("kind")}
        if "pairs" in uv:
            short["law_digest"] = uv.get("law_digest")
        if isinstance(uv.get("deps"), list):
            short["deps_count"] = len(uv["deps"])
        uv = short
    return {"unverified_schedule": uv} if uv is not None else {}


def _version_verdict(desc: dict, data: bytes) -> Optional[dict]:
    """Bind a version's warning to the bytes actually read, even after the snapshot check."""
    verdict = cubin_verdict(data, **schedule_warning(desc.get("lineage")))
    sha = (desc.get("hashes") or {}).get("cubin_sha256")
    return verdict if not sha or sha == verdict["sha256"] else None


def plain_unverified_line(line) -> bool:
    """The store's line for bytes its lookup gave no reason about: ``unverified``, or since the line
    carries explain()'s reason, ``unverified, because ...`` (kerneltools verdict.BECAUSE). A store's own
    reason (a record under other tools, a full or unreadable store) and the fallbacks for a store that
    fails come in parentheses, and kinds after a colon. The page mirrors this (outputpane_insass.js)."""
    return line in (None, "unverified") or str(line).startswith("unverified, because ")


#: describe()'s line for bytes verified under other tools or settings than the ones running now
OTHER_TOOLS_LINE = "unverified (verified under other tools or settings)"


def _missing(verdict):
    """Only an empty verdict store permits another record to turn unverified into verified: a lookup
    (every record key present, which the fallbacks for a store that fails lack) that found no record,
    no kinds and no verified record under other tools. A full store holds nothing about the bytes
    either. The line's reason is never read."""
    return (verdict["state"] == "unverified" and "written" in verdict
            and verdict.get("line") != OTHER_TOOLS_LINE
            and not any(verdict.get(k) for k in ("kinds", "error", "record", "written", "audit")))


def data_cubin_verdict(data_dir: str, target: str, data: bytes, *, workdir=None, desc=None) -> Optional[dict]:
    """For /data, use only the live publication the resolved file belongs to. A replaced
    publication must not borrow its successor's lineage or fall back to a verified download."""
    from .. import items, versions
    parent, filename = os.path.split(target)
    if filename != versions.CUBIN_FILE or os.path.dirname(parent) != os.path.realpath(
            os.path.join(items.root(data_dir), versions.KIND)):
        return cubin_verdict(data) if desc is None else _version_verdict(desc, data)
    iid = os.path.basename(parent).partition("@")[0]
    found = items.locate(data_dir, versions.KIND, iid)
    if found is None or os.path.realpath(found[0]) != parent:
        return None
    # A download can run outside the worker that checked the bytes. The live
    # publication owns the saved verdict. Neither the URL nor a display label
    # identifies its kernel. Leave a warning from either store in force.
    from .. import product_cache
    kernel = found[1].get("kernel")
    meta = found[1]["meta"] if desc is None else desc
    prior = _version_verdict(meta, data)
    if not workdir or not isinstance(kernel, str) or prior is None or prior["state"] == "below_contract":
        return prior
    directory = product_cache.owner_directory(workdir, kernel)
    if directory is None or not os.path.isdir(directory):
        return prior
    with product_cache.scope(data_dir, workdir, kernel):
        local = _version_verdict(meta, data)
    if local is None or local["state"] == "below_contract" or _missing(prior):
        return local
    if prior["state"] == "verified" and not _missing(local):
        return local
    return prior


def cubin_verdict(data: bytes, *, unverified_schedule=None) -> dict:
    """The verdict of cubin bytes (kerneltools.sassedit cubin_verdict):
    ``state`` verified | below_contract | unverified, ``line``, ``header``
    and the full record. A schedule warning holds even without kerneltools. One that
    is not verified also says ``why`` and ``next`` in plain words
    (kerneltools.sassedit verdict_explain: the reason apply-project gave for
    these bytes, the GPU check, the way to a verified verdict)."""
    # The same bytes may have a separate verified record outside the build's scope.
    # A marker can only lower that verdict. Keep the store's evidence behind it.
    marker = []
    if unverified_schedule is not None:
        from ..inline_sass.result import marker_kinds
        marker = marker_kinds(unverified_schedule)
    state = "below_contract" if "below_contract" in marker else "unverified"
    line = "unverified: below_contract" if state == "below_contract" else "unverified"
    try:
        import kerneltools.sassedit as se
    except ImportError:
        sha = hashlib.sha256(data).hexdigest()
        return {"state": state, "sha256": sha, "guaranteed": False,
                "line": line + " (no kerneltools here: no verdict store)",
                "header": f"{state}; sha256={sha}; why=no kerneltools here: no verdict store",
                "why": "kerneltools is not installed here, so there is no verdict store "
                       "to say whether these bytes are verified",
                "next": ("Inspect the instructions and controls. Install kerneltools beside CUDA "
                         "Explorer and rebuild without raw words or force to check the schedule."
                         if {"forced", "raw_words", "sched_forced"}.intersection(marker) else
                         "Run it on a GPU and compare its outputs with the original's (run with "
                         "compare: true), or install kerneltools beside CUDA Explorer for a verdict.")}
    from rsi_core.idwalk import Unusable     # kerneltools imports rsi_core, so it is here too
    try:
        v = se.cubin_verdict(data)
        if unverified_schedule is not None:
            kinds = list(dict.fromkeys([*v["kinds"], *marker]))
            if v["state"] == "below_contract":
                state = "below_contract"
            v = dict(v, state=state, kinds=kinds, guaranteed=False, verified=None)
            if "below_contract" in marker:
                sites, law = unverified_schedule.get("sites"), unverified_schedule.get("law_digest")
                if isinstance(sites, int) and sites > (v.get("sites") or 0):
                    v["sites"] = sites
                if isinstance(law, str) and not v.get("law_digest"):
                    v["law_digest"] = law
        out = dict(v, line=se.verdict_line(v), header=se.verdict_header(v))
        out.update(se.verdict_explain(v) or {})
        return out
    except (OSError, ValueError, Unusable) as e:
        # a store that fails reads unverified, and so does a libidwalk that cannot walk the
        # verifier's trees, its text naming the fix (in the header too, escaped as headers are)
        sha = hashlib.sha256(data).hexdigest()
        if isinstance(e, Unusable):
            _log_once(str(e))
        return {"state": state, "sha256": sha, "guaranteed": False,
                "line": line + " (verdict store: %s)" % e,
                "header": se.verdict_header({"state": state, "sha256": sha, "why": "verdict store: %s" % e}),
                **se.verdict_explain({"state": "unverified", "kinds": marker},
                                     why="the verdict store could not be read: %s" % e)}


_LOGGED_MAX = 8
_LOGGED: set = set()       # the libidwalk texts said so far, at most _LOGGED_MAX


def _log_once(text: str) -> None:
    """Say on the server log, once per text, that a verdict read unverified because libidwalk is
    missing or stale (its text names `make idwalk-native`). Never raises: the reply stands."""
    if text in _LOGGED or len(_LOGGED) >= _LOGGED_MAX:
        return
    _LOGGED.add(text)
    try:
        print("[verdict] read as unverified: %s" % text, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def verdict_brief(data: bytes, *, unverified_schedule=None) -> dict:
    """:func:`cubin_verdict` cut to :data:`VERDICT_BRIEF`."""
    v = cubin_verdict(data, unverified_schedule=unverified_schedule)
    return {k: v[k] for k in VERDICT_BRIEF if k in v}


def version_plan_payload(cfg: _OpConfig, desc: dict) -> Tuple[int, dict]:
    """The current plan of a version's subject.  The plan store is mutable and keyed by
    (artifact, function), not by version, and the payload says so."""
    from .plan_files import plan_format_of, plan_paths, subject_of
    target = desc.get("target") or {}
    name = desc.get("label") or target.get("kernel")
    fn = target.get("kernel") or next(iter(target.get("functions") or []), None)
    if not name or not fn:
        return 404, {
            "ok": False, "stage": "request", "error": f"version {desc.get('id')} names no kernel; "
                     "no plan can be resolved for it"}
    sub, err = subject_of(cfg, {"name": name, "function": fn})
    if not isinstance(sub, dict):
        if not (isinstance(err, tuple) and len(err) == 2):
            err = (404, {"ok": False, "stage": "request", "error": f"no plan subject for {name!r}"})
        return err
    fmt = plan_format_of(sub)
    if fmt is None:
        return 404, {
            "ok": False, "stage": "request", "error": f"no plan file exists for {name!r} "
                     f"({sub.get('function')!r})"}
    try:
        with open(plan_paths(sub, fmt)[0]) as f:
            text = f.read()
    except OSError as e:
        return 500, {"ok": False, "stage": "io", "error": f"plan unreadable: {e}"}
    return 200, {"ok": True, "version_id": desc.get("id"),
                 "name": name, "function": sub.get("function"), "format": fmt, "plan": text,
                 "version_pinned": False, "note": "current plan for this version's "
                         "subject, not a snapshot pinned at version creation — the plan store "
                         "is mutable and not version-keyed"}
