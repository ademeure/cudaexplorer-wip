"""POST /api/inline_sass_ref (docs/INLINE_SASS.md §14): build the plain-CUDA `else` twin of an
artifact's ``__sass__`` blocks as ``<name>__ref`` through the ordinary recompile pipeline, and record it
as the reference the kernel's current build states, which a compare names with ``ref: "stated"``. It never
pins: ``ref:<name>`` is only ever what a person or an agent pinned (serve/ref_ops.py).

A block without an ``else`` clause refuses (REFUSED_REF); a failed or unversioned build records nothing.
"""
from __future__ import annotations

import contextlib
import json
import time
from typing import Optional, Tuple

from . import buildmemo, look_measure, recompile
from .import_ops import imported_refusal
from ..names import TWIN_SUFFIX, is_twin, twin_name
from .validate import _OpConfig, _ms, _req_name, unknown_keys

Reply = Tuple[int, dict]

_REF_VOCAB = frozenset({"name", "inspect"})


def _op_inline_sass_ref(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Build the plain-CUDA `else` twin of the artifact's __sass__ blocks as <name>__ref and record it as the
    reference the current build states; it pins nothing and runs nothing. `inspect: true` reports eligibility
    only."""
    t0 = time.monotonic()
    name, err = _ref_request(body)
    if err is not None:
        return err
    from ..versions import alias_version_id
    # the build this twin is of, read before its artifact: when another build commits while the twin compiles,
    # the twin is that older build's, so it is not recorded as the kernel's stated reference
    built = alias_version_id(cfg.data_dir, f"{name}.json")
    build_context = None
    if built and not body.get("inspect"):
        art, build_context, err = _frozen_build(cfg, name, built)
    else:
        # Inspection needs only the artifact. A legacy artifact without a version cannot seed a stated record.
        art, err = _artifact_record(cfg, name)
    if err is not None:
        return err
    if art.get("origin") == "import":
        return imported_refusal(name, art.get("import") or {},
                                "the inline-SASS reference twin (it "
                                "recompiles the CUDA source's else-clauses)")
    sources, main_label, err = _ref_sources(art, name)
    if err is not None:
        return err
    err = _ref_blocks_refusal(sources, name)
    if err is not None:
        return err
    twins, eligibility, err = _twins(sources, name)
    if err is not None:
        return err
    ref_name = twin_name(name)
    if body.get("inspect", False):
        return 200, {"ok": True, "stage": "inspect", "name": name,
                     "ref_name": ref_name,
                     "eligibility": eligibility, "elapsed_ms": _ms(t0)}
    # one build of the twin at a time, under the twin's own lock as ref_blocks_build._twin builds it, from the
    # record write to the stated record: a reset's build and a page's ref_set {_stated: true} would otherwise write
    # each other's build record before the other's compile reads it
    from .ref_blocks_build import _pin_lock
    with _pin_lock(cfg, name):
        return _build_twin(cfg, art, name, twins, main_label, eligibility, t0,
                           build_context=build_context, built=built)


def _ref_request(body: dict) -> Tuple[Optional[str], Optional[Reply]]:
    err = unknown_keys(body, _REF_VOCAB, "inline_sass_ref")
    if err is not None:
        return None, err
    name, err = _req_name(body)
    if err is not None:
        return None, err
    if not isinstance(body.get("inspect", False), bool):
        return None, (400, {"ok": False, "stage": "request",
                            "error": "'inspect' must be a boolean or absent"})
    if is_twin(name):
        return None, (400, {"ok": False, "stage": "request", "name": name,
                            "error": f"{name!r} is itself a reference build (*{TWIN_SUFFIX}) — build "
                                     "references from the kernel it was derived from"})
    return name, None


def _frozen_build(cfg: _OpConfig, name: str, built: Optional[str]):
    """Read both source and settings from one immutable version, even if the kernel goes A -> B -> A."""
    from ..versions import resolve_snapshot
    from .validate import refuse
    desc, art = resolve_snapshot(cfg.data_dir, built, require_cubin=False, kernel=name)
    if art is None:
        return None, None, refuse(409, "ref_source", "source_required",
                                  "The current build's source snapshot is unavailable. Rebuild the kernel first.")
    build_context = desc.get("build", {})
    if not isinstance(build_context, dict):
        return None, None, refuse(409, "ref_source", "source_required",
                                  "The current build's settings are unreadable. Rebuild the kernel first.")
    return art, build_context, None


def _artifact_record(cfg: _OpConfig, name: str):
    """``(art, None)`` or ``(None, (code, payload))``."""
    from .. import versions
    try:
        art = versions.read_artifact(cfg.data_dir, name)
    except FileNotFoundError:
        return None, (404, {
            "ok": False, "stage": "request", "code": "unknown_artifact", "name": name,
            "error": f"no artifact named {name!r} — build it first (POST /api/recompile)"})
    except (OSError, ValueError) as e:
        return None, (500, {
            "ok": False, "stage": "request", "name": name,
            "error": f"artifact {name!r} is unreadable ({type(e).__name__}: {e})"})
    if not isinstance(art, dict):
        return None, (500, {"ok": False, "stage": "request", "name": name,
                            "error": f"artifact {name!r} is not an object"})
    return art, None


def _no_source(name: str, why: str) -> Reply:
    return 200, {"ok": False, "stage": "ref", "name": name, "code": "no_source",
                 "error": f"artifact {name!r} {why} — rebuild it (POST /api/recompile)"}


def _ref_sources(art: dict, name: str):
    """``({label: text}, main_label, None)`` or ``(None, None, (code, payload))``.

    A single-file artifact keeps its text at top level; multi-file rows carry ``orig_source``.
    """
    files = art.get("files") or []
    if not files:
        src = art.get("orig_source")
        if not isinstance(src, str) or not src:
            return None, None, _no_source(name, "carries no source text")
        return {f"{name}.cu": src}, f"{name}.cu", None
    out = {}
    main_label = None
    for i, row in enumerate(files):
        if not isinstance(row, dict):
            continue
        label = str(row.get("path") or "")
        if not label:
            return None, None, _no_source(name, f"file row {i} has no path")
        text = art.get("orig_source") if i == 0 else row.get("orig_source")
        if not isinstance(text, str):
            return None, None, _no_source(name, f"carries no source text for {label!r}")
        out[label] = text
        if i == 0:
            main_label = label
    if not out or main_label is None:
        return None, None, _no_source(name, "has no usable file rows")
    return out, main_label, None


def _ref_blocks_refusal(sources: dict, name: str) -> Optional[Reply]:
    """A source with ``__ref__`` blocks states its reference itself: their first branches are the twin, which a
    compare naming this source's reference builds (serve/ref_blocks_build.py), so this op has nothing to build."""
    from ..inline_sass import ref_blocks
    from ..inline_sass.errors import InlineSassError
    for label, text in sources.items():
        if ref_blocks.TOKEN not in text:
            continue
        try:
            n = len(ref_blocks.blocks(text.encode("utf-8"), file_label=label))
        except InlineSassError:
            n = 1                       # the build refuses those blocks first; so does this
        if n:
            return 200, {"ok": False, "stage": "ref", "name": name, "code": "ref_blocks",
                         "error": f"{name!r} has __ref__ blocks, which state its reference: their first "
                                  f"branches build as {twin_name(name)!r} when a compare names it, so there "
                                  "is nothing to build here",
                         "hint": "run {compare: true, ref: \"stated\"} compares against it"}
    return None


def _twins(sources: dict, name: str):
    """Each file's reference twin -> ``(twins, eligibility, None)`` or ``(None, None, refusal)``.

    A block-free file is trivially eligible; the driver's refusals are forwarded verbatim.
    """
    # lazy: the engine package is heavy and loads only when a twin is asked for
    from ..inline_sass import driver
    from ..inline_sass.errors import InlineSassError
    twins, kernels, whys = {}, {}, []
    total_blocks = with_ref = 0
    for label, text in sources.items():
        try:
            rep = driver.reference_twin(text, file_label=label)
        except InlineSassError as e:
            return None, None, (200, {"ok": False, "stage": "ref", "name": name,
                                      "code": getattr(e, "code", "syntax"),
                                      "error": str(e)})
        total_blocks += len(rep["blocks"])
        with_ref += sum(bool(b["has_ref"]) for b in rep["blocks"])
        for kname, krow in rep["kernels"].items():
            kernels[kname] = dict(krow, file=label)
        if rep["eligible"]:
            twin = rep["reference"] if rep["reference"] is not None else text
            if isinstance(twin, (bytes, bytearray)):
                twin = twin.decode("utf-8")     # the rewriter works on bytes; recompile posts text
            twins[label] = twin
        elif rep["why"]:
            whys.append(f"{label}: {rep['why']}")
    eligibility = {"eligible": not whys and total_blocks > 0,
                   "blocks": total_blocks, "with_ref": with_ref,
                   "kernels": kernels}
    if total_blocks == 0:
        return None, None, (200, {
            "ok": False, "stage": "ref", "name": name,
            "code": "no_blocks", "eligibility": eligibility,
            "error": f"artifact {name!r} has no __sass__ blocks — it is already reference-pure; pin a "
                     "version with ref_set instead",
            "hint": f"ref_set {{name: {json.dumps(name)}, version: "
                    "\"current\"} pins it (HTTP: POST /api/ref_set)"})
    if whys:
        return None, None, (200, {"ok": False, "stage": "ref", "name": name,
                                  "code": "REFUSED_REF", "eligibility": eligibility,
                                  "error": "; ".join(whys)})
    return twins, eligibility, None


def _build_twin(cfg: _OpConfig, art: dict, name: str, twins: dict, main_label: str,
                eligibility: dict, t0: float, before_record=None, *,
                build_context=None, built: Optional[str] = None) -> Reply:
    """Build ``twins`` as ``<name>__ref`` the way ``art`` was built. ``built``: the kernel version ``art`` is
    (inline_sass_ref), which the record holds to. ``before_record(cfg, ref_name, build reply)`` -> ``(version, None)``
    or ``(None, refusal)`` picks another version of the twin than its build (serve/ref_blocks_build.py: its patch)
    and leaves the record to its caller (serve/ref_blocks_build.py:_twin_locked). ``build_context`` is the immutable
    source version's build block, whose source kernel can rebuild concurrently."""
    ref_name = twin_name(name)
    # The twin compiles as its kernel did: a fast-math twin of a precise kernel makes every
    # compared value differ by the math, not by the SASS; a tree resolves its includes through
    # the dirs it was built with; defines go as defines (the flag policy refuses a raw -D).
    rec = buildmemo.recorded_build(cfg.data_dir, name) if build_context is None else build_context
    build_body = {"name": ref_name, **({"source": twins[main_label]} if len(twins) == 1
                                       else {"files": dict(twins), "main": main_label,
                                             "include_dirs": buildmemo.tree_include_dirs(rec)})}
    if isinstance(rec.get("memo_key"), str):
        build_body["_ref_origin"] = {"name": name, "memo_key": rec["memo_key"]}
    arch = art.get("arch")
    if isinstance(arch, str) and arch:
        build_body["arch"] = arch
    flags = art.get("nvcc_flags")
    flags_ok = isinstance(flags, list) and all(isinstance(f, str) for f in flags)
    stripped, defines = buildmemo.defines_of(rec, flags if flags_ok else None)
    if flags_ok:
        build_body["nvcc_flags"] = stripped
    if defines or rec:
        # what the kernel compiled with, none included: the build record the twin inherits may name others
        build_body["defines"] = defines or {}
    for key in ("lineinfo_mode", "lineinfo_files"):
        if art.get(key):
            build_body[key] = art[key]
    # the twin builds in its kernel's mode, never the serve's default: a verbatim kernel's twin is
    # verbatim too, so both have one part per statement and nothing finer runs for the twin
    # (look_measure.verify_of)
    build_body["verify"] = look_measure.verify_of(art)
    # the twin splits as its kernel did, so its parts (what a value trace of it joins) line up;
    # a focus names files of a tree, which a one-source twin does not post. A version from before
    # the record sends none: today's project document may not be what built it.
    split = buildmemo.recorded_split(rec)
    if split and split.get("files") and ("files" not in build_body
                                         or any(f not in twins for f in split["files"])):
        split.pop("files")
    if split:
        build_body["split"] = split
    # the kernel's build record (its compiler and unroll choice among them) is the twin's too
    from . import launch_spec
    if build_context is None:
        # the kernel's record as it stands, none when it has none: a record left on the twin is no build's. A
        # corrupt one refuses, as the kernel's own build does (recompile_prepare._stored_build), rather than build
        # the twin with the defaults and compare a compiler or unroll choice instead of the SASS
        try:
            seed = json.loads(json.dumps(launch_spec.build_view(launch_spec.load_store(cfg.workdir, name)) or {}))
        except ValueError as e:
            return 500, {"ok": False, "stage": "launch-spec-store", "name": name,
                         "error": f"{name!r}'s build settings cannot be read, so its reference is not built: {e} — "
                                  "POST /api/launch_spec {'clear': true} to reset them, then build again"}
    else:
        # Explicit flags/defines/split above come from this version. The remaining compiler and
        # unroll choices must also come from it, never today's mutable source launch record.
        seed = {}
        compiler = (rec.get("compiler") or {}).get("choice")
        if compiler is not None:
            seed["compiler"] = compiler
        release = (rec.get("compiler") or {}).get("cuda")     # named only off the pinned release
        if release is not None:
            seed["cuda"] = release
        unroll = (art.get("unroll1") or {}).get("mode")
        if unroll is not None:
            seed["unroll"] = unroll
        # and its flags and defines, so a later read of the twin's record (source_preprocessed) expands
        # the source the way the twin was compiled
        if isinstance(build_body.get("nvcc_flags"), list):
            edit = launch_spec.build_edit_for_flags(build_body["nvcc_flags"])
            if edit is not None:
                seed.update({k: v for k, v in edit.items() if v is not None})
        frag = launch_spec.build_edit_for_defines(
            [t for t in (rec.get("defines") or []) if isinstance(t, str)])
        if frag is not None:
            seed.update(frag)
    with launch_spec.locked_record(cfg.workdir, ref_name, cfg) as (record, _ctl):
        record["build"] = seed
        # and, in the same write, what this build wrote, so a tutorial upgrade can tell it from a person's later
        # edit of the twin's build settings (tutorial_bundle.user_edits)
        record[launch_spec.TWIN_BUILD_KEY] = json.loads(json.dumps(seed))
    # every tool from the build to the record runs on the twin, the patch a __ref__ block's twin gets
    # (before_record) included (op_worker._twin_tool_scope)
    from .op_worker import _twin_tool_scope
    with _twin_tool_scope(cfg, name, ref_name), _twin_products(cfg, ref_name):
        return _build_and_record(cfg, name, ref_name, build_body, eligibility, t0, before_record, built=built)


def _twin_products(cfg: _OpConfig, ref_name: str):
    """The twin's own derivative store (nvdisasm listings, parse and product caches, serve/product_cache.py) for its
    build, when the op holds the twin but owns no store: ref_set {_stated: true} names the kernel and its twin, so
    its op has no sole owner and keeps nothing, and its twin compiled with every such cache off (3-6 s on a memo
    miss, where a twin built in the kernel's upgrade, which lends it the kernel's store, took 0.2 s). The op holds the
    twin when it holds any member of its family (items/family.py:root). An owner that has ended (budget 0) never
    opens a new one."""
    from rsi_core import serve_mode
    from .. import items, product_cache
    owner = serve_mode.local_memo_owner()
    held = {items.family.root(n) for n in (getattr(cfg, "op_held_kernels", None) or ())}
    if owner is None or owner[0] is not None or not owner[1] or items.family.root(ref_name) not in held:
        return contextlib.nullcontext()
    return product_cache.scope(cfg.data_dir, cfg.workdir, ref_name)


def _build_and_record(cfg: _OpConfig, name: str, ref_name: str, build_body: dict,
                      eligibility: dict, t0: float, before_record, built: Optional[str] = None) -> Reply:
    """_build_twin's build, plans, patch and record of ``ref_name``, under the twin's tool scope."""
    # build, not the op: the stored flags are literal, never re-defaulted to fast math
    code, rep = recompile.build(cfg, build_body)
    if not (isinstance(rep, dict) and rep.get("ok")):
        return (code if code >= 400 else 200), {
            "ok": False, "stage": "ref_build", "name": name, "ref_name": ref_name,
            "eligibility": eligibility,
            "error": (rep or {}).get("error") or f"reference build failed (HTTP {code})", "build": rep}
    # No plan is copied: the twin launches with its kernel's plans (plan_names.plan_owner).
    vid = rep.get("version_id")
    if vid and before_record is not None:
        vid, refusal = before_record(cfg, ref_name, rep)
        if refusal is not None:
            return 200, dict(refusal, name=name, eligibility=eligibility)
    if not vid:
        return 200, {"ok": False, "stage": "ref_version", "name": name,
                     "ref_name": ref_name, "eligibility": eligibility,
                     "error": "the reference build produced no immutable version id — nothing safe "
                              "to compare against" + (f" ({rep['version_warning']})"
                                                      if rep.get("version_warning") else "")}
    if before_record is None:
        from .ref_blocks_build import SUPERSEDED, _note_stated
        failure = _note_stated(cfg, name, built, vid, rep.get("patch_id"))
        if failure is not None:
            stage, why = failure
            return (409 if stage == SUPERSEDED else 500), {
                "ok": False, "stage": stage, "code": stage, "name": name, "ref_name": ref_name,
                "version_id": vid, "eligibility": eligibility, "error": why}
    patch = {"patch_id": rep["patch_id"]} if rep.get("patch_id") is not None else {}
    return 200, {
        "ok": True, "stage": "done", "name": name, "ref_name": ref_name,
        "version_id": vid, **patch,
        # "hit": the twin was byte-identical to the last ref build, so its build replayed
        "memo": rep.get("memo"),
        "identical": rep.get("identical"), "verified": rep.get("verified"),
        # the twin built with verify "off" is the unproven line-split rewrite
        **({"split_unproven": rep["split_unproven"]} if rep.get("split_unproven") else {}),
        "nvcc_flags": rep.get("nvcc_flags"),
        "math": rep.get("math"),
        "eligibility": eligibility, "elapsed_ms": _ms(t0),
    }
