"""/api/launch_spec: the per-artifact launch and build settings record
(docs/LAUNCH_SETTINGS.md).

One record per artifact in ``<workdir>/<name>/launch_spec.json``::

    {"schema": "lineinfo-split/launch_spec@2",
     "build": {"nvcc_policy": "default"|"fast_math", "extra_flags": [...]},
     "functions": {"<kernel>": {"grid": [..], "block": [..], "shmem": 0,
                                "dims": {..}, "gpu_type": null,
                                "args": {..}, "input": ...}}}

``build`` is per artifact (nvcc compiles the whole TU); launch is per kernel,
because the smem inheritance it feeds is fail-closed per kernel. Two older
shapes stay readable forever: the bare per-function map /api/sassrun writes and
the flat crossval/harness spec ``{kernel, grid, block, shmem, ...}``. Only an
explicit edit migrates a store; the sassrun auto-write keeps the shape it found.
A refusal stores nothing: the whole edit is validated, then applied under one lock.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import time
from typing import Optional, Tuple

from rsi_core.io import atomic_write_json, locked
from rsi_core.mathmode import (NO_FAST_MATH, math_mode, with_default_math,
                               without_spelled_defaults)

from ..launch.base import PLAN_EXACT_MARK
from .nvcc_policy import validate_flags
from .. import nvrtc_path
from .validate import (_OpConfig, _artifact_dir, _check_launch_bounds, _dim,
                       _ms, _req_name)

SCHEMA = "lineinfo-split/launch_spec@2"

#: the twin's record key that holds the build record its last build wrote, beside "build" in the same write
#: (inline_sass_ref._build_twin), so a tutorial upgrade can tell it from a person's later edit (tutorial_bundle.user_edits)
TWIN_BUILD_KEY = "twin_build"

# The /api/trace ceiling (the per-block dynamic maximum). /api/sassrun refuses
# above its own ceiling (sasspatch._MAX_SHMEM); storing the honest number beats refusing here.
MAX_SMEM = 228 << 10

# ``args``/``input`` are carried (the sassrun auto-write stores them) but not
# editable here: they are the run input model, validated at the run boundary.
LAUNCH_FIELDS = ("grid", "block", "shmem", "dims", "gpu_type")
CARRIED_FIELDS = ("args", "input")
ENTRY_FIELDS = LAUNCH_FIELDS + CARRIED_FIELDS

# What a successful /api/sassrun auto-remembers. Adding ``gpu_type`` would make
# a one-off GPU pick durable behind the user's back. ``dims`` is here because
# it sizes buffers and named scalars (abi.derive_args).
REMEMBERED_KEYS = ("grid", "block", "shmem", "args", "input", "dims")
# What /api/sassrun inherits: ``gpu_type`` can only come from an authored record.
INHERITED_KEYS = REMEMBERED_KEYS + ("gpu_type",)

# "normal" is nvcc's own defaults ("default" is its older spelling). A record
# naming no policy compiles with the product default, fast math (owner rulings
# 08-26 and 10-14: every surface). A record resolving to [] differs from no
# record at all (None: the caller's default).
NVCC_POLICY_FLAGS = {"normal": [], "default": [],
                     "fast_math": ["--use_fast_math"]}
DEFAULT_NVCC_POLICY = "fast_math"
DEFAULT_NVCC_FLAGS = list(NVCC_POLICY_FLAGS[DEFAULT_NVCC_POLICY])
# how a request turns fast math off; the record's way is nvcc_policy "normal"
MATH_OPT_OUT = 'nvcc_flags: ["' + NO_FAST_MATH + '"]'


def request_nvcc_flags(flags) -> Tuple[Optional[list], Optional[str]]:
    """``(flags, error)``: a request's own nvcc_flags with the fast-math default
    (rsi_core.mathmode.with_default_math); None stays None (the layers below decide)."""
    if flags is None or not isinstance(flags, list) \
            or not all(isinstance(f, str) for f in flags):
        return flags, None          # validate_flags names a malformed list
    try:
        return with_default_math(flags), None
    except ValueError as e:
        return None, f"'nvcc_flags': {e}"


def math_record(flags) -> Optional[dict]:
    """The reply's ``math`` field for the flags a build compiled with, the serve's
    NVCC_PREPEND_FLAGS / NVCC_APPEND_FLAGS around them as nvcc applies them."""
    from ..nvtools import applied_flags
    applied = applied_flags(flags)
    return None if applied is None else math_mode(applied, opt_out=MATH_OPT_OUT)


def fast_math_note(flags, source: Optional[str]) -> Optional[str]:
    """One sentence for a build reply compiled with ``--use_fast_math``: where
    the flag came from, what it changes and how to turn it off. None otherwise."""
    if (math_mode(flags) or {}).get("mode") != "fast":
        return None             # IEEE, or switches overriding part of it: ``math`` says which
    where = {"default": "the default (fast math unless a kernel opts out)",
             "launch_spec": "this artifact's build settings",
             "request": "this request (its nvcc_flags keep the product default "
                        "unless they turn it off)"}.get(
        source or "default", str(source))
    return ("Compiled with fast math from " + where + ". Denormals flush to zero; "
            "division, square root and transcendentals are approximate; multiply-adds contract. "
            "Disable Fast math in the Compiler tab and rebuild for precise math.")

# Restated from lineinfo_split.unroll.UNROLL_MODES to keep this import-light; a
# test pins them equal. Absent = the program's own pragmas decide.
UNROLL_MODES = ("none_all", "none_soft", "full_all", "full_soft")


def resolved_unroll_mode(build):
    """The unroll mode a build record resolves to, or None. ``unroll1: true``
    is the legacy spelling of ``unroll: "none_all"``."""
    if not isinstance(build, dict):
        return None
    u = build.get("unroll")
    if isinstance(u, str) and u in UNROLL_MODES:
        return u
    return "none_all" if build.get("unroll1") is True else None
BUILD_FIELDS = ("nvcc_policy", "extra_flags", "unroll", "unroll1", "defines", "compiler",
                nvrtc_path.RELEASE_FIELD)


def store_path(workdir: str, name: str) -> str:
    return os.path.join(workdir, name, "launch_spec.json")


def load_store(workdir: str, name: str) -> dict:
    """The raw per-artifact store; {} when absent. A present but malformed file
    raises ValueError, so a run refuses rather than silently using heuristics."""
    path = store_path(workdir, name)
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError(f"launch-spec store {path} is unreadable: {e}")
    if not isinstance(d, dict):
        raise ValueError(f"launch-spec store {path} must be a JSON object")
    return d


def is_record(store) -> bool:
    return isinstance(store, dict) and store.get("schema") == SCHEMA


def functions_view(store):
    """The ``{function: entry}`` view of any store shape. A legacy map is already
    that view; the flat spec passes through unchanged so ``_stored_trace_smem``
    can decide its shape before reading any key as a kernel name."""
    if is_record(store):
        fns = store.get("functions")
        return fns if isinstance(fns, dict) else {}
    return store


def build_view(store) -> dict:
    """The artifact-level build record; {} for legacy shapes. A malformed build
    half raises ValueError: a compile must refuse, not drop the product default."""
    if not is_record(store):
        return {}
    b = store.get("build")
    if b is None:
        return {}
    if not isinstance(b, dict):
        raise ValueError("launch-spec store: 'build' is not an object")
    pol = b.get("nvcc_policy")
    if pol is not None and pol not in NVCC_POLICY_FLAGS:
        raise ValueError(f"launch-spec store: build.nvcc_policy {pol!r} is "
                         f"not one of {sorted(NVCC_POLICY_FLAGS)}")
    extra = b.get("extra_flags")
    if extra is not None and not (isinstance(extra, list) and all(
            isinstance(f, str) for f in extra)):
        raise ValueError("launch-spec store: build.extra_flags is not a "
                         "list of strings")
    u = b.get("unroll")
    if u is not None and u not in UNROLL_MODES:
        raise ValueError(f"launch-spec store: build.unroll {u!r} is not "
                         f"one of {list(UNROLL_MODES)}")
    u1 = b.get("unroll1")
    if u1 is not None and not isinstance(u1, bool):
        raise ValueError("launch-spec store: build.unroll1 is not a bool")
    c = b.get("compiler")
    if c is not None and c not in nvrtc_path.CHOICES:
        raise ValueError(f"launch-spec store: build.compiler {c!r} is not one of "
                         f"{list(nvrtc_path.CHOICES)}")
    # only its shape: a release this serve no longer offers (another pin, an epoch) still reads, and its
    # build is refused by name when it is asked for (validate.release_refusal), not the record's every read
    r = b.get(nvrtc_path.RELEASE_FIELD)
    if r is not None and not (isinstance(r, str) and re.fullmatch(r"\d+\.\d+", r)):
        raise ValueError(f"launch-spec store: build.{nvrtc_path.RELEASE_FIELD} {r!r} is not a CUDA release X.Y")
    # stored as resolved step-2 tokens (["REAL=double"]), not the {NAME: value} sugar
    d = b.get("defines")
    if d is not None and not (isinstance(d, list)
                              and all(isinstance(x, str) for x in d)):
        raise ValueError("launch-spec store: build.defines is not a list of "
                         "strings")
    return b


def store_shape(store) -> str:
    if not isinstance(store, dict) or not store:
        return "absent"
    if is_record(store):
        return "record"
    if isinstance(store.get("kernel"), str) and store["kernel"]:
        return "flat"
    return "map"


def to_record(store) -> dict:
    """Migrate any store shape into the record shape, in memory. Non-dict values
    in a legacy map are dropped; they were never readable as an entry."""
    if is_record(store):
        rec = dict(store)
        fns = rec.get("functions")
        rec["functions"] = dict(fns) if isinstance(fns, dict) else {}
        b = rec.get("build")
        rec["build"] = dict(b) if isinstance(b, dict) else {}
        return rec
    rec = {"schema": SCHEMA, "build": {}, "functions": {}}
    if not isinstance(store, dict) or not store:
        return rec
    if store_shape(store) == "flat":
        entry = {k: store[k] for k in ENTRY_FIELDS if k in store}
        # the flat spec spells the bytes 'smem'; the record spells them 'shmem'
        if "shmem" not in entry and "smem" in store:
            entry["shmem"] = store["smem"]
        rec["functions"][store["kernel"]] = entry
        return rec
    for k, v in store.items():
        if isinstance(v, dict):
            rec["functions"][k] = {kk: v[kk] for kk in ENTRY_FIELDS if kk in v}
    return rec


def entry_for(store, function: str):
    """``(entry_or_None, refusal_or_None)``: one kernel's stored launch from any
    store shape.

    Every reader goes through this: ``functions_view`` of a flat spec would
    hand a kernel named ``args`` the spec's ``args`` object. A store naming the
    kernel with a non-object is a refusal, never "nothing remembered"."""
    if not isinstance(store, dict) or not store or not function:
        return None, None
    entry = to_record(store)["functions"].get(function)
    if entry is not None and not isinstance(entry, dict):
        entry = None                        # a record keeps garbage verbatim
        bad = True
    else:
        # a legacy map's non-dict value was dropped by to_record: ask the raw doc
        bad = (entry is None and store_shape(store) == "map"
               and function in store)
    if bad:
        return None, (f"launch-spec store entry for {function!r} must be an "
                      "object")
    return entry, None


def resolved_nvcc_flags(build) -> Optional[list]:
    """The final argv a build record resolves to, or None when it says nothing
    (distinct from ``[]``: None keeps every caller's own default)."""
    if not isinstance(build, dict) or not build:
        return None
    pol = build.get("nvcc_policy")
    extra = build.get("extra_flags")
    if pol is None and extra is None:
        return None
    # extra flags alone do not opt out of fast math: only a named policy does
    out = list(NVCC_POLICY_FLAGS.get(pol or DEFAULT_NVCC_POLICY, []))
    for f in extra or []:
        if f not in out:
            out.append(f)
    return out


def resolved_defines(build) -> Optional[list]:
    """The stored define tokens a build record resolves to, or None when it says
    nothing (distinct from ``[]``)."""
    if not isinstance(build, dict) or not build:
        return None
    d = build.get("defines")
    if d is None:
        return None
    return list(d)


def build_edit_for_flags(flags) -> Optional[dict]:
    """The ``build`` edit that resolves to exactly ``flags``, or None when no
    record can say them (a repeated token). ``[]`` is policy ``normal``; with
    ``--use_fast_math`` it is ``fast_math`` and the rest are ``extra_flags``."""
    flags = [str(f) for f in flags]
    fast = NVCC_POLICY_FLAGS["fast_math"]
    pol = "fast_math" if all(f in flags for f in fast) else "normal"
    extra = [f for f in flags if pol != "fast_math" or f not in fast]
    if pol == "normal":
        # nvcc's defaults spelled out (the --no-fast-math opt-out) are what "normal" says; kept
        # as extra flags they would ride along when the pane's switch turns fast math back on
        extra = without_spelled_defaults(extra)
    edit = {"nvcc_policy": pol, "extra_flags": extra or None}
    want = (list(fast) if pol == "fast_math" else []) + extra
    return edit if resolved_nvcc_flags(edit) == want else None


def build_edit_for_defines(tokens) -> Optional[dict]:
    """The ``build`` fragment that resolves to exactly the already-validated
    define tokens, or None for none (``build.defines`` stays absent).
    ``resolved_defines(build_edit_for_defines(toks)) == list(toks)``."""
    if not tokens:
        return None
    return {"defines": [str(t) for t in tokens]}


def defines_provenance(build) -> Optional[dict]:
    """``{"defines": <sorted tokens>, "defines_from": "launch_spec"}`` for a
    measurement's provenance, or None when the build has no defines."""
    toks = resolved_defines(build)
    if not toks:
        return None
    return {"defines": sorted(toks), "defines_from": "launch_spec"}


def _speaks(half) -> bool:
    """Does a stored half say anything? A dict of explicit nulls is truthy but
    says nothing (null is this record's "unset")."""
    if not isinstance(half, dict):
        return bool(half)
    return any(v is not None for v in half.values())


def validate_launch(edit: dict, base: dict):
    """Merge one ``launch`` edit onto a function's stored entry.

    Returns ``(merged_entry, dropped_keys, None)`` or ``(None, None, refusal)``.
    A null clears a field, an absent key leaves it, and every value goes through
    the run/trace request validator, so the record cannot hold a value its
    reader would reject."""
    unknown = sorted(set(edit) - set(LAUNCH_FIELDS) - {"smem"})
    if unknown:
        return None, None, (
            f"'launch': unknown keys {unknown} (allowed: "
            f"{list(LAUNCH_FIELDS)}, plus 'smem' for 'shmem')")
    # /api/trace spells the bytes 'smem', this store 'shmem'; a contradiction
    # refuses. Type-sensitive: True == 1 would let `smem: true` through.
    edit = dict(edit)
    if "smem" in edit:
        if "shmem" in edit and not (edit["shmem"] is edit["smem"]
                                    or (type(edit["shmem"]) is type(edit["smem"])
                                        and edit["shmem"] == edit["smem"])):
            return None, None, (
                "'launch': 'smem' and 'shmem' both given and differ "
                f"({edit['smem']!r} vs {edit['shmem']!r}) — send one")
        edit["shmem"] = edit.pop("smem")

    out = {k: base[k] for k in ENTRY_FIELDS if k in base}
    for k, v in edit.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = v

    # Every field of the merged entry is checked. An inherited bad value is
    # dropped and reported rather than refused, or a legacy record could never
    # be fixed through the editor.
    dropped: list = []

    def bad(key, why):
        if key in edit:
            return why
        out.pop(key, None)
        dropped.append(key)
        return None

    for key in ("grid", "block"):
        if key not in out:
            continue
        try:
            out[key] = list(_dim(out[key], (1, 1, 1)))
        except (ValueError, TypeError) as e:
            why = bad(key, str(e))
            if why is not None:
                return None, None, why
    # bounds belong to the pair, checked against the run ops' own defaults
    why = _check_launch_bounds(_dim(out.get("grid"), (1, 1, 1)),
                               _dim(out.get("block"), (32, 1, 1)))
    if why is not None:
        return None, None, why

    if "shmem" in out:
        v = out["shmem"]
        if (isinstance(v, bool) or not isinstance(v, int)
                or not 0 <= v <= MAX_SMEM):
            why = bad("shmem", f"'smem' must be an int 0..{MAX_SMEM} "
                               "(dynamic shared-memory bytes) or null")
            if why is not None:
                return None, None, why

    if "dims" in out:
        v = out["dims"]
        why = None
        if not isinstance(v, dict):
            why = "'dims' must be an object {name: int|expression} or null"
        else:
            from .. import abi
            try:
                abi.resolve_dims(v)
            except abi.DimError as e:
                why = f"bad 'dims': {e}"
        if why is not None:
            why = bad("dims", why)
            if why is not None:
                return None, None, why

    if "gpu_type" in out:
        v = out["gpu_type"]
        if not isinstance(v, str) or not v.strip() or len(v) > 64:
            why = bad("gpu_type",
                      "'gpu_type' must be a short non-empty string (a "
                      "GPU-catalog label, e.g. 'L4') or null")
            if why is not None:
                return None, None, why
        else:
            out["gpu_type"] = v.strip()
    return out, dropped, None


def validate_build(edit: dict, base: dict, *, policy: Optional[str] = None):
    """Merge one ``build`` edit onto the artifact's build record. ``extra_flags``
    go through the operator nvcc policy, and so does the resolved list."""
    unknown = sorted(set(edit) - set(BUILD_FIELDS))
    if unknown:
        return None, (f"'build': unknown keys {unknown} (allowed: "
                      f"{list(BUILD_FIELDS)})")
    out = {k: base[k] for k in BUILD_FIELDS if k in base}
    if "nvcc_policy" in edit:
        v = edit["nvcc_policy"]
        if v is None:
            out.pop("nvcc_policy", None)
        elif v not in NVCC_POLICY_FLAGS:
            return None, ("'build.nvcc_policy' must be one of "
                          f"{sorted(NVCC_POLICY_FLAGS)} or null")
        else:
            out["nvcc_policy"] = v
    if "extra_flags" in edit:
        v = edit["extra_flags"]
        if v is None:
            out.pop("extra_flags", None)
        elif isinstance(v, list) and NO_FAST_MATH in v:
            # a record says IEEE by its policy; the request spelling would reach nvcc
            return None, (f"'build.extra_flags' cannot hold {NO_FAST_MATH}: a build "
                          'record turns fast math off with nvcc_policy "normal"')
        else:
            clean, why = validate_flags(v, policy=policy,
                                        label="the extra NVCC flags "
                                        "(build.extra_flags)")
            if why is not None:
                return None, why
            out["extra_flags"] = clean
    if "defines" in edit:
        # {NAME: value} sugar resolved to step-2 tokens; null clears.
        # clang_setup.validate_defines is the security boundary.
        v = edit["defines"]
        if v is None:
            out.pop("defines", None)
        else:
            from ..clang_setup import validate_defines
            toks, why = validate_defines(v)
            if why is not None:
                return None, f"'build.defines': {why}"
            out["defines"] = toks
    if "compiler" in edit:
        # auto (the default) | nvcc | nvrtc (lineinfo_split.nvrtc_path); null clears
        v = edit["compiler"]
        if v is None:
            out.pop("compiler", None)
        elif v in nvrtc_path.CHOICES:
            out["compiler"] = v
        else:
            return None, ("'build.compiler' must be one of "
                          f"{list(nvrtc_path.CHOICES)} or null")
    if nvrtc_path.RELEASE_FIELD in edit:
        # the release of the first compile (rsi_core.toolkit.FRONTENDS); null, or the pinned
        # release, clears it, so a record naming none stays as it was
        from rsi_core import toolkit
        v = edit[nvrtc_path.RELEASE_FIELD]
        if v is None or v == toolkit.RELEASE:
            out.pop(nvrtc_path.RELEASE_FIELD, None)
        else:
            out[nvrtc_path.RELEASE_FIELD] = v
    if nvrtc_path.RELEASE_FIELD in out:
        why = nvrtc_path.release_error(out[nvrtc_path.RELEASE_FIELD], out.get("compiler"))
        if why is not None:
            return None, f"'build.{nvrtc_path.RELEASE_FIELD}': {why}"
    if "unroll" in edit:
        # forced unroll (lineinfo_split.unroll): *_all overrides the program's
        # pragmas, *_soft keeps them. null/"default" clears.
        v = edit["unroll"]
        if v is None or v == "default":
            out.pop("unroll", None)
            out.pop("unroll1", None)
        elif v in UNROLL_MODES:
            out["unroll"] = v
            out.pop("unroll1", None)
        else:
            return None, ("'build.unroll' must be one of "
                          f"{list(UNROLL_MODES)}, 'default' or null")
    if "unroll1" in edit:
        # legacy spelling, stored canonically under 'unroll'
        v = edit["unroll1"]
        if v is None or v is False:
            out.pop("unroll1", None)
            if "unroll" not in edit:
                out.pop("unroll", None)
        elif v is True:
            out.pop("unroll1", None)
            if "unroll" not in edit:
                out["unroll"] = "none_all"
        else:
            return None, "'build.unroll1' must be true, false or null"
    # the resolved list is what a build receives, so it must pass the policy too
    resolved = resolved_nvcc_flags(out)
    if resolved is not None:
        _clean, why = validate_flags(resolved, policy=policy,
                                     label="the resolved NVCC flags")
        if why is not None:
            return None, why
    return out, None


def _write_store(path: str, doc: dict) -> None:
    atomic_write_json(path, doc, indent=1, sort_keys=True, mode=0o644, fsync_dir=True)


@contextlib.contextmanager
def locked_record(workdir: str, name: str, cfg=None):
    """Exclusive read-modify-write of one artifact's record.

    Yields ``(record, ctl)``; ``ctl['write'] = False`` or a body exception skips
    the write-back, so a refusal stores nothing. Removing an unparseable store
    goes through :func:`remove_store`, since this loads first."""
    path = store_path(workdir, name)
    # <store>.lock serializes this op and the /api/sassrun auto-remember, even across two serves
    with locked(path):
        raw = load_store(workdir, name)
        rec = to_record(raw)
        ctl = {"write": True, "raw": raw}
        yield rec, ctl
        if not ctl["write"]:
            return
        _write_store(path, rec)


def remove_store(workdir: str, name: str, cfg=None) -> bool:
    """Delete the whole record without reading it (the recovery path for an
    unreadable store); True when a file was removed. OSError propagates."""
    path = store_path(workdir, name)
    with locked(path):
        try:
            os.remove(path)
        except FileNotFoundError:
            return False
    return True


def _without_plan_exactness(spec: dict) -> dict:
    """``spec`` without the exactness a launch plan put on its h5 bindings: it
    belongs to the launch the plan sized, not to later ``plan: false`` runs."""
    inp = spec.get("input")
    pb = inp.get("per_buffer") if isinstance(inp, dict) else None
    if not isinstance(pb, dict):
        return spec
    clean = {}
    for k, v in pb.items():
        if isinstance(v, dict) and "_exact_from" in v:
            drop = (("exact", "_exact_from")
                    if v["_exact_from"] == PLAN_EXACT_MARK else ("_exact_from",))
            v = {kk: vv for kk, vv in v.items() if kk not in drop}
        clean[k] = v
    return dict(spec, input=dict(inp, per_buffer=clean))


# remember's ``before`` when the caller read nothing: the store is written whatever it holds
ANY_STORE = object()


def read_before(workdir: str, name: str):
    """The launch store as :func:`remember`'s ``before`` compares it: what a run that waits for its
    GPU result reads when it is sent (serve/run_follow.py)."""
    try:
        return load_store(workdir, name)
    except (OSError, ValueError):
        return None


def remember(workdir: str, name: str, function: str, body: dict,
             cfg=None, before=ANY_STORE) -> None:
    """Record a successful run's launch keys, preserving the store's shape.

    A record merges into ``functions`` (keeping authored ``dims``/``gpu_type``);
    a legacy or absent store keeps the bare map with replace semantics. A flat
    spec is updated only for the kernel it names, in its own spelling of the
    bytes; a nested entry beside it would be ignored by every reader. Advisory:
    never fails the run, and a corrupt store is replaced. ``before``
    (:func:`read_before`): what the store held when the run was sent; the run remembers its
    launch only while the store still holds that, so a launch set while it waited stands."""
    spec = {k: body[k] for k in REMEMBERED_KEYS if k in body}
    spec = _without_plan_exactness(spec)
    if not spec:
        return
    # Canonicalize the geometry: the wire accepts 4, "4,4" or [4,4,1], and a
    # reader must not get grid[0] as 4 or '4' depending on the last client.
    # An unparseable value is kept verbatim.
    for key in ("grid", "block"):
        v = spec.get(key)
        # None is unset: ``_dim(None, d)`` returns ``d``, and remembering
        # [1,1,1] would give one thread to later runs that omit ``block``.
        if v is None:
            continue
        try:
            spec[key] = list(_dim(v, (1, 1, 1)))
        except (ValueError, TypeError):
            pass
    path = store_path(workdir, name)
    try:
        with locked(path):
            try:
                store = load_store(workdir, name)
            except ValueError:
                store = None if before is not ANY_STORE else {}
            if before is not ANY_STORE and store != before:
                return
            store = store if store is not None else {}
            if is_record(store):
                rec = to_record(store)
                prev = rec["functions"].get(function)
                merged = dict(prev if isinstance(prev, dict) else {})
                merged.update(spec)
                if prev == merged:
                    return
                rec["functions"][function] = merged
                out = rec
            elif store_shape(store) == "flat":
                flat_k = store.get("kernel")
                if function not in (flat_k, str(flat_k).split("::")[-1]):
                    return
                # keep the file's own spelling (crossval writes 'smem')
                sh_key = ("smem" if "smem" in store and "shmem" not in store
                          else "shmem")
                out = dict(store)
                for k, v in spec.items():
                    out[sh_key if k == "shmem" else k] = v
                if out == store:
                    return
            else:
                if store.get(function) == spec:
                    return
                store[function] = spec
                out = store
            _write_store(path, out)
    except (OSError, ValueError):
        pass


def _disk_tier(cfg: _OpConfig) -> Optional[str]:
    """The derived answers' disk tier under its kernel owner, or ``<workdir>/.launchmemo`` for CLI
    callers; None when the request keeps nothing, with ``KSCOPE_LAUNCH_MEMO=0``, or when the directory is not a plain one of the work
    dir."""
    from rsi_core import serve_mode
    from .. import disk_memo
    from .validate import _checked_dir
    wd = getattr(cfg, "workdir", None)
    if serve_mode.keep_nothing() \
            or os.environ.get("KSCOPE_LAUNCH_MEMO") == "0" \
            or not isinstance(wd, str) or not wd:
        return None
    if serve_mode.owned_memos():
        try:
            wd = serve_mode.session_memo_dir()
            if not wd:
                return None
            os.makedirs(wd, exist_ok=True)
        except OSError:
            return None
    path, _why = _checked_dir(wd, disk_memo.DIR, "launch memo directory", "the server workdir")
    return path or None


def derived_kernels(cfg: _OpConfig, name: str,
                    function: Optional[str] = None) -> dict:
    """``{"kernels", "needs_smem", "function_source", "function_needs_smem"}``
    for this artifact, or a ``why`` when the source cannot be parsed.

    The selected kernel is resolved here through /api/trace's spelling bridge
    (``source_kernel_candidates``), because callers key by mangled or demangled
    names that never match libclang's. Uses the same defining-file-aware scan
    as the trace guard, so the hint and the refusal cannot disagree. Best effort."""
    from .patches import _find_source
    from .run import needs_dynamic_smem, source_kernel_candidates, build_unit
    from .run.kernel_source import unit_text
    blank = {"kernels": None, "needs_smem": None,
             "function_source": None, "function_needs_smem": None}
    src_path = _find_source(cfg, name)
    if src_path is None:
        from .import_ops import is_imported
        rec = is_imported(cfg, name)
        if rec is not None:
            from ..import_artifact import imported_what
            return dict(blank, why=f"{name!r} is an imported "
                                   f"{imported_what((rec or {}).get('dsl'))}: "
                                   "this serve has no source of it to scan for "
                                   "extern __shared__; the bundle's kernels[] "
                                   "carry its smem")
        return dict(blank, why=f"no source is known for {name!r} — POST "
                               "/api/recompile first")
    # the build's -I dirs and defines, as in the trace guard
    from .buildmemo import discovery_kw
    disc = discovery_kw(cfg.workdir, cfg.data_dir, name, src_path)
    from .. import disk_memo
    # a lane worker forked after a reap answers from the disk tier (a cold one parsed and
    # preprocessed for 0.4-1.2 s while the kernel's other open reads waited behind it)
    with disk_memo.scope(_disk_tier(cfg)):
        try:
            from ..gdb_validate import list_kernel_defs
            kdefs = list_kernel_defs(src_path, **disc)
        except Exception as e:
            return dict(blank, why=f"could not parse {os.path.basename(src_path)}"
                                   f": {type(e).__name__}: {e}")
        kernels = list(dict.fromkeys(n for n, _ in kdefs))
        def_file: dict = {}
        for _n, _f in kdefs:
            if _n not in def_file and _f:
                def_file[_n] = os.path.realpath(_f)
        from ..items import ItemError
        try:
            unit = build_unit(cfg, name, src_path)
        except ItemError as exc:
            if exc.code != 'current_unavailable':
                raise
            return dict(blank, why='Kernel details are unavailable until a committed build can be read.')
        # the unit's text, read once for all its kernels: each read checks everything its run
        # read (20 kernels each reading it cost a warm open 85-130 ms more)
        text = unit_text(unit) if unit is not None else None
        need = {k: needs_dynamic_smem(def_file.get(k, src_path), k, unit, src=text)
                for k in kernels}
    # exactly one candidate or nothing: a guess is worse than no hint
    cands = source_kernel_candidates(function, kernels) if function else []
    src_name = cands[0] if len(cands) == 1 else None
    return {"kernels": kernels, "needs_smem": [k for k in kernels if need[k]], "why": None,
            "function_source": src_name,
            "function_needs_smem": need[src_name] if src_name else None}


def wire_launch(entry: Optional[dict]) -> Optional[dict]:
    """One stored entry in the doc's wire shape (``smem``, not ``shmem``).

    Canonicalizes geometry on the way out too, since older records hold
    ``"4,4"``. None stays None (``launch_from`` reports it as unset) and an
    unparseable value is shown verbatim: a presenter must not hide a bad record.
    """
    if not isinstance(entry, dict) or not entry:
        return None
    out = {k: entry[k] for k in ("grid", "block", "dims", "gpu_type")
           if k in entry}
    for key in ("grid", "block"):
        if out.get(key) is None:
            continue
        try:
            out[key] = list(_dim(out[key], (1, 1, 1)))
        except (ValueError, TypeError):
            pass
    if "shmem" in entry:
        out["smem"] = entry["shmem"]
    for k in CARRIED_FIELDS:
        if k in entry:
            out[k] = entry[k]
    return out or None


# the dispatcher refuses any other key; docs live in serve/op_schemas.py
LAUNCH_SPEC_KEYS = frozenset({"name", "function", "launch", "build", "clear", "seed", "source_hints"})


def _op_launch_spec(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Read / merge-and-store / clear ONE artifact's launch & build record.

      {name}                          — read (record + derived kernel info)
      {name, source_hints: false}     — read the record without parsing CUDA
      {name, function}                — read, with that kernel's launch resolved
      {name, function, launch: {...}} — merge + store that kernel's launch
      {name, build: {...}}            — merge + store the build record
      {name, ..., seed: true}         — store ONLY what the record does not
                                        already say (the pane migration)
      {name, clear: true}             — reset the whole record
      {name, function, clear: true}   — reset just that kernel's launch

    The response ALWAYS carries the resolved record, the resolved nvcc flag
    list, and per-field provenance — nothing this record decides is invisible.
    """
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    source_hints = body.get("source_hints", True)
    if not isinstance(source_hints, bool):
        return 400, {"ok": False, "stage": "request",
                     "error": "'source_hints' must be a boolean"}
    function = body.get("function")
    if function is not None and (not isinstance(function, str)
                                 or not function.strip()
                                 or len(function) > 512):
        return 400, {"ok": False, "stage": "request",
                     "error": "'function' must be a non-empty kernel name "
                              "(<=512 chars) or absent"}
    launch = body.get("launch")
    build = body.get("build")
    clear = body.get("clear", False)
    if not isinstance(clear, bool):
        return 400, {"ok": False, "stage": "request",
                     "error": "'clear' must be a boolean or absent"}
    if clear and (launch is not None or build is not None):
        return 400, {"ok": False, "stage": "request",
                     "error": "pass 'launch'/'build' or 'clear', not both"}
    if launch is not None and not isinstance(launch, dict):
        return 400, {"ok": False, "stage": "request",
                     "error": "'launch' must be an object "
                              "{grid, block, smem, dims, gpu_type}"}
    if build is not None and not isinstance(build, dict):
        return 400, {"ok": False, "stage": "request",
                     "error": "'build' must be an object "
                              "{nvcc_policy, extra_flags}"}
    # 'seed' is the atomic pane migration: whether the record already says
    # something is decided under the same lock as the write.
    seed = body.get("seed", False)
    if not isinstance(seed, bool):
        return 400, {"ok": False, "stage": "request",
                     "error": "'seed' must be a boolean or absent"}
    if seed and clear:
        return 400, {"ok": False, "stage": "request",
                     "error": "'seed' modifies a 'launch'/'build' edit; it "
                              "cannot be combined with 'clear'"}
    if seed and launch is None and build is None:
        return 400, {"ok": False, "stage": "request",
                     "error": "'seed' needs 'launch' and/or 'build' — it is "
                              "the migration form of a normal edit"}
    if launch is not None and not function:
        return 400, {"ok": False, "stage": "request",
                     "error": "'launch' needs 'function': launch geometry is "
                              "per KERNEL (dynamic shared bytes remembered "
                              "for one kernel must never size another's "
                              "array), while 'build' is per artifact"}
    # validated (and created) like every writer of <workdir>/<name>/
    _adir, dir_err = _artifact_dir(cfg.workdir, name)
    if dir_err is not None:
        return 200, {"ok": False, "stage": "persist", "error": dir_err}

    policy = getattr(cfg, "nvcc_flags_policy", None)
    changed = False
    migrated = False
    dropped: list = []
    seeded: list = []

    # A whole-record clear never parses the store: it is the recovery path
    # this op's and /api/recompile's refusals point at.
    if clear and not function:
        try:
            changed = remove_store(cfg.workdir, name, cfg)
        except OSError as e:
            return 500, {"ok": False, "stage": "launch-spec-store",
                         "error": f"cannot remove the launch-spec store: {e}"}
        shape_before = "absent"
    else:
        try:
            raw_before = load_store(cfg.workdir, name)
        except ValueError as e:
            return 500, {"ok": False, "stage": "launch-spec-store",
                         "error": f"{e} — delete the file, or POST "
                                  "{'clear': true} to reset it"}
        shape_before = store_shape(raw_before)

    if clear and function:
        try:
            with locked_record(cfg.workdir, name, cfg) as (rec, ctl):
                changed = rec["functions"].pop(function, None) is not None
                ctl["write"] = changed
                migrated = changed and shape_before != "record"
        except (OSError, ValueError) as e:
            return 500, {"ok": False, "stage": "launch-spec-store",
                         "error": f"cannot rewrite the launch-spec store: {e}"}
    elif launch is not None or build is not None:
        # validate everything first: a refusal stores nothing, and no half lands
        try:
            with locked_record(cfg.workdir, name, cfg) as (rec, ctl):
                new_entry = None
                new_build = None
                l_edit, b_edit = launch, build
                if seed:
                    # A seed never clears or overwrites a half the record
                    # already speaks for, or a stale pane field could undo the ⚙.
                    if l_edit is not None:
                        l_edit = {k: v for k, v in l_edit.items()
                                  if v is not None}
                        if not l_edit or _speaks(
                                rec["functions"].get(function)):
                            l_edit = None
                    if b_edit is not None:
                        b_edit = {k: v for k, v in b_edit.items()
                                  if v is not None}
                        if not b_edit or _speaks(rec["build"]):
                            b_edit = None
                if l_edit is not None:
                    new_entry, drop, why = validate_launch(
                        l_edit, rec["functions"].get(function) or {})
                    if why is not None:
                        ctl["write"] = False
                        return 400, {"ok": False, "stage": "invalid",
                                     "error": why}
                    dropped = drop
                    seeded.append("launch")
                if b_edit is not None:
                    new_build, why = validate_build(b_edit, rec["build"],
                                                    policy=policy)
                    if why is not None:
                        ctl["write"] = False
                        return 400, {"ok": False, "stage": "invalid",
                                     "error": why}
                    seeded.append("build")
                if new_entry is None and new_build is None:
                    # nothing left to say: opening a popover is not authoring
                    ctl["write"] = False
                else:
                    if new_entry is not None:
                        if new_entry:
                            rec["functions"][function] = new_entry
                        else:
                            rec["functions"].pop(function, None)
                    if new_build is not None:
                        rec["build"] = new_build
                    changed = True
                    migrated = shape_before != "record"
        except (OSError, ValueError) as e:
            return 500, {"ok": False, "stage": "launch-spec-store",
                         "error": f"cannot rewrite the launch-spec store: {e}"}

    try:
        raw = load_store(cfg.workdir, name)
    except ValueError as e:
        return 500, {"ok": False, "stage": "launch-spec-store",
                     "error": str(e)}
    # to_record resolves a flat spec to the kernel it names
    view = to_record(raw)
    fns = view["functions"]
    entry, entry_why = entry_for(raw, function) if function else (None, None)
    if entry_why is not None:
        return 500, {"ok": False, "stage": "launch-spec-store",
                     "error": f"{entry_why} — POST {{'clear': true}} to reset "
                              "the record"}
    build_rec = build_view(raw)
    flags = resolved_nvcc_flags(build_rec)
    wire = wire_launch(entry)
    # The run ops report the same key with the full precedence vocabulary.
    launch_from = {k: ("launch_spec" if wire and wire.get(k) is not None
                       else "unset")
                   for k in ("grid", "block", "smem", "dims", "gpu_type")}
    return 200, {
        "ok": True, "stage": "done", "name": name, "function": function,
        "record": {"launch": wire, "build": build_rec},
        "functions": {k: wire_launch(v) for k, v in fns.items()},
        "build": build_rec,
        "nvcc_flags": flags,
        "nvcc_policies": sorted(NVCC_POLICY_FLAGS),
        # what a build gets when the record says nothing
        "nvcc_default": list(DEFAULT_NVCC_FLAGS),
        "unroll_modes": list(UNROLL_MODES),
        "launch_from": launch_from,
        "stored_shape": store_shape(raw),
        "changed": changed, "migrated": migrated,
        # legacy keys canonicalizing dropped: a silent drop is still a change
        "dropped": dropped,
        **({"seeded": seeded} if seed else {}),
        # The compiler pane only needs the record. Parsing kernel declarations
        # here would hold the artifact's lane while the SASS pane waits for it.
        **(derived_kernels(cfg, name, function) if source_hints else {}),
        "elapsed_ms": _ms(t0),
    }
