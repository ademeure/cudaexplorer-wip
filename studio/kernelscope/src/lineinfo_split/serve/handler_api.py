"""LiveHandler's routes outside the op table: downloads, /api/version/*, the GET JSON views
and the POSTs that change main-process state (watch, drafts, settings)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from os import geteuid
from typing import Optional, Tuple
from urllib.parse import parse_qs, urlsplit

from rsi_core import serve_mode as _serve_mode
from rsi_core.mcp import redact_urls
from rsi_core.sass_reference import read_sass_reference

from .. import h5x
from .. import library_sources as _library_sources
from ..inline_sass import reference_file
from . import gpu_warm_stop as _gpu_warm_stop
from . import import_ops as _import_ops
from . import phased
from . import providers
from ..share_store import open_served_file
from .op_table import _OPS, _operation_policy
from .principal import owns_gpu_pool
from .op_schema_keys import VERIFY_MODES
from .server import (_SETTINGS_SCHEMA, KEEP_WARM_MAX_S, KEEP_WARM_MIN_S, _coerce_verify_mode,
                     _history_merge_min, _h5_settings, _load_settings)
from .validate import canonical_compile_arch, compile_arches_text
from .verdict import (VERDICT_HEADER, version_cubin_payload, version_plan_payload,
                      version_source_payload)
from rsi_core import mcp as _mcp


def _bad_request(error: str, code: Optional[str] = None) -> Tuple[int, dict]:
    head = {"ok": False, "stage": "request"}
    if code:
        head["code"] = code
    return 400, {**head, "error": error}


def _retention_payload(data_dir: str) -> dict:
    """The retention policy as stored (the keys someone set) and in effect (lineinfo_split/retention.py)."""
    from . import retention as _ret
    pol, why = _ret.load_and_why(data_dir)
    out = {"stored": _ret.stored(data_dir), "policy": _ret.summary(pol),
           "defaults": _ret.summary(_ret.coerce({})), "last": _ret.last(data_dir)}
    if why:
        out["error"] = why
    return out


def _sched_payload(data_dir: str) -> dict:
    """The stored scheduling preset (null: unset) and the one in force, with where it comes from
    (serve/sched_setting.py)."""
    from . import sched_setting as _sched
    return {_sched.SETTING: _sched.stored_canonical(data_dir),
            _sched.SETTING + "_effective": _sched.payload(data_dir)}


def _not_principal(error: str) -> Tuple[int, dict]:
    return 403, {"ok": False, "stage": "trust", "code": "settings_principal", "error": error}


def _admin_required(error: str,
                    hint: Optional[str] = "ask the studio's owner to change it") -> Tuple[int, dict]:
    """A person's save of a setting that is not theirs, or of a capped one at a dearer value. ``hint``
    None for a refusal the owner cannot answer."""
    return 403, {"ok": False, "stage": "request", "code": "admin_required", "error": error,
                 **({"hint": hint} if hint else {})}


def _boundary_name_refusal(srv, value, error: str):
    if isinstance(value, str) and value:
        return srv.boundary_refusal({"boundary": value})
    return _bad_request(error)


# the settings that choose or warm a GPU, which a cpu-only server refuses
_GPU_SETTING_KEYS = frozenset({"default_gpu_type", "default_boundary", "boundary",
                               "gpu_keep_warm_s", "compile_only_arch"})


def _cpu_only_reply() -> dict:
    """What /api/boundary and /api/gpu_warm answer on a cpu-only server, with no probe."""
    return {"ok": False, "cpu_only": True, "stage": "cpu_only", "code": _serve_mode.CPU_ONLY_CODE,
            "error": "this server runs nothing on a GPU"}


# the settings a person changes in their own workspace under retention personal; the rest are the
# serve's (serve/run_h5.py:KEEP_PREVIOUS_SETTING). Compile only is each person's too (the maintainer, 2026-10-31: "it's
# crucial that the option is there" on the host's shared GPU): every person has a serve of their own, so it
# builds for any arch and runs nothing for them alone, and the owner's choice never reaches them. The
# scheduling preset is each person's too: it decides how the scheduler treats
# their own SASS edits and inline builds, and a global level never takes a lowering
# (sched_presets.check_global), which only a block's sched(...) or one edit may name.
# History's build-merge window is theirs as well: it only merges their own History entries and never
# touches a version (serve/history_merge.py).
PERSONAL_KEYS = frozenset({"keep_previous_h5", "compile_only_arch", "library_depth", "sched_default",
                           "history_merge_builds_min"})


def _verify_mode_dearer(value, ceiling) -> Optional[str]:
    """A serve's verify_mode is the mode of the builds that name none, such as an agent's; a person's page builds
    name their own Split mode (webui/settings.js edit.splitMode). For those builds a person may choose "off",
    which compiles once with no split and no proof, and the server's own value where it is "full" or "quick".
    "manual" can cost more than "full", because its collect compiles the split a second time when it cannot take
    the side build's compile (verify.LinkedSplit), so it is no person's own choice there; a person whose
    serve follows a "manual" server's (a null) runs it. "quick" is
    not cheaper than "full" in every case: a full build whose split tree is the source's own bytes compiles once
    (verify.py, same_tree), where a quick build always compiles its all-split tree as well. Under a "manual"
    server "full" is not cheaper in every case either, because an uncollected manual proof runs no phase B."""
    allowed = ("off", ceiling) if ceiling in ("full", "quick") else ("off",)
    words = " or ".join(repr(m) for m in allowed)
    if value == "manual":
        return ("verify_mode 'manual' cannot be your own choice for the builds that name none, such as an "
                f"agent's, because a manual build can cost more than a 'full' one; you may choose {words}")
    if value not in allowed:
        dearer = "costs more than" if ceiling == "off" else "is not cheaper in every case than"
        return f"verify_mode {value!r} {dearer} this server's {ceiling!r}; you may choose {words}"
    return None


def _gpu_type_dearer(value, ceiling) -> Optional[str]:
    """The server's default GPU, or one the GPU catalog prices per hour no higher, of the same arch. When the
    server's default is not one priced GPU there is nothing to compare, so only the server's own stays."""
    from ..launch import gpu as _gpu
    gpu_catalog = _gpu.in_tree_catalog()
    if str(value or "").strip().upper() == str(ceiling or "").strip().upper():
        return None
    limit = gpu_catalog.gpu_price_per_hour(ceiling)
    try:            # a count such as "B200:2" is priced, but names no one GPU and so no arch
        own = gpu_catalog.gpu_type_to_sm_arch(ceiling) if limit is not None else None
    except gpu_catalog.GpuCatalogError:
        own = None
    if own is None:
        return (f"the default GPU stays this server's {ceiling or 'auto'}: it is not one GPU the catalog "
                "prices, so no other GPU can be shown to cost less")
    price = gpu_catalog.gpu_price_per_hour(value)
    if price is None:
        return (f"default_gpu_type {value!r} has no price in the GPU catalog, so it cannot be shown to "
                f"cost no more than this server's {ceiling} at {limit:.2f} USD an hour")
    if price > limit:
        return (f"default_gpu_type {value!r} costs {price:.2f} USD an hour, more than this server's "
                f"{ceiling} at {limit:.2f} USD")
    try:
        arch = gpu_catalog.gpu_type_to_sm_arch(value)
    except gpu_catalog.GpuCatalogError:
        return f"default_gpu_type {value!r} is not one GPU type of the GPU catalog"
    if arch != own:
        return (f"default_gpu_type {value!r} is {arch} and this server's {ceiling} is {own}; you may "
                "choose only a GPU of the server's own arch, which its builds are made for")
    return None


def _retention_dearer(value, ceiling) -> Optional[str]:
    from . import retention as _ret
    try:
        server = _ret.coerce(ceiling)
    except ValueError:          # a record from another build: nothing to compare against
        return ("this serve cannot read the server's retention policy, so it cannot tell which policies keep "
                "no more")
    try:
        mine = _ret.coerce(value)
    except ValueError as e:
        return str(e)
    return _ret.looser(mine, server)


# The serve-kept settings a person may set on a serve of their own, but only to a value that costs the
# server and its owner no more than the server's own (the maintainer, 2026-11-27, the reported case: "allow users to set *less
# expensive* options than our defaults, but not more expensive ones"). Each names its check: why ``value``
# is dearer than ``ceiling``, the server's value, in the words of the 403 that refuses it, or None. A
# person's serve keeps the server's values in its settings.json as ``server_values``
# (personal_backend.py:keep_cheaper), from which status sends each as the page's ceiling, and a person's
# own value outlives a restart only while it stays no dearer. The default KernelBox server and the
# keep-warm window have no cheaper value, so they stay the owner's.
def _count_dearer(key: str, words: str, least: int):
    """The check of a count setting whose value is a count from ``least`` or true for every one
    (serve/run_h5.py): a larger count, or every one under a counted ceiling, costs the server's disk
    more."""
    def dearer(value, ceiling) -> Optional[str]:
        # none chosen (null, or false from an older page) is the default, which the run clamps
        if value is None or value is False or ceiling is True or (value is not True and value <= ceiling):
            return None
        mine = "every one" if value is True else value
        return (f"{key} {mine!r} keeps more {words} than this server's {ceiling}; you may choose "
                f"{least} to {ceiling}")
    return dearer


# "Keep previous H5" is a person's own count (PERSONAL_KEYS) under the server's ceiling, which their serve
# takes from the server's keep_previous_h5_max (personal_backend.server_ceilings), not from the server's own
# count. "Saved outputs" is the server's own value, which a person may lower.
CAPPED_KEYS = {"verify_mode": _verify_mode_dearer, "default_gpu_type": _gpu_type_dearer,
               "retention": _retention_dearer,
               "keep_previous_h5": _count_dearer("keep_previous_h5", "previous runs' .h5", 0),
               "saved_outputs": _count_dearer("saved_outputs", "values of each output", 1)}


def server_values(data_dir: str) -> dict:
    """The server's own value of each capped key, as a person's serve last took it, or {} for a serve that
    took none (every serve but a person's). A count past the page's most reads as that most (h5_keep.bounded)."""
    from ..h5_keep import bounded
    got = _load_settings(data_dir).get("server_values")
    out = {k: bounded(got[k]) for k in CAPPED_KEYS if k in got} if isinstance(got, dict) else {}
    if "verify_mode" in out:
        out["verify_mode"] = _coerce_verify_mode(out["verify_mode"])
    return out


def _capped_save(srv, body: dict, vm, gt, rtn, follow_gpu: Optional[bool] = None):
    """A person's capped keys in ``body`` as their serve saves them now -> ``(refusal, values, follow_gpu)``.
    A null follows the server's value (``server_values``) and is never refused, and so do a null retention
    ``mode`` and a default GPU spelled as the server's; any other value is refused when it costs more
    (CAPPED_KEYS). ``values`` holds what to write for ``verify_mode``, ``default_gpu_type`` and retention.
    ``follow_gpu`` carries the first call's reading of the GPU into the second, under ``capped_settings_lock``,
    which checks the same choice against what the root has pushed since."""
    from . import retention as _ret
    keys = sorted(set(body) & set(CAPPED_KEYS))
    ceilings = server_values(srv.data_dir)
    missing = [k for k in keys if k not in ceilings]
    if missing:
        return _admin_required(f"this serve has not taken the server's {' and '.join(missing)} yet, so it "
                               "cannot tell which values cost no more"), None, None
    server_gpu = ceilings.get("default_gpu_type")
    if follow_gpu is None:
        follow_gpu = gt is None or gt.strip().upper() == str(server_gpu or "").upper()
    stored = _ret.stored(srv.data_dir)
    # a null retention drops the person's own fields; the workspace's size, lifetime and rules stay
    own_dropped = {k: None for k in stored if k not in ("personal", "rules")}
    # and its mode follows the server's, which the server's push sends (personal_backend.settings_snapshot), never
    # the code's default
    server_ret = ceilings.get(_ret.SETTING)
    server_mode = server_ret.get("mode") if isinstance(server_ret, dict) else None
    own_dropped["mode"] = server_mode
    # a null mode alone, which the Mode row's reset posts, follows the server's mode the same way
    if isinstance(rtn, dict) and "mode" in rtn and rtn["mode"] is None and server_mode is not None:
        rtn = dict(rtn, mode=server_mode)
    # a null "Saved outputs" follows the server's; a null "Keep previous H5" is the person's default count
    so, kph = body.get("saved_outputs"), body.get("keep_previous_h5")
    values = {"verify_mode": ceilings.get("verify_mode") if vm is None else vm,
              "default_gpu_type": server_gpu if follow_gpu else gt.strip(),
              _ret.SETTING: own_dropped if rtn is None else rtn,
              "saved_outputs": ceilings.get("saved_outputs") if so is None else so,
              "keep_previous_h5": kph}
    for key in keys:
        if body[key] is None or (key == "default_gpu_type" and follow_gpu):
            continue
        wanted = _ret.merged(stored, rtn) if key == _ret.SETTING else values[key]
        why = CAPPED_KEYS[key](wanted, ceilings[key])
        if why:
            return _admin_required(why), None, None
    return None, values, follow_gpu


# The fixed choices the page offers for each count setting (webui/settings.js), true being every one: a person is
# offered those no dearer than their ceiling, and the ceiling itself.
COUNT_CHOICES = {"keep_previous_h5": (0, 1, 2, 3, True), "saved_outputs": (10, 256, 4096, 65536, True)}


def session_settings(data_dir: str) -> Tuple[list, dict]:
    """A person's ``session_settings`` and ``setting_ceilings`` for /api/status: their own keys, and each
    capped key that has a value they may choose, with the server's value as its ``value`` and, where the
    choice is from a list, the values no dearer than it as ``allowed``."""
    from ..launch import gpu as _gpu
    from . import retention as _ret
    gpu_catalog = _gpu.in_tree_catalog()
    ceilings = {}
    for key, ceiling in server_values(data_dir).items():
        if key == "retention":
            try:
                ceilings[key] = {"value": _ret.summary(_ret.coerce(ceiling))}
            except ValueError:          # a record this build cannot read offers nothing
                pass
            continue
        try:
            choices = (VERIFY_MODES if key == "verify_mode" else COUNT_CHOICES[key] if key in COUNT_CHOICES
                       else gpu_catalog.catalog_gpu_types())
        except gpu_catalog.GpuCatalogError:
            choices = ()
        allowed = [v for v in choices if CAPPED_KEYS[key](v, ceiling) is None]
        # a counted ceiling the list lacks (keep 10) is a choice too, as the page lists it (settings.js countOptions)
        if key in COUNT_CHOICES and type(ceiling) is int and ceiling not in [v for v in choices if v is not True]:
            allowed.append(ceiling)
        if allowed:
            ceilings[key] = {"value": ceiling, "allowed": allowed}
    return sorted(PERSONAL_KEYS | set(ceilings)), ceilings


# The serve-kept settings the page offers (webui/settings.js, each spec's ``server`` key). A status
# that names ``session_settings`` lets its caller change only those (serve/status.py), so a list of
# these less the ones the caller may not change shows every other row read-only.
PAGE_SERVER_KEYS = frozenset({"compile_only_arch", "default_boundary", "default_gpu_type",
                              "gpu_keep_warm_s", "history_merge_builds_min", "keep_previous_h5",
                              "keep_previous_h5_max", "library_depth", "retention", "saved_outputs",
                              "sched_default", "verify_mode"})
# The keep-warm window bills the serve's owner and applies to everyone's runs, so only the owner
# changes it (principal.owns_gpu_pool). It is also the one setting a public serve lets its owner save.
KEEP_WARM_KEY = "gpu_keep_warm_s"
# The default GPU and KernelBox choose where every run that names neither goes, and the pool the
# owner's window keeps warm, so only the owner changes those too.
DEFAULT_POOL_KEYS = ("default_boundary", "default_gpu_type")
# The ceiling on each person's "Keep previous H5" is the owner's disk, so only the owner changes it.
OWNER_KEYS = frozenset({KEEP_WARM_KEY, *DEFAULT_POOL_KEYS, "keep_previous_h5_max"})


def _watch_kernels(srv, reg, wid: str) -> list:
    """The kernels a watched file's sync may write: the watch's own kernel, and the kernel whose
    work dir holds the file."""
    got = reg.watched(wid)
    workdir = getattr(srv, "workdir", None)
    if got is None or not workdir:
        return []
    path, name = got
    names = [name]
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(workdir))
    if os.sep in rel and rel.split(os.sep, 1)[0] not in (os.curdir, os.pardir):
        names.append(rel.split(os.sep, 1)[0])
    from ..items import family
    from .validate import _sanitize_name
    out = {_sanitize_name(n) for n in names if isinstance(n, str) and n}
    return sorted(n for n in out if n and family.kernel_ok(n))


def _watch_sync(srv, reg, body: dict, actor) -> Tuple[int, dict]:
    """A watched file's sync. One that writes holds the families of the kernels it may write
    (:func:`_watch_kernels`) across the write and marks them person_touched before and after it
    (serve/kernel_marks.py), so no kernel is deleted and made again unmarked in between. It waits
    for those families at most the watch's own sync bound (watch.SYNC_WAIT_S), not the whole of a
    kernel_new or delete that holds one: then it writes nothing and answers 409 ``kernel_busy``,
    which the page takes as a conflict that its next read settles (filewatch.js:replaceDisk). Its
    check, write and re-check hold those kernels' source locks (items.heads.source_lock), which a
    build takes only for its own writes, so the two are ordered and the save waits for no compile."""
    wid = str(body.get("id") or "")
    if body.get("text") is None or not getattr(srv, "data_dir", None):
        return reg.sync(wid, body.get("expected"), body.get("text"))
    from .. import items
    from .kernel_marks import note_person
    from .watch import SYNC_WAIT_S
    names = _watch_kernels(srv, reg, wid)
    try:
        with items.family.hold(srv.data_dir, names, what="watch_sync", wait_s=SYNC_WAIT_S):
            note_person(srv.workdir, srv.data_dir, names, "watch_sync", actor)
            reply = reg.sync(wid, body.get("expected"), body.get("text"),
                             write_lock=lambda: items.heads.source_lock(srv.data_dir, names))
            note_person(srv.workdir, srv.data_dir, names, "watch_sync", actor)
            return reply
    except items.ItemError as e:
        from .op_worker import _op_refusal
        return _op_refusal(e)


def _settings_update(handler, body: dict) -> Tuple[int, dict]:
    """POST /api/settings: validate every key, check the principal, then save.  Settings
    change live server state, so this runs in the main process, not an op worker."""
    srv = handler.server
    # the settings are the serve's, kept in the root workspace (PERSONAL_RETENTION.md 6): under
    # retention personal only an admin, who works there, may change them, but for the person's own
    # settings (PERSONAL_KEYS), which their workspace keeps, and the capped ones (CAPPED_KEYS), which it
    # keeps while they cost no more than the server's
    person = getattr(srv, "personal_client", lambda: False)()
    if person and not (body and set(body) <= PERSONAL_KEYS | set(CAPPED_KEYS)):
        return _admin_required("only an admin may change this serve's settings; each person's own "
                               "workspace keeps the defaults")
    actor = getattr(handler, "_actor", "unknown")
    if KEEP_WARM_KEY in body and not owns_gpu_pool(srv, actor):
        return _not_principal("only this server's owner may change the GPU keep-warm window, because "
                              "its idle time is billed to the owner and it applies to everyone's runs "
                              f"— this request's principal is {actor}")
    # a person's own default GPU is capped instead (CAPPED_KEYS): it moves only their own runs
    moves = [k for k in DEFAULT_POOL_KEYS if k in body and not (person and k in CAPPED_KEYS)]
    if moves and not owns_gpu_pool(srv, actor):
        return _not_principal(f"only this server's owner may change {' and '.join(moves)}, because "
                              "every run that names no GPU or KernelBox goes there and so does the "
                              "owner's keep-warm window; a run may still name its own — this "
                              f"request's principal is {actor}")
    # A public serve keeps no shared settings, and its door lets only the owner through to here
    # (handler.py, page_surface.PUBLIC_OWNER_POSTS), for the keep-warm window alone, or for the ceiling
    # on each person's "Keep previous H5" alone, which only the owner may set (anyone else gets the same
    # refusal as before that key was admitted).
    from . import run_h5 as _run_h5
    owner_ceiling = (set(body) == {_run_h5.KEEP_PREVIOUS_MAX_SETTING} and owns_gpu_pool(srv, actor))
    if (getattr(srv, "public", False) and not getattr(srv, "personal_client", lambda: False)()
            and not getattr(handler, "_via_mcp", False) and set(body) != {KEEP_WARM_KEY}
            and not owner_ceiling):
        from .page_surface import public_post_refusal
        return 403, public_post_refusal()
    if _run_h5.KEEP_PREVIOUS_MAX_SETTING in body and not owns_gpu_pool(srv, actor):
        return _not_principal(f"only this server's owner may change {_run_h5.KEEP_PREVIOUS_MAX_SETTING} (the "
                              "most previous runs' .h5 each person may keep), because the disk is the "
                              f"owner's — this request's principal is {actor}")
    # null clears a GPU setting, which a cpu-only server allows: a GPU saved before the switch
    # would otherwise keep choosing the build arch. 0 or false is a setting ("off"), so it is
    # refused like any other value.
    gpu_keys = sorted(k for k in _GPU_SETTING_KEYS if k in body and body[k] is not None)
    if gpu_keys and getattr(srv, "cpu_only", False):
        return 403, dict(_serve_mode.refusal(f"the GPU setting {', '.join(gpu_keys)}",
                                             code=_serve_mode.CPU_ONLY_CODE), stage="cpu_only")
    gt = body.get("default_gpu_type")
    if gt is not None and (not isinstance(gt, str) or not gt.strip() or len(gt) > 64):
        return _bad_request("'default_gpu_type' must be a short non-empty string "
                            "(a catalog gpu_type) or null to clear")
    # `default_boundary` switches where runs go; `boundary` names which server a posted
    # default_gpu_type is for (docs/GPU_BACKENDS.md)
    db = body.get("default_boundary")
    if "default_boundary" in body and db is not None:
        bad = _boundary_name_refusal(srv, db, "'default_boundary' must be a defined "
                                              "boundary name, or null to clear")
        if bad is not None:
            return bad
    tb = body.get("boundary")
    if tb is not None:
        bad = _boundary_name_refusal(srv, tb, "'boundary' must be a defined boundary name")
        if bad is not None:
            return bad
    target_b = tb if isinstance(tb, str) and tb else (
        (db or None) if "default_boundary" in body else srv.default_boundary)
    tlp = body.get("trust_local_python")
    if "trust_local_python" in body and tlp is not None and (
            not isinstance(tlp, str)
            or tlp.strip().lower() not in providers.TRUST_LEVELS):
        return _bad_request("'trust_local_python' must be one of "
                            f"{'/'.join(providers.TRUST_LEVELS)}, or null to reset to the default")
    from . import history_merge as _hmerge
    hmv = body.get(_hmerge.SETTING)
    if _hmerge.SETTING in body and hmv is not None:
        try:
            hmv = _hmerge.coerce(hmv)
        except ValueError as e:
            return _bad_request(str(e), "bad_request")
    kph = body.get(_run_h5.KEEP_PREVIOUS_SETTING)
    for key, coerce in ((_run_h5.KEEP_PREVIOUS_SETTING, _run_h5.coerce_keep_previous),
                        (_run_h5.KEEP_PREVIOUS_MAX_SETTING, _run_h5.coerce_keep_previous_max),
                        (_run_h5.SAVED_OUTPUTS_SETTING, _run_h5.coerce_saved_outputs)):
        if body.get(key) is not None:
            try:
                coerce(body[key])
            except ValueError as e:
                return _bad_request(str(e), "bad_request")
    from .. import library_sources as _libsrc
    for key, coerce in ((_libsrc.DEPTH_SETTING, _libsrc.coerce_depth),
                        (_libsrc.OWNER_ONLY_SETTING, _libsrc.coerce_owner_only)):
        if body.get(key) is not None:
            try:
                body[key] = coerce(body[key])
            except ValueError as e:
                return _bad_request(str(e), "bad_request")
    from . import retention as _ret
    rtn = body.get(_ret.SETTING)
    if _ret.SETTING in body and rtn is not None:
        # a change to the stored policy: a key set to null goes back to its default
        try:
            if not isinstance(rtn, dict):
                raise ValueError(f"'{_ret.SETTING}' must be an object: the keys to change "
                                 "(null puts one back to its default)")
            _ret.coerce(_ret.merged(_ret.stored(srv.data_dir), rtn))
        except ValueError as e:
            return _bad_request(str(e), "bad_request")
    if isinstance(rtn, dict) and isinstance(rtn.get("targets"), dict) \
            and not getattr(handler, "_via_mcp", False):
        # a person's retention override of a kernel is their say about it (serve/kernel_marks.py)
        from . import kernel_marks
        kernel_marks.note_person(srv.workdir, srv.data_dir, list(rtn["targets"]), "settings",
                                 getattr(handler, "_actor", None))
    from . import sched_setting as _sched
    sdv = body.get(_sched.SETTING)
    if _sched.SETTING in body:
        try:
            sdv = _sched.coerce(sdv)        # canonical, or None for the built-in default
        except ValueError as e:
            return _bad_request(str(e), "sched_mode")
    coa = body.get("compile_only_arch")
    if "compile_only_arch" in body and coa is not None:
        if canonical_compile_arch(coa) is None:
            return _bad_request(f"'compile_only_arch' {coa!r} must be one of "
                                f"{compile_arches_text()}, or null for off", "bad_request")
        coa = canonical_compile_arch(coa)
    vm = body.get("verify_mode")
    if "verify_mode" in body and vm is not None and vm not in VERIFY_MODES:
        return _bad_request("'verify_mode' must be one of "
                            f"{'/'.join(VERIFY_MODES)}, or null to reset to 'full'")
    kw_s = body.get("gpu_keep_warm_s")
    # KernelBox's range, refused by name rather than clamped (math.isfinite first: int(inf) raises)
    if "gpu_keep_warm_s" in body and kw_s is not None and (
            isinstance(kw_s, bool)
            or not isinstance(kw_s, (int, float))
            or not math.isfinite(kw_s)
            or float(kw_s) != int(kw_s)
            or not KEEP_WARM_MIN_S <= int(kw_s) <= KEEP_WARM_MAX_S):
        return _bad_request("'gpu_keep_warm_s' must be an integer number of seconds from "
                            f"{KEEP_WARM_MIN_S} to {KEEP_WARM_MAX_S} (0 and 1 let the GPU go "
                            "right after each run), or null for the boundary's own window; "
                            f"got {kw_s!r}", "gpu_keep_warm_s_out_of_range")
    # trust.local_python gates host python, so only the principal it protects may move it
    # (as providers.require_local_python and /api/plan_trust): an agent that could POST
    # trust=always would grant its own saved plans.  _from_loopback is defence in depth;
    # resolve_actor already answers human:local only for a loopback client.
    if "trust_local_python" in body and not (
            actor == "human:local" and getattr(handler, "_from_loopback", False)):
        return _not_principal("only the local human on a loopback connection may change "
                              f"trust.local_python — this request's principal is {actor}")
    if _hmerge.SETTING in body and not str(actor).startswith("human:"):
        return _not_principal(f"only a human may change {_hmerge.SETTING} (Merge builds within N "
                              f"minutes) — this request's principal is {actor}")
    if _ret.SETTING in body and not str(actor).startswith("human:"):
        return _not_principal(f"only a human may change {_ret.SETTING} (which versions are "
                              f"deleted, and when) — this request's principal is {actor}")
    if _sched.SETTING in body and not str(actor).startswith("human:"):
        return _not_principal(f"only a human may change {_sched.SETTING} (the scheduling preset every "
                              f"build and edit of this serve uses when it names none) — this request's "
                              f"principal is {actor}")
    if _run_h5.KEEP_PREVIOUS_SETTING in body and not str(actor).startswith("human:"):
        return _not_principal(f"only a human may change {_run_h5.KEEP_PREVIOUS_SETTING} (whether "
                              f"older runs' .h5 files are kept) — this request's principal is {actor}")
    if _run_h5.SAVED_OUTPUTS_SETTING in body and not str(actor).startswith("human:"):
        return _not_principal(f"only a human may change {_run_h5.SAVED_OUTPUTS_SETTING} (how many values "
                              f"of each output a run's .h5 keeps) — this request's principal is {actor}")
    # a person's capped keys (CAPPED_KEYS): checked here, before the live catalog below, and again under
    # capped_settings_lock with the write
    capped = bool(person and set(body) & set(CAPPED_KEYS))
    follow_gpu = None
    if capped:
        refusal, _, follow_gpu = _capped_save(srv, body, vm, gt, rtn)
        if refusal:
            return refusal
    own_gpu = capped and "default_gpu_type" in body and not follow_gpu   # one their token must name
    if isinstance(gt, str) and (own_gpu or not person):
        # Checked against the target boundary's live catalog, selectable entries only (a
        # dedicated box lists every GPU but runs one), which is what this caller's token may
        # name for a run.  A down boundary is accepted, since the run validates gpu_type
        # server-side, but for a person's own GPU, which must be one their token may name, on a
        # fresh probe rather than one cached from before a change of their token.
        # UNNAMED pins the single-boundary path.
        from .. import kbox_client
        try:
            with _mcp.using(target_b or _mcp.UNNAMED):
                cat = (kbox_client.gpu_catalog(live=True, fresh=True) if own_gpu
                       else kbox_client.gpu_catalog(live=True))
            labels = {g.get("gpu_type") for g in cat.get("gpus", [])
                      if g.get("selectable") is not False}
            # Labels match case-insensitively, as KernelBox reads them, and a listed one saves in the
            # catalog's spelling. An old "H100!" passes as the "H100" it names now, saved as typed, only
            # where this catalog lists no "H100!" at all (kbox_shapes.py listed_label), so a closed
            # strict pool on an older KernelBox still refuses.
            from ..launch.gpu import listed_label
            spelled = {str(x).upper(): x for x in labels if x}
            listed = {str(g.get("gpu_type")).upper() for g in cat.get("gpus", []) if g.get("gpu_type")}
            want = gt.strip().upper()
            if want in spelled:
                gt = spelled[want]
            elif want in listed or listed_label(labels, gt.strip()) is None:
                return _bad_request(f"'default_gpu_type' {gt.strip()!r} is not a selectable "
                                    f"catalog GPU type {sorted(x for x in labels if x)}"
                                    + (f" on boundary {target_b!r}" if target_b else ""))
        except kbox_client.KboxMcpError:
            if own_gpu:
                return _admin_required("the GPU server's catalog did not answer, so this serve cannot check "
                                       f"that you may run on {gt.strip()}; try again", hint=None)
    saved = None        # the keep-warm pool before and after this save (server.py:KeepWarmSave)
    try:
        # a push from the root (personal_backend.apply_settings) takes the same lock, so no lower ceiling
        # lands between this second check of a person's capped keys and their write
        with srv.capped_settings_lock if capped else contextlib.nullcontext():
            if capped:
                refusal, values, _ = _capped_save(srv, body, vm, gt, rtn, follow_gpu)
                if refusal:
                    return refusal
                vm, gt, rtn = values["verify_mode"], values["default_gpu_type"], values[_ret.SETTING]
                if _run_h5.SAVED_OUTPUTS_SETTING in body:
                    body = dict(body, saved_outputs=values["saved_outputs"])
            kw = {}
            if "default_boundary" in body:
                kw["default_boundary"] = db or None
            if "default_gpu_type" in body:
                kw["gpu_type"] = gt.strip() if isinstance(gt, str) else None
                # the target the validation used: a concurrent switch may move the default
                kw["boundary"] = target_b or srv._bkey()
            if "gpu_keep_warm_s" in body:
                kw["gpu_keep_warm_s"] = int(kw_s) if kw_s is not None else None
            if "trust_local_python" in body:
                kw["trust_local_python"] = tlp.strip().lower() if tlp is not None else None
            if "verify_mode" in body:
                kw["verify_mode"] = vm
            if "compile_only_arch" in body:
                kw["compile_only_arch"] = coa
            if _hmerge.SETTING in body:
                kw["history_merge_builds_min"] = hmv
            if _run_h5.KEEP_PREVIOUS_SETTING in body:
                kw["keep_previous_h5"] = kph
            for key in (_run_h5.KEEP_PREVIOUS_MAX_SETTING, _run_h5.SAVED_OUTPUTS_SETTING):
                if key in body:
                    kw[key] = body[key]
            for key in (_libsrc.DEPTH_SETTING, _libsrc.OWNER_ONLY_SETTING):
                if key in body:
                    kw[key] = body[key]
            if _sched.SETTING in body:
                kw["sched_default"] = sdv
            if _ret.SETTING in body:
                kw["retention"] = rtn
                kw["retention_by_person"] = not getattr(handler, "_via_mcp", False)
            if kw:
                print(f"[settings] {actor}: {sorted(kw)}", file=sys.stderr, flush=True)
                if set(body) == {"gpu_keep_warm_s"}:
                    # the window alone, so no other setting is written from memory (a one-off --gpu-type)
                    saved = srv.save_keep_warm(kw["gpu_keep_warm_s"])
                else:
                    saved = srv.update_settings(**kw)
                if "gpu_keep_warm_s" in kw:
                    srv.gpu_keep_warm_notice = None    # a window chosen now: the moved one's line goes
    except _ret.PolicyRefused as e:     # the retention check under the lock
        return _not_principal(str(e))
    except Exception as e:      # incl. a failed store mirror: closed
        return 500, {"ok": False, "stage": "persist", "error": f"settings write failed: {e}"}
    # the keep-warm window lives on the pool of the default GPU: push it when either moved, or
    # when the window was saved (server.py:push_saved_keep_warm), from the pair this save read
    # and wrote, so a save landing before or after it never moves, hides or invents a push.
    # Only the owner moves either default (the check above), so no one else changes what the
    # owner pays to keep warm.
    kw_saved = "gpu_keep_warm_s" in body
    moved = "default_gpu_type" in body or "default_boundary" in body
    apply = None
    if getattr(srv, "cpu_only", False) or person:
        # no pool to push to or reset; a person's serve pushes none, because the window is the owner's
        # and lives on the owner's pool, which a person's own default GPU must never reset or warm
        kw_saved = moved = False
    if saved is not None and (kw_saved or moved):
        apply = srv.push_saved_keep_warm(saved, moved=moved, window_saved=kw_saved)
    if moved and apply is None:
        srv.gpu_warm_last = None             # the last push was another pool's
    payload = handler._settings_payload()
    if apply is not None:
        payload["gpu_warm_apply"] = apply
    return 200, payload


# an artifact name, as a phased build's fast view is named (names._sanitize_name's alphabet)
_WATCH_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,255}")


_front_reference_lock = threading.Lock()
_front_reference_logged = False


def _front_sass_reference(srv, reason: str) -> bytes:
    """Concurrent first requests wait for one build. Only this front holds the result."""
    global _front_reference_logged
    with _front_reference_lock:
        if getattr(srv, "in_memory_sass_reference", None) is None:
            srv.in_memory_sass_reference = reference_file.build_json()
            if not _front_reference_logged:
                print(f"[serve] The prebuilt inline SASS reference.json was {reason}, "
                      "so the front built the reference in memory.", file=sys.stderr, flush=True)
                _front_reference_logged = True
        return srv.in_memory_sass_reference


def inline_sass_reference_json(srv) -> bytes:
    """The release's bytes for the page, the JSON and text routes and the MCP help topic."""
    try:
        return read_sass_reference(reference_file.PATH, geteuid())
    except OSError as exc:
        # a person's own (jailed) serve never builds it; every process that serves no one person (the people's
        # front, a shared keyed or public serve, an owner's local serve) builds it in its own memory, writing nothing
        if srv.person is not None:
            raise
        reason = "missing" if isinstance(exc, FileNotFoundError) else f"refused ({exc.strerror or exc})"
        return _front_sass_reference(srv, reason)


def inline_sass_reference_unavailable() -> Tuple[int, dict]:
    from .validate import refuse
    return refuse(503, "environment", "inline_sass_reference_unavailable",
                  "This install's inline SASS reference is missing or unreadable.")


class ApiRoutesMixin:
    """The routes of LiveHandler that are not op-table ops."""
    _GET_ROUTES = {
        "/api/profile_report": "_profile_report",
        "/api/store_export": "_store_export_download",
        "/api/h5web/bundle.js": "_serve_h5web_asset",
        "/api/h5web/bundle.css": "_serve_h5web_asset",
        "/api/h5_raw": "_h5_raw",
        "/api/ktime_marks": "_ktime_marks_get",
        "/api/drafts": "_drafts_get",
        "/api/import_ir": "_import_ir_get",
        "/api/import_events": "_import_events_get",
        "/api/activity": "_activity_get",
        "/api/artifact_slice": "_artifact_slice_get",
        "/api/build_watch": "_build_watch_get",
        "/api/inline_sass_reference": "_inline_sass_reference_get",
        "/api/inline_sass_reference.js": "_inline_sass_reference_get",
        "/api/inline_sass_reference.txt": "_inline_sass_reference_get",
        "/api/plan_keys": "_plan_keys_get",
        "/api/share": "_share_route",
    }
    # routes named by a path prefix, the rest of the path being their argument
    _GET_PREFIX_ROUTES = {
        "/api/version/": "_version_route",
        "/api/share/": "_share_route",
    }
    # served from memory by _get_json; a failure is a 500 JSON with the trace in the op log
    _GET_JSON_ROUTES = {
        "/api/status": "_status_get",
        "/api/lanes": "_lanes_get",
        "/api/gpu_queue": "_gpu_queue_get",
        "/api/patches": "_patches_get",
        "/api/versions": "_versions_get",
        "/api/settings": "_settings_get",
        "/api/boundary": "_boundary_get",
        "/api/ops": "_ops_get",
        "/api/gpu_warm": "_gpu_warm_get",
        "/api/subjects": "_subjects_get",
        "/api/watch": "_watch_get",
        "/api/kernel_open": "_kernel_open_get",
    }
    _VERSION_RESOURCES = ("cubin", "source", "plan", "artifact")
    _H5_RAW_MAX = h5x._MAX_RAW_BYTES

    def _query(self, **kw) -> dict:
        return parse_qs(urlsplit(self.path).query, **kw)

    def _send_download(self, stream, filename: str) -> None:
        """Send a binary file a MiB at a time, so a large one never sits in memory."""
        nbytes = stream.seek(0, os.SEEK_END)
        stream.seek(0)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(nbytes))
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        try:
            shutil.copyfileobj(stream, self.wfile, 1 << 20)
        except OSError:
            pass                               # client went away mid-stream

    def _kbox_link_get(self) -> bool:
        """The install cell for "My Modal GPU" and the KernelBox bundle it fetches
        (serve/kbox_link.py); False for any other path. Neither needs a session or a job. The cell
        is for signed-in people only, because it names the bundle's path, and the bundle is served
        only at that exact path.
        Decided on the request's own path, before any decoding, so only the exact spelling of a
        name is served."""
        from . import kbox_link
        raw = self.path
        if raw.split("?", 1)[0] == kbox_link.CELL_PATH:
            self._send_json(*kbox_link.cell_reply(self._door_actor()))
            return True
        if not raw.startswith(kbox_link.BUNDLE_PREFIX):
            return False
        script = kbox_link.script_bytes(raw)
        data = script if script is not None else kbox_link.bundle_bytes(raw)
        if data is None:
            self.send_error(404, "File not found")
            return True
        self.send_response(200)
        self.send_header("Content-Type", "text/x-python; charset=utf-8" if script is not None
                         else "application/gzip")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "public, max-age=31536000, immutable")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(data)
        except OSError:
            pass                               # client went away mid-stream
        return True

    # The H5 pane's prebuilt @h5web/app bundle lives in the torchgraph sibling
    # (KSCOPE_H5WEB_BUNDLE_DIR overrides).  Without it the UI falls back to the CDN.
    @staticmethod
    def _h5web_bundle_dir():
        env = os.environ.get("KSCOPE_H5WEB_BUNDLE_DIR", "").strip()
        cands = [env] if env else []
        here = os.path.dirname(os.path.abspath(__file__))
        for base in (here, os.getcwd()):
            d = base
            for _ in range(8):
                cands.append(os.path.join(d, "torchgraph", "torch_graph", "h5web_bundle"))
                nd = os.path.dirname(d)
                if nd == d:
                    break
                d = nd
        for c in cands:
            if c and os.path.isfile(os.path.join(c, "h5web_bundle.js")):
                return c
        return None

    def _serve_h5web_asset(self) -> None:
        d = self._h5web_bundle_dir()
        js = self.path.split("?", 1)[0].endswith(".js")
        fn = "h5web_bundle.js" if js else "h5web_styles.css"
        if d is None:
            self._send_json(404, {
                "ok": False, "stage": "environment", "error": "H5Web bundle not found — set "
                         "KSCOPE_H5WEB_BUNDLE_DIR to torchgraph/torch_graph/"
                         "h5web_bundle"})
            return
        try:
            with open_served_file(os.path.join(d, fn)) as f:
                data = f.read()
        except OSError as e:
            self._send_json(500, {"ok": False, "stage": "environment",
                                  "error": f"H5Web bundle unreadable: {e}"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/javascript; charset=utf-8" if js
                         else "text/css; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=86400")
        self.end_headers()
        self.wfile.write(data)

    def _inline_sass_reference_get(self) -> None:
        """The inline SASS reference (inline_sass/reference.py), built from the engine's own tables: JSON at
        /api/inline_sass_reference, the agent text at .txt, and at .js the same data as ``window.KSassRef``
        for the reference page (webui/sassref.html), which loads it as a script so that it draws once. It
        describes the install, not a session, so every mode answers it alike."""
        path = self.path.split("?", 1)[0]
        try:
            body = inline_sass_reference_json(self.server)
        except OSError:
            self._send_json(*inline_sass_reference_unavailable())
            return
        if path.endswith(".txt"):
            from ..inline_sass import reference
            data, ctype = reference.agent_text(json.loads(body)).encode(), "text/plain; charset=utf-8"
        elif path.endswith(".js"):
            data, ctype = b"window.KSassRef = " + body + b";\n", "text/javascript; charset=utf-8"
        else:
            data, ctype = body, "application/json"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _h5_raw(self) -> None:
        """GET /api/h5_raw?path=[&run_id=][&display=1]: the confined bytes of one data file the explorer
        reads (.h5, .hdf5, .pt or .pth, never a hidden one: h5x.raw_refusal), for h5wasm to parse
        client-side.  Same roots and gate order as every h5 op.  display=1 (the H5 Explorer's
        H5Web) answers the copy H5Web can draw (h5display.display_copy: 16-bit floats as float32, raw
        bytes as hex) of a plain file, within the same cap; without it, and for any other file, the stored
        bytes go, byte for byte (a download, an agent's h5py)."""
        from .h5_ops import _confined
        q = self._query()
        rel = (q.get("path") or [""])[0]
        # the run the caller named: a file replaced since it was listed is refused, not
        # saved under the wrong run's name
        want_rid = (q.get("run_id") or [""])[0]
        if want_rid and not re.fullmatch(r"rn_[0-9a-f]{24}", want_rid):
            self._send_json(400, {"ok": False, "stage": "request",
                                  "error": "'run_id' must be a run id (rn_ + 24 hex)"})
            return
        cfg = self.server._op_config()
        rp, err = _confined(cfg, "path", rel, want="file")
        if err is not None:
            self._send_json(err[0], err[1])
            return
        from ..launch.roots import allowed_roots
        why = h5x.raw_refusal(rp, allowed_roots(cfg))
        if why is not None:
            self._send_json(400, {"ok": False, "stage": "request", "code": "not_a_data_file",
                                  "error": f"'path' {rel!r}: {why}"})
            return
        try:
            size = os.path.getsize(rp)
            if size > self._H5_RAW_MAX:
                self._send_json(400, {
                    "ok": False, "stage": "request",
                    "error": f"{rel!r} is {size} bytes; /api/h5_raw caps at "
                             f"{self._H5_RAW_MAX} (use /api/h5_slice for windows of huge files)"})
                return
        except OSError as e:
            self._send_json(500, {"ok": False, "stage": "io", "error": f"unreadable: {e}"})
            return
        if (q.get("display") or [""])[0] == "1" and self._h5_raw_display(rp, rel, want_rid):
            return
        # Streamed from one open file a MiB at a time, never read whole: the cap follows the readback
        # budget (h5x._MAX_RAW_BYTES), so a file can be most of a GiB.
        try:
            f = open_served_file(rp)
        except OSError as e:
            self._send_json(500, {"ok": False, "stage": "io", "error": f"unreadable: {e}"})
            return
        with f:
            if want_rid:
                got = None                         # read from this open file, not the path again
                try:
                    import h5py
                    with h5py.File(f, "r") as hf:
                        v = hf.attrs.get("run_id")
                        got = v.decode() if isinstance(v, bytes) else (None if v is None else str(v))
                except Exception:                      # noqa: BLE001
                    got = None
                if got != want_rid:
                    self._h5_run_changed(rel, got, want_rid)
                    return
            try:
                f.seek(0)
                nbytes = os.fstat(f.fileno()).st_size
            except OSError as e:
                self._send_json(500, {"ok": False, "stage": "io", "error": f"unreadable: {e}"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-hdf5")
            self.send_header("Content-Length", str(nbytes))
            self.end_headers()
            try:
                shutil.copyfileobj(f, self.wfile, 1 << 20)
            except OSError:
                pass                               # client went away mid-stream

    def _h5_run_changed(self, rel: str, got, want_rid: str) -> None:
        self._send_json(409, {
            "ok": False, "stage": "request", "code": "run_changed",
            "error": f"{rel!r} now holds run {got or '(none)'}, not {want_rid}: the file "
                     "changed since it was listed — refresh the H5 list"})

    def _h5_raw_display(self, rp: str, rel: str, want_rid: str) -> bool:
        """Answer /api/h5_raw's display copy of ``rp`` and say True; False when the stored bytes are
        the answer (nothing to change, or a copy that failed, which H5Web then shows as before). The
        copy is an unnamed temp file in the workdir, streamed a MiB at a time and gone once closed."""
        from ..h5display import display_copy
        from .usage import disk_low
        if getattr(self.server, "usage", None) is not None and disk_low(self.server.data_dir):
            return False                             # no copy on a person's nearly full disk
        try:
            made = display_copy(rp, self.server._op_config().workdir)
        except Exception as e:                       # noqa: BLE001
            sys.stderr.write(f"[serve] h5_raw: no display copy of {rel!r}, sent as stored: "
                             f"{type(e).__name__}: {e}\n")
            return False
        if made is None:
            return False
        tf, nbytes, got = made
        with tf:
            if want_rid and got != want_rid:
                self._h5_run_changed(rel, got, want_rid)
                return True
            self.send_response(200)
            self.send_header("Content-Type", "application/x-hdf5")
            self.send_header("Content-Length", str(nbytes))
            self.end_headers()
            shutil.copyfileobj(tf, self.wfile, 1 << 20)
        return True

    def _profile_report(self) -> None:
        """GET /api/profile_report?run_id=: a stored profile's .ncu-rep as a download."""
        from .profile_read_ops import resolve_profile_report
        res = resolve_profile_report(self.server._op_config(), self._query())
        if res.get("ok") is not True:
            self._send_json(res.pop("_code", 404), res)
            return
        self._send_download(io.BytesIO(res["data"]), res["filename"])

    def _store_export_download(self) -> None:
        """GET /api/store_export: the workspace as one .kscopepack; POST it to
        /api/store_import on another serve to add its kernels there."""
        from .store_ops import export_pack_file
        from .usage import disk_low_refusal
        # the pack is a second copy of the whole workspace, written beside it
        low = None if getattr(self.server, "usage", None) is None else disk_low_refusal(
            self.server.data_dir, "store_export")
        if low is not None:
            self._send_json(*low)
            return
        try:
            fname, pack = export_pack_file(self.server.data_dir, self.server.workdir)
        except Exception as e:
            self._send_json(500, {"ok": False, "stage": "export",
                                  "error": f"{type(e).__name__}: {e}"})
            return
        with pack:
            self._send_download(pack, fname)

    def _ktime_marks_get(self) -> None:
        """GET /api/ktime_marks?name=&function=[&patch_id=]: the op's `list`, through the
        same dispatch.  Every query key reaches the op, so a misspelt one refuses there."""
        q = self._query(keep_blank_values=True)
        body = {k: v[0] for k, v in q.items() if v and v[0] != ""}
        if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
            # another site's page can send this GET too; it reads marks but starts no worker
            body.pop("prewarm", None)
        if body.setdefault("op", "list") != "list":
            self._send_json(405, {"ok": False, "stage": "request", "code": "bad_request",
                                  "error": "GET /api/ktime_marks lists; "
                                           f"op {body['op']!r} is a POST"})
            return
        self._resolve_principal("/api/ktime_marks")
        try:
            self._run_locked("ktime_marks", body)
        except Exception as e:                 # JSON, never HTML
            self._send_internal_error("ktime_marks", e)

    def _plan_keys_get(self) -> None:
        """GET /api/plan_keys: every launch plan key for an agent (serve/plan_keys.py), as Markdown, or as
        JSON with ?format=json. It reads no session and no user data, so every serve answers it alike."""
        from . import plan_keys
        fmt = (self._query().get("format") or ["markdown"])[0]
        if fmt == "json":
            self._send_json(200, plan_keys.reference())
        elif fmt == "markdown":
            self._send_bytes(plan_keys.markdown().encode("utf-8"), "text/markdown; charset=utf-8")
        else:
            self._send_json(400, {"ok": False, "stage": "request", "code": "bad_request",
                                  "error": f"format {fmt!r}: GET /api/plan_keys answers markdown or json",
                                  "hint": "GET /api/plan_keys?format=json"})

    def _drafts_get(self) -> None:
        from . import drafts as _drafts
        self._send_json(*_drafts.listing(
            self.server.data_dir, self._request_actor(),
            (self._query().get("name") or [""])[0]))

    # Imported DSL binaries (serve/import_ops.py): a sidecar read and the follow-rebuilds
    # long-poll, answered in this thread like /api/watch.
    def _import_ir_get(self) -> None:
        q = self._query()
        one = lambda k: (q.get(k) or [""])[0]  # noqa: E731
        self._send_json(*_import_ops.ir_payload(
            self.server.workdir, self.server.data_dir, one("name"),
            one("stage"), one("version") or None))

    def _import_events_get(self) -> None:
        q = self._query()
        try:
            # no ?since= is a follower's first call: it gets the cursor only
            since = int((q.get("since") or [""])[0]) if "since" in q else None
            wait = float((q.get("wait") or ["0"])[0])
        except ValueError:
            self._send_json(*_bad_request("?since= must be an integer and ?wait= a "
                                          "number of seconds", "bad_request"))
            return
        self._send_json(200, _import_ops.events_payload(
            self.server.data_dir, since, wait, (q.get("name") or [""])[0] or None,
            gone=self._serve_closing))

    def _serve_closing(self) -> bool:
        """The serve is closing (server.py:LiveServer._shut_connections), so a long poll ends now
        rather than holding the close for its whole wait. A client that left on its own is not
        guessed at: a half-closed client can still be reading its reply."""
        return bool(getattr(self.server, "_conns_closed", False))

    def _activity_get(self) -> None:
        """?since=<seq>&wait=<s>: the caller's own person's running agent work and newest ids, held up
        to ``wait`` s until they change after ``since`` (serve/activity.py)."""
        from . import activity
        feed = activity.feed_of(self.server)
        if feed is None:
            self._send_json(404, {"ok": False, "stage": "request", "code": "unknown_endpoint",
                                  "error": "this serve keeps no activity feed"})
            return
        q = self._query()
        try:
            since = int((q.get("since") or [""])[0]) if "since" in q else None
            wait = float((q.get("wait") or ["0"])[0])
        except ValueError:
            self._send_json(*_bad_request("?since= must be an integer and ?wait= a "
                                          "number of seconds", "bad_request"))
            return
        reader = activity.person(self._request_actor(), bool(getattr(self.server, "public", False)))
        snapshot = feed.snapshot(reader, since, wait if wait == wait else 0.0, gone=self._serve_closing)
        # a release's countdown, which every open page shows (release_notice.py, webui/releasenotice.js)
        from . import release_notice
        notice = release_notice.field(self.server)
        self._send_json(200, {**snapshot, "boot": release_notice.BOOT, **({"release": notice} if notice else {})})

    def _artifact_slice_get(self) -> None:
        """?name=<file>[&function=][&sections=a,b][&fields=][&rows=lo:hi]; with no function
        and no sections the skeleton (artifact_slice.py)."""
        from . import artifact_slice
        q = self._query()
        one = lambda k: (q.get(k) or [None])[0]  # noqa: E731
        code, body = artifact_slice.slice_body(
            self.server.data_dir, (q.get("name") or [""])[0], one("function"),
            one("sections"), workdir=getattr(self.server, "workdir", None),
            fields=one("fields"), rows=one("rows"))
        self._send_json_bytes(code, body)
        # the pane draws these rows with their pipeline answers: the serve models them now
        if code == 200 and {"split_insns", "flow"} <= set((one("sections") or "").split(",")):
            from . import pipe_ops
            from types import SimpleNamespace
            pipe_ops.prime_slice(SimpleNamespace(workdir=getattr(self.server, "workdir", None),
                                                 data_dir=self.server.data_dir), body, name=one("name"))

    def _build_watch_get(self) -> None:
        """?name=<artifact>&token=<upgrade_token>&have=<seq>[&wait=<s>][&views=0|announce]: held
        until the build's next news after ``have`` (serve/build_watch.py). A whole view answers with
        the fast view's own bytes, headers X-KS-Event: view and X-KS-Seq; anything else with JSON
        {event, seq}. ``views=0`` skips the views; ``views=announce`` answers a view as JSON with
        those headers and no bytes. No MCP tool: an agent reads the upgrade's reply."""
        from . import build_watch
        q = self._query()
        one = lambda k, d="": (q.get(k) or [d])[0]  # noqa: E731
        name, token = one("name"), one("token")
        try:
            have, wait_s = int(one("have", "0")), float(one("wait", "25"))
        except ValueError:
            self._send_json(*_bad_request("?have= must be an integer and ?wait= a number of seconds",
                                          "bad_request"))
            return
        if not (_WATCH_NAME_RE.fullmatch(name) and token and have >= 0):
            self._send_json(*_bad_request("build_watch needs ?name= (an artifact name), ?token= "
                                          "(its upgrade_token) and ?have= (a sequence number, 0 "
                                          "first)", "bad_request"))
            return
        views = one("views", "1")
        if views not in ("1", "0", "announce"):
            self._send_json(*_bad_request("?views= is 1 (a view with its bytes), 0 (no views) or "
                                          "announce (a view without its bytes)", "bad_request"))
            return
        ev = build_watch.wait(name, token, have, wait_s, views=views != "0", gone=self._serve_closing)
        if ev["kind"] == "view" and views == "announce":
            # the page reads its function's slice of the fast view itself; generation names the
            # file now, as the slice's own does, so a view replaced in between is told apart
            try:
                st = os.stat(os.path.join(self.server.data_dir, phased.fast_artifact_file(name)))
                gen = f"{st.st_mtime_ns}:{st.st_size}:{st.st_ino}"
            except OSError:
                gen = None
            out = {k: v for k, v in ev.items() if k != "kind"}
            self._extra_headers = None if gen is None else {"X-KS-Event": "view", "X-KS-Seq": str(ev["seq"])}
            try:
                self._send_json(200, dict(out, ok=True, event="gone") if gen is None
                                else dict(out, ok=True, event="view", generation=gen))
            finally:
                self._extra_headers = None
            return
        if ev["kind"] == "view":
            fast = phased.fast_artifact_file(name)
            path, self.path = self.path, "/data/" + fast
            self._extra_headers = {"X-KS-Event": "view", "X-KS-Seq": str(ev["seq"])}
            try:
                if not self._data_escapes() and self._maybe_serve_data_json("/data/" + fast):
                    return
            finally:
                self._extra_headers = None
                self.path = path
            ev = dict(ev, kind="gone")     # saved since, or replaced: the upgrade's reply has it
        out = {k: v for k, v in ev.items() if k != "kind"}
        self._send_json(200, dict(out, ok=True, event=ev["kind"]))

    def _get_json(self, path: str) -> None:
        try:
            self._send_json(*getattr(self, self._GET_JSON_ROUTES[path])())
        except Exception as e:
            self._send_internal_error(path.rsplit("/", 1)[-1], e)

    def _status_get(self):
        # the signed caller only (own_gpu.relays): a bare loopback caller is no admin's tab, and
        # the shared GPU's queue says "yours" of this viewer's own rows only
        from .gpu_queue_ops import gpu_owner, stuck_gpu_workers, viewer_status
        payload = viewer_status(self)
        # whether the viewer is the deployment's owner (the front door signs its cookie
        # as `owner`): one bool for the console link, never the actor string or a token
        payload["viewer"] = {"owner": self._request_actor() == "human:owner"}
        # the owner's alarm for a KernelBox worker stuck past its kill, to whoever its queue keeps
        # gpu_recovering for (gpu_owner); a person gets only the refusal of the run it holds back
        stuck = stuck_gpu_workers(payload.get("gpu_queue")) if gpu_owner(self) else None
        if stuck:
            payload["stuck_gpu_workers"] = stuck
        return 200, payload

    def _gpu_queue_get(self):
        from .gpu_queue_ops import viewer_queue
        return 200, viewer_queue(self)

    def _lanes_get(self):
        # /api/status's `lanes` from memory, with no KernelBox call and no gate: the
        # hosted studio polls it while a job runs, and the status's gpu_queue kept
        # KernelBox's router awake for the whole job. `upgrades_pending` lists
        # the work dir and stats one marker file per kernel, which stays cheap.
        try:
            # the names whose verify upgrade is outstanding (phased.py's marker): the web
            # UI asks before a read the gate would refuse with a 409, which Chrome logs as
            # an error, and a page reloaded mid-upgrade has no other way to know
            pending = phased.scan_pending(self.server.workdir)
        except OSError:
            pending = None                   # unknown: the reader asks and meets the gate
        from .status import lanes_seen_by
        return 200, {"ok": True, "schema": "lineinfo-split/lanes@1",
                     "lanes": lanes_seen_by(self.server, self.server.lanes_status(), self._request_actor()),
                     "upgrades_pending": pending}

    def _ops_get(self):
        from . import op_schemas
        return 200, {"ok": True, "schema": "kernelscope/ops@1",
                     "ops": op_schemas.catalog(_OPS), "policy": _operation_policy(),
                     "launch_keys": op_schemas.with_shared_docs(op_schemas.LAUNCH_KEYS),
                     "shared_keys": op_schemas.SHARED_KEY_DOCS,
                     "envelope": {"refusal": "{ok: false, stage, code, error, hint?, "
                                             "detail?}; code is what to branch on",
                                  "success": "{ok: true, stage, ...} plus timings and "
                                             "server_ms on every reply"}}

    def _watch_get(self):
        """The file-watch registry and the events after ?since=, held up to ?wait= s.
        ?sync=1 waits instead for the watch thread to check the files once more
        (docs/FILE_WATCH.md)."""
        if getattr(self.server, "personal_client", lambda: False)():
            return 403, {"ok": False, "code": "admin_required",
                         "error": "the host file watch belongs to the studio's owner"}
        q = self._query()
        try:
            since = int((q.get("since") or ["0"])[0])
            wait = float((q.get("wait") or ["0"])[0])
        except ValueError:
            return _bad_request("?since= must be an integer and ?wait= a number of seconds")
        sync = (q.get("sync") or [""])[0] in ("1", "true")
        return 200, self.server.watch.snapshot(since, wait, sync=sync)

    def _kernel_open_get(self):
        """?file=<name>.json (a focus view's <name>.focus-<tok>.json too): a page shows that kernel,
        which the workspace rules count as its activity, so it never falls idle while it is open
        (serve/space_rules.py:note_open)."""
        from ..catalog_heads import kernel_of_file
        from ..items.family import kernel_ok
        from ..versions import alias_kernel
        from . import space_rules
        file = (self._query().get("file") or [None])[0]
        kernel = alias_kernel(file) if kernel_of_file(file) is not None else None
        if kernel is None or not kernel_ok(kernel):
            return _bad_request("?file= names a kernel's artifact, <name>.json")
        # only a kernel of this serve's workspace, which is the only one its pages can show
        from ..items.heads import alive
        noted = alive(self.server.data_dir, kernel)
        if noted:
            space_rules.note_open(self.server.data_dir, kernel)
        return 200, {"ok": True, "noted": noted}

    def _subjects_get(self):
        from ..starting_kernels import default_kernel
        srv = self.server
        query = self._query()
        # ?file=<name>.json: the rows a build of that kernel can change, which the page puts in place of the ones
        # it holds after it builds the kernel on screen (app_nav.js loadSubjectRows), and the rows a boot opens on
        # (bootSubjects). It reads one kernel's rows, so it never waits for the boot catalog scan: a cold serve's
        # first page boots on them while the scan runs, which took 34 s on the live serve. It runs the
        # code a warm serve runs, after the same checks; only a cold memo's read budget may leave a row's function
        # names or doc for a later read, as on any cold read. Its time during the scan goes to the serve's log.
        file = (query.get("file") or [None])[0]
        if file is not None:
            from ..catalog_heads import kernel_of_file
            if kernel_of_file(file) is None:
                return _bad_request("?file= names a kernel's artifact, <name>.json")
            t0, cold = time.monotonic(), srv.subjects.catalog_loading()
            rows = srv.subjects.subjects_payload(file)
            if cold:
                with contextlib.suppress(OSError, ValueError):      # a closed stdout never fails the read
                    print(f"[serve] a kernel's rows answered during the catalog warm-up in "
                          f"{time.monotonic() - t0:.2f} s", flush=True)
            return (200 if rows["ok"] else 409), {**rows, "file": file}
        # ?loading_ok=1: say "loading" rather than wait for the boot catalog scan, with the kernel a first visit
        # opens, so that page boots on that kernel's rows (app.js main). It is the shared example kernel of the
        # code's own manifest (starting_kernels.MANIFEST), never read from a store, so it tells nobody about anyone.
        # While a new person's starting kernels are still being built it names none, and the page waits for the
        # whole list, which says which of them are done (starting_pending, app_nav.js awaitStartingKernel).
        if srv.subjects.catalog_answer_loading((query.get("loading_ok") or [""])[0] in ("1", "true")):
            loading = srv.subjects.catalog_loading_payload("lineinfo-split/subjects@1")
            if not getattr(srv, "starting_pending", False):
                loading["start_kernel"] = default_kernel()
            return 200, loading
        # the kernel a first visit opens, and whether a new person's starting kernels are still
        # being built (starting_kernels.py), for the page alone: the MCP list_kernels tool
        # answers without them
        payload = {**srv.subjects.subjects_payload(), "start_kernel": default_kernel()}
        if getattr(srv, "starting_pending", False):
            payload["starting_pending"] = True
            if getattr(srv, "starting_queued", False):
                payload["starting_queued"] = True
            # the kernels whose every step has ended: the page opens the start kernel once it is one of them,
            # never the bare build its first step lists
            from ..starting_kernels import read_record
            payload["starting_done"] = list((read_record(srv.data_dir) or {}).get("done") or [])
        if getattr(srv, "starting_failed", None):
            payload["starting_failed"] = srv.starting_failed
        if getattr(srv, "person", None) is not None and not payload.get("starting_pending"):
            # the bake this store's starting kernels came from (serve/starting_bake.py), for the release check
            from ..starting_kernels import read_record
            bake = (read_record(srv.data_dir) or {}).get("bake")
            if isinstance(bake, dict):
                payload["starting_bake"] = bake
        # a new person's first open points at the header's target menu (first_open.py)
        from .. import first_open
        hints = first_open.open_hints(srv.data_dir)
        if hints:
            payload["first_open_hints"] = hints        # hint -> the page session that claimed it, or None
        return 200, payload

    def _settings_get(self):
        return 200, self._settings_payload()

    def _gpu_warm_get(self):
        # the GPU chip asks on open and every 20 s while open; Settings' check on a press
        if getattr(self.server, "cpu_only", False):
            return 200, _cpu_only_reply()
        return 200, self._gpu_warm_status()

    def _boundary_get(self):
        """A live probe of the boundary (cached ~30 s; ?force=1 busts it).  ?boundary=
        probes that named boundary instead of the default, to preview a switch."""
        from .. import kbox_client
        if getattr(self.server, "cpu_only", False):
            return 200, _cpu_only_reply()
        q = self._query()
        force = (q.get("force") or ["0"])[0] in ("1", "true")
        want_b = (q.get("boundary") or [""])[0].strip() or None
        bad_b = self.server.boundary_refusal({"boundary": want_b} if want_b else {})
        if bad_b is not None:
            return bad_b
        b = want_b or self.server.default_boundary
        with _mcp.using(want_b):
            payload = dict(kbox_client.probe(force=force))
            payload["boundary"] = _mcp.current_boundary_name()
            payload["endpoint"] = _mcp.endpoint_url()
        if payload.get("ok") is False and payload.get("stage") == "mcp-config":
            # a hosted studio refuses in its own words; rsi_core's ride along
            with _mcp.using(want_b):
                ow = kbox_client.operator_words()
            if ow:
                payload["operator_words"] = ow
        payload["gpu_type"] = self.server.gpu_type_for(b)
        payload.update(self.server.boundary_status())
        from .gpu_queue_ops import sees_layout
        from .status import for_person
        return 200, redact_urls(payload if sees_layout(self) else for_person(payload))

    def _versions_get(self):
        from ..items import ItemError, views
        from ..versions import load_catalog
        try:
            payload = dict(load_catalog(self.server.data_dir))
        except ItemError as e:
            if e.code not in views.BUSY:
                raise
            return views.busy_refusal('the version list', e)
        payload["ok"] = True
        # the mutable aliases, apart from the immutable ids in versions[]
        try:
            kidx = views.document(self.server.data_dir,'index')
            payload["current"] = [
                {k: e.get(k) for k in ("kernel", "file", "arch", "live", "source_sha16")
                 if e.get(k) is not None}
                for e in (kidx.get("kernels") or [])]
        except (OSError, ValueError, TypeError):
            payload["current"] = []
        return 200, payload

    def _patches_get(self):
        nm = (self._query().get("name") or [""])[0]
        if not nm:
            return 400, {"ok": False, "stage": "request", "error": "missing ?name="}
        # The patch stack resets at phase B of a recompile; during an upgrade this GET
        # would report the previous build's stack, and app.js would reinstall it over the
        # fast view.  GETs skip _run_locked, so the phase gate applies here.
        gate = phased.gate_refusal(self.server.workdir, "patch_history", {"name": nm})
        if gate is not None:
            return gate
        patch = (self._query().get("patch") or [""])[0]
        if patch:
            return self.server.patch_mode_diff(nm, patch, (self._query().get("sha") or [""])[0])
        return 200, self.server.patches_status(nm)

    def _send_bytes(self, data: bytes, content_type: str, verdict=None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if verdict is not None:
            self.send_header(VERDICT_HEADER, verdict["header"])
        self.end_headers()
        try:
            self.wfile.write(data)
        except OSError:
            pass                           # client went away mid-stream

    def _share_route(self) -> None:
        """GET /api/share with the link's id in share_store.SHARE_HEADER, as the page reads it, or GET
        /api/share/<id>: a share link's bundle, with its expiry. What a link shows never
        changes, so the browser keeps the reply until the link expires (share_ops.link_headers), each link's apart
        (Vary), and an opening reaches the server once. Only the bundle is served, never the record of who made
        it."""
        from .. import share_store as ss
        from .share_ops import link_headers, off_reason, refused_reply
        off = off_reason(self.server.data_dir)
        if off is not None:
            self._send_json(*off)
            return
        path = self._decoded_path(self.path)
        sid = self.headers.get(ss.SHARE_HEADER, "") if path == "/api/share" else path[len("/api/share/"):]
        if not ss.valid_id(sid):
            self._send_json(400, {"ok": False, "stage": "request", "code": "bad_share_id",
                                  "error": "a share id is 43 base64url characters"})
            return
        try:
            got = ss.ShareStore(ss.share_dir()).get(sid)
        except ss.ShareRefused as e:
            self._send_json(*refused_reply(e))
            return
        except OSError as e:
            self._send_json(500, {"ok": False, "stage": "persist", "code": "share_store_failed",
                                  "error": f"the share store could not be read: {e.strerror or e}"})
            return
        if got is None:
            self._send_json(404, {"ok": False, "stage": "request", "code": "share_not_found",
                                  "error": "This shared link has expired or was removed."})
            return
        gz, raw, expires_at = got
        gzip_ok = self._accepts_gzip()
        body = gz if gzip_ok else raw
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if gzip_ok:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Vary", "Accept-Encoding, " + ss.SHARE_HEADER)
        for key, value in link_headers(expires_at, time.time()).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass                           # client went away mid-stream

    def _version_route(self) -> None:
        """GET /api/version/<id or alias>/{cubin,source,plan,artifact}.
        versions.resolve_snapshot re-verifies integrity and confines to the data dir; an
        unverifiable version is refused, never served."""
        from ..versions import resolve_snapshot
        seg = self._decoded_path(self.path)[len("/api/version/"):]
        token, _, what = seg.rpartition("/")
        if not token or what not in self._VERSION_RESOURCES:
            self._send_json(404, {
                "ok": False, "stage": "request",
                "error": "use /api/version/<id>/{%s}" % ",".join(self._VERSION_RESOURCES)})
            return
        srv = self.server
        q = self._query(keep_blank_values=True) if what == "artifact" else {}
        # a URL names no kernel: a version id names its one build, an alias its own kernel's. The
        # whole artifact goes out as its stored bytes when those are its canonical bytes.
        need = ("artifact" if "sections" in q else "bytes") if what == "artifact" else \
            "source" if what == "source" else "proof"
        desc, art = resolve_snapshot(srv.data_dir, token, kernel=None, need=need)
        if desc is None:
            self._send_json(404, {"ok": False, "stage": "request", "code": "unknown_version",
                                  "error": f"unknown version {token!r}"})
            return
        if art is None:
            from ..versions import is_slim, slim_refusal
            if is_slim(desc):
                self._send_json(*slim_refusal(desc))       # its artifact: the page's look shows these words
                return
            self._send_json(409, {
                "ok": False, "stage": "integrity",
                "error": f"version {desc.get('id')} failed integrity "
                         "re-verification; refusing to serve its resources"})
            return
        if isinstance(art, bytes):
            self._send_json_bytes(200, art)
            return
        if what == "artifact":
            # ?sections=a,b keeps only those heavy sections (artifact_slice.py's names; empty keeps none), proven
            # first like the whole file: a source diff reads a 50 MB artifact for its text alone
            if "sections" in q:
                from .artifact_slice import FN_SECTIONS, GLOBAL_SECTIONS, parse_sections
                keep, bad = parse_sections(q["sections"][0])
                if bad:
                    self._send_json(400, {"ok": False, "stage": "request", "code": "bad_request",
                                          "error": bad})
                    return
                art = {k: v for k, v in art.items() if k not in GLOBAL_SECTIONS or k in keep}
                fns = art.get("functions")
                if isinstance(fns, dict):
                    art["functions"] = {n: ({k: v for k, v in f.items() if k not in FN_SECTIONS or k in keep}
                                            if isinstance(f, dict) else f) for n, f in fns.items()}
            self._send_json(200, art)
            return
        if what == "cubin":
            code, p = version_cubin_payload(srv.data_dir, desc, workdir=getattr(srv, "workdir", None))
            if code != 200:
                self._send_json(code, p)
            else:
                self._send_bytes(p["cubin"], "application/octet-stream", verdict=p["verdict"])
            return
        if what == "source":
            code, p = version_source_payload(desc, art)
            if code != 200:
                self._send_json(code, p)
            else:
                self._send_bytes(p["source"].encode(), "text/plain; charset=utf-8")
            return
        self._send_json(*version_plan_payload(self.server._op_config(), desc))

    def _post_watch(self, body: dict) -> None:
        """The file-watch registry (docs/FILE_WATCH.md §2); refused in words while no
        watch root is configured."""
        if getattr(self.server, "personal_client", lambda: False)():
            self._send_json(403, {"ok": False, "code": "admin_required",
                                  "error": "the host file watch belongs to the studio's owner"})
            return
        action = body.get("action") or "add"
        reg = self.server.watch
        if action == "list":
            self._send_json(200, reg.snapshot(0, 0.0))
        elif action == "add":
            self._send_json(*reg.add(body.get("path"), body.get("name")))
        elif action == "sync":
            # a person's text written into a watched file, which may be a kernel's own source:
            # an agent's delete leaves that kernel (serve/kernel_marks.py)
            self._send_json(*_watch_sync(self.server, reg, body, getattr(self, "_actor", None)))
        elif action == "remove":
            bad = reg.refusal()
            if bad is not None:
                self._send_json(*bad)
                return
            self._send_json(*reg.remove(str(body.get("id") or "")))
        else:
            self._send_json(*_bad_request("'action' must be add, remove, list or sync"))

    def _post_draft(self, path: str, body: dict) -> None:
        """Unbuilt editor text of the transport's principal (serve/drafts.py); no MCP
        tool, since an agent has no editor."""
        from . import drafts as _drafts
        private = getattr(self.server, "personal_client", lambda: False)()
        if private and path == "/api/draft_save":
            from .usage import disk_low_refusal, space_full_refusal
            state = self.server.usage.state
            full = (space_full_refusal(state, "project_save")
                    or disk_low_refusal(self.server.data_dir, "project_save"))
            if full is not None:
                self._send_json(*full)
                return
        try:
            if path == "/api/draft_save":
                self._send_json(*_drafts.save(self.server.data_dir, self._actor, body,
                                              workdir=self.server.workdir, person=True))
            else:
                self._send_json(*_drafts.drop(self.server.data_dir, self._actor, body,
                                              workdir=self.server.workdir, person=True))
        except OSError as e:
            self._send_json(500, {"ok": False, "stage": "drafts",
                                  "error": f"{type(e).__name__}: {e}"})
        finally:
            if private:
                self.server.usage.note(())

    def _post_settings(self, body: dict) -> None:
        self._send_json(*_settings_update(self, body))

    def _post_gpu_warm_stop(self, body: dict) -> None:
        self._send_json(*_gpu_warm_stop.stop(self, body))

    def _post_first_open(self, body: dict) -> None:
        """POST /api/first_open (first_open.py): {claim: <hint>, session: <the page session's id>} when a page
        shows a first-open hint, answered {red} (the first session to show it, or that one again); {clicked:
        <hint>} when the person clicked what it points at, so no page shows it again."""
        from .. import first_open
        req = {k: v for k, v in body.items() if k != "req_id"} if isinstance(body, dict) else None
        verb = next((k for k in ("claim", "clicked") if isinstance(req, dict) and k in req), None)
        want = {"claim", "session"} if verb == "claim" else {"clicked"}
        hint = req.get(verb) if verb else None
        session = (req or {}).get("session")
        if (verb is None or set(req) != want or hint not in first_open.HINTS
                or (verb == "claim" and not (isinstance(session, str) and first_open.SESSION.fullmatch(session)))):
            self._send_json(400, {"ok": False, "stage": "request", "code": "bad_request",
                                  "error": "the body is {\"claim\": <hint>, \"session\": <id>} or {\"clicked\": "
                                           "<hint>}, a hint of " + ", ".join(first_open.HINTS)})
            return
        try:
            if verb == "claim":
                out = {"red": first_open.claim(self.server.data_dir, hint, session)}
            else:
                out = {"clicked": first_open.click(self.server.data_dir, hint)}
        except OSError as e:
            self._send_json(500, {"ok": False, "stage": "first_open", "error": f"{type(e).__name__}: {e}"})
            return
        self._send_json(200, {"ok": True, "hint": hint, **out})

    def _settings_payload(self) -> dict:
        from .gpu_queue_ops import sees_layout
        from .status import for_person
        srv = self.server
        pool = srv.keep_warm_pool()         # the default boundary, its GPU and the window, in one read
        payload = {"ok": True,
                   "schema": _SETTINGS_SCHEMA, "default_gpu_type": pool.gpu_type,
                   **srv.boundary_status(), "default_boundary": pool.default_boundary,
                   "gpu_keep_warm_s": pool.keep_warm_s,
                   "gpu_keep_warm_notice": getattr(srv, "gpu_keep_warm_notice", None),
                   "gpu_warm_last": srv.gpu_warm_last, "verify_mode": srv.verify_mode,
                   "trust_local_python": srv.trust_local_python,
                   "history_merge_builds_min": _history_merge_min(srv.data_dir),
                   **_h5_settings(srv.data_dir, bool(getattr(srv, "public", False))),
                   "library_depth": _library_sources.depth(srv.data_dir),
                   "library_text_owner_only": sorted(_library_sources.owner_only(srv.data_dir)),
                   # version retention runs over the root workspace only
                   "retention": _retention_payload(getattr(srv, "root_data_dir", None) or srv.data_dir),
                   **_sched_payload(srv.data_dir)}
        # the boundaries' addresses and their file are the owner's and admins' alone
        return payload if sees_layout(self) else for_person(payload)

    def _gpu_warm_status(self) -> dict:
        """The boundary's live keep-warm answer, never guessed; `boundary` names whose
        answer it is, so the UI drops a reply about a boundary it switched away from."""
        from .. import kbox_client
        # one read of the pool, so the GPU and window are the ones on this boundary, and pinned
        # once, so a switch while this call is out cannot answer for the other
        pool = self.server.keep_warm_pool()
        b = pool.default_boundary
        with _mcp.using(pool.boundary or _mcp.UNNAMED):
            ok, why = _mcp.configured()
            if not ok:
                why, hint = kbox_client.unconfigured_words(why)
                return {"ok": False, "stage": "mcp-config", "error": why,
                        "hint": hint, "boundary": b}
            try:
                res = kbox_client.gpu_warm("status", gpu_type=pool.gpu_type,
                                           posture=_mcp.posture())
            except kbox_client.KboxMcpError as e:
                res = {"ok": False, "stage": e.stage, "error": str(e),
                       "hint": getattr(e, "hint", None)}
            # what the menu's stop control offers this viewer (serve/gpu_warm_stop.py)
            res["stop"] = _gpu_warm_stop.offer(self.server, self._request_actor(), res)
        if not res.get("ok"):
            res["boundary"] = b
            return res
        res["setting_keep_warm_s"] = pool.keep_warm_s
        res["last_apply"] = self.server.gpu_warm_last
        res["boundary"] = b
        return res
