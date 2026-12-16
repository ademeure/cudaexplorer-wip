"""A kernel's SASS patch stack as stored: ``<workdir>/<name>/patches.json`` read, with @1 migrated
to @2 in memory, the active ancestry checked, and the working state it gives. Engines that run
without the serve read it here (the tutorial installer's ``mark_original``), and serve/patches.py,
which writes it, imports these names from this module.
"""
from __future__ import annotations

import json
import os
from typing import Optional


_PATCHES_SCHEMA_V1 = "lineinfo-split/patches@1"


_PATCHES_SCHEMA = "lineinfo-split/patches@2"

# the kind an older serve gave the instrumented cubins ktime and the SASS trace recorded as patches,
# off the stack. No capture records one now (each keeps its cubins in a capture of its run), but an
# older store's records stay until serve/shard_patches.py ages them out, so readers still skip them.
SHARD_PATCH_KIND = "ktime-shard"
# the kinds a tool stamps on the patches it emits for its own measurement: never a person's SASS
# edit, so they never make a tutorial edited (tutorial_bundle.user_edits)
TOOL_PATCH_KINDS = frozenset({SHARD_PATCH_KIND})


def _empty_patches(name: str) -> dict:
    return {"schema": _PATCHES_SCHEMA, "name": name, "next_id": 1,
            "generation": 0, "stack": [], "patches": {}}


def _generation(pj) -> int:
    """Compile generation, 0 when absent; publication compares it under the lock."""
    value = (pj or {}).get("generation")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _patch_id(value, *, allow_zero: bool = False):
    """Strict JSON patch id or None; a bool is refused (false is not node 0)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < (0 if allow_zero else 1):
        return None
    return value


def _migrate_patches(pj: dict, name: str) -> Optional[dict]:
    """Normalize @1/@2 into @2 without dropping records; parentless @1 records
    take their parent from the stack."""
    if not isinstance(pj, dict) or pj.get("schema") not in (
            _PATCHES_SCHEMA_V1, _PATCHES_SCHEMA):
        return None
    patches = pj.get("patches", {})
    stack = pj.get("stack", [])
    next_id = pj.get("next_id", 1)
    if (not isinstance(patches, dict) or not isinstance(stack, list)
            or _patch_id(next_id) is None):
        return None

    out = dict(pj)
    out["schema"] = _PATCHES_SCHEMA
    out["name"] = name
    out["patches"] = dict(patches)

    clean_stack = [
        value for value in stack
        if _patch_id(value) is not None and str(value) in out["patches"]
    ]
    out["stack"] = clean_stack
    stack_error = None
    if len(clean_stack) != len(stack):
        stack_error = (
            "active stack contains an invalid or unrecorded patch id")

    previous = 0
    applied_parents = {}
    for pid in clean_stack:
        applied_parents[pid] = previous
        previous = pid
    max_id = 0
    for key, raw in list(out["patches"].items()):
        try:
            pid = int(key)
        except (TypeError, ValueError):
            continue
        if pid < 1 or str(pid) != str(key) or not isinstance(raw, dict):
            continue
        max_id = max(max_id, pid)
        rec = dict(raw)
        rec.setdefault("id", pid)
        parent = _patch_id(rec.get("based_on"), allow_zero=True)
        if parent is None:
            rec["based_on"] = applied_parents.get(pid, 0)
        if not isinstance(rec.get("kind"), str) or not rec["kind"]:
            rec["kind"] = (
                "kbox-reschedule"
                if (rec.get("requested_sass") == "<kbox_reschedule>"
                    or rec.get("reschedule_code") == "KBOX_APPLIED")
                else "sasspatch")
        out["patches"][key] = rec
    # a hand-edited or old file can lag its records: never reuse an id
    out["next_id"] = max(next_id, max_id + 1)
    out["generation"] = _generation(out)

    active = clean_stack[-1] if clean_stack else 0
    path, path_why = _path_to_patch(out, active)
    if path is None:
        stack_error = f"active patch ancestry is invalid ({path_why})"
    else:
        out["stack"] = path
    if stack_error:
        out["_load_error"] = stack_error
    return out


def _patches_path(workdir: str, name: str) -> str:
    return os.path.join(workdir, name, "patches.json")


def _load_patches(workdir: str, name: str) -> dict:
    """The durable DAG with its active ancestry; @1 migrates in memory."""
    path = _patches_path(workdir, name)
    if os.path.lexists(path) and (
            os.path.islink(path) or not os.path.isfile(path)):
        out = _empty_patches(name)
        out["_load_error"] = (
            "patches.json is a symlink or not a regular file")
        return out
    try:
        with open(path) as f:
            raw = json.load(f)
        migrated = _migrate_patches(raw, name)
        if migrated is not None:
            # @1 hashes are minted from current bytes, not verified ones, so
            # GPU use refuses; a missing @2 hash is corruption
            if raw.get("schema") == _PATCHES_SCHEMA_V1:
                root = os.path.realpath(os.path.join(workdir, name))
                for rec in migrated["patches"].values():
                    if not isinstance(rec, dict):
                        continue
                    sha = rec.get("sha256")
                    if isinstance(sha, str) and len(sha) == 64:
                        continue
                    rel = rec.get("cubin")
                    if not isinstance(rel, str) or not rel or os.path.isabs(rel):
                        continue
                    path = os.path.realpath(os.path.join(root, rel))
                    try:
                        confined = os.path.commonpath((root, path)) == root
                    except ValueError:
                        confined = False
                    if confined and os.path.isfile(path):
                        rec["sha256"] = _sha256_file(path)
                        rec[SHA_FROM_LOAD] = True
            return migrated
        why = ("unsupported or malformed patch-history schema in "
               "patches.json")
    except FileNotFoundError:
        return _empty_patches(name)
    except Exception as exc:
        why = f"could not parse patches.json ({type(exc).__name__}: {exc})"
    out = _empty_patches(name)
    out["_load_error"] = why
    return out


SHA_FROM_LOAD = "sha256_from_load"


def _path_to_patch(pj: dict, target: int):
    """Root-exclusive ancestry ``[... target]`` or ``(None, reason)``."""
    if target == 0:
        return [], None
    if _patch_id(target) is None:
        return None, f"patch id {target!r} is not a positive integer"
    patches = pj.get("patches", {})
    reverse = []
    seen = set()
    cursor = target
    while cursor:
        if cursor in seen:
            return None, f"patch ancestry contains a cycle at p{cursor}"
        seen.add(cursor)
        rec = patches.get(str(cursor))
        if not isinstance(rec, dict):
            return None, f"patch p{cursor} has no retained record"
        recorded_id = rec.get("id", cursor)
        if _patch_id(recorded_id) != cursor:
            return None, (f"patch record {cursor} has inconsistent id "
                          f"{recorded_id!r}")
        reverse.append(cursor)
        parent = _patch_id(rec.get("based_on"), allow_zero=True)
        if parent is None:
            return None, f"patch p{cursor} has invalid based_on"
        cursor = parent
    reverse.reverse()
    return reverse, None


_SHA_STAT_MEMO: dict = {}


def _sha256_file(path: str) -> str:
    """SHA-256, memoized only when one stat signature brackets the read."""
    import hashlib

    def _sig():
        from .statkey import from_stat
        try:
            st = os.stat(path)
        except OSError:
            return None
        if not os.path.isfile(path):
            return None
        return from_stat(st)

    sig = _sig()
    if sig is not None:
        hit = _SHA_STAT_MEMO.get(path)
        if hit is not None and hit[0] == sig:
            return hit[1]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if sig is not None and _sig() == sig:
        if len(_SHA_STAT_MEMO) > 512:
            _SHA_STAT_MEMO.clear()
        _SHA_STAT_MEMO[path] = (sig, digest)
    return digest


def version_slice(workdir: str, name: str, pid) -> Optional[tuple]:
    """``(slice, pid)``: the part of the live patch history that re-adopts patch ``pid``, which the
    version it made carries (``versions.py``, ``patch.json``), or None when the history no longer
    holds it. The slice is a history in this file's own shape whose stack is ``pid``'s ancestry
    and whose records are exactly those, so re-adopting it needs nothing but the version. The records
    are this call's own parse of patches.json, so the slice shares them with nothing and copies none:
    a deep copy of a long ancestry's records cost 0.74 s of a 6-kernel patch's snapshot (the host)."""
    if _patch_id(pid) is None:
        return None
    pj = _load_patches(workdir, name)
    if pj.get("_load_error"):
        return None
    path, _why = _path_to_patch(pj, pid)
    if not path:
        return None
    return ({"schema": _PATCHES_SCHEMA, "name": name, "next_id": pj.get("next_id", 1),
             "generation": _generation(pj), "base_cubin": pj.get("base_cubin"),
             "arch": pj.get("arch"), "stack": path,
             "patches": {str(p): pj["patches"][str(p)] for p in path}}, pid)


class PatchesCorrupt(ValueError):
    """patches.json could not be read as a patch stack; the message says why."""


def working_state(data_dir: str, workdir: str, name: str, load=None) -> dict:
    """``{version, patch, patch_version, state}``: the ``current:<name>`` source build, the
    active SASS patch (0: none) and its version, and the state the person stands on. Raises
    PatchesCorrupt when the stack cannot be read. ``load`` reads the stack (the serve passes
    its own name for the reader, so a test that stubs it there reaches this too)."""
    from .versions import alias_version_id
    # only this kernel's heads: each alias reads its own kernel's head, exactly as alias_map
    # holds it, so the cost never grows with the number of kernels
    base = alias_version_id(data_dir, "current:" + name) \
        or alias_version_id(data_dir, name + ".json")
    pj = (load or _load_patches)(workdir, name)
    if pj.get("_load_error"):
        raise PatchesCorrupt(str(pj["_load_error"]))
    stack = pj.get("stack") or []
    active = stack[-1] if stack else 0
    pv = None
    if active:
        rec = (pj.get("patches") or {}).get(str(active)) or {}
        pv = rec.get("version_id") or alias_version_id(data_dir, f"patch:{name}:p{active}")
    return {"version": base, "patch": int(active or 0),
            "patch_version": pv, "state": pv if active else base}
