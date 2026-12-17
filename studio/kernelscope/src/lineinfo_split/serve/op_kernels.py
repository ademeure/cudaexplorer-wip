"""The kernels an op names, read from its request before it runs (docs/design/ITEM_STORE.md section
3): the op holds every one's family for its whole run (items.family.hold).

The keys come from the op's own schema (serve/op_schemas.py): every key of the request that
:data:`NAMING_KEYS` classifies as naming a kernel, read the way that key's value is written (a
name, an alias, a version id, a stored run or, in an op's :data:`ID_KEYS`, another stored
item's id, an import's subject). Every key whose documentation speaks of a kernel, a version, a
run or a name is classified one way or the other, and a test (tests/test_family_hold.py) fails on
one that is not, so a key added later cannot name a kernel without its op holding it. A value is
read through the resolver the op uses: a request that names
no kernel uses ``_req_name``'s omitted-name default ("live") only for a required subject name or an
explicitly declared default. An optional filter names no kernel when it is absent. An alias names its own kernel and the owner of
the version it names now. The op reads its names again once it holds them, and takes its holds
again when an alias moved meanwhile (serve/op_worker.py:_op_families). The lane resolver's
subjects (a project's target artifacts, a tutorial's kernels, an agent's own copy) are added too.
Holding one family too many only makes a delete of it wait for the op; a kernel the op meets that
none of these name is held from its first write (items.heads.kernel_lock).
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional

#: request key -> how its value names kernels: ``name`` (a kernel or alias name, or a version id),
#: ``version`` (a version id or alias; a bookmark name or "original" names none), ``subject`` (an
#: import's subject), ``run`` (a stored run's id), ``event`` (a History node's event id)
NAMING_KEYS = {
    "name": "name", "names": "name", "a": "name", "b": "name", "copy_from": "name",
    "reference": "name", "candidate": "name", "restore": "name",
    "ref": "version", "version": "version", "version_id": "version", "to": "version",
    "state": "version", "expect_version": "version", "at": "version",
    "subject": "subject",
    "run_id": "run", "ref_run_id": "run", "same_as": "run",
    "select": "event",
    "items": "items",
    # a phase-A token is this serve's memory, not a name; the op's ``name`` names its kernel
    "upgrade_token": "none", "early_run_token": "none",
}

#: ``{op: keys}`` whose value is a stored id, not a name: trace_diff's a and b are trace ids, and
#: diff's are a state's version id, "working", or a run id. Only these keys, and the run keys,
#: look a value up as a stored item (:func:`_of_id`); a name key never does, so a kernel named
#: like a run id names that kernel alone
ID_KEYS = {"trace_diff": ("a", "b"), "diff": ("a", "b")}

#: keys whose documentation speaks of a kernel or a name but whose value names none, and why
NOT_NAMING = {
    "function": "a CUDA entry point inside the kernel",
    "functions": "CUDA entry points inside the kernel (a sweep's kernel axis)",
    "points": "a plan's point names (a sweep's points; the op's name names the kernel)",
    "id": "a pending run's id in this serve's memory (run_status with no id takes the kernel's name)",
    "kernel": "a __global__ function name (crossval, sass_capture, trace)",
    "verify_kernels": "symbols to prove, inside the kernel",
    "case": "a case file inside an h5 export",
    "dataset": "a dataset inside an h5 file",
    "format": "a plan format",
    "kind": "a listing or lens filter",
    "history": "some of the runs op's kinds (the op's name names the kernel)",
    "label": "a bookmark's label",
    "path": "a library header's label, or a file's path (the op's name names the kernel)",
    "plan": "one of the kernel's plans (the op's name names the kernel)",
    "program": "a project program plan's name",
    "scope": "what part goes",
    "symbol": "a C or C++ name a library header declares (library_symbol)",
    "class": "the class a library name's qualifier names (library_symbol)",
    "vs": "run ids compared across kernels, read only",
    "diff_h5": "a NumScope input file path opened for reading, including a saved run's h5_path",
    "original": "whether a rebuild updates or restores its original source",
    "dual_copy": "the direct capture's copy policy",
    "schedule": "what of the kernel a ktime build may change (#4482)",
    "prepare": "a person id whose starting kernels workspaces queues to build",
    "kernels": "the kernels a text search reads, in its own process, holding and writing none (kernel_text_search)",
    "generation": "the build of the named kernel that the page shows (the op's name names the kernel)",
    "insns": "a posted listing's rows (sass_pane)",
    "section": "rows of the listing the op's name names (sass_pipe)",
    "blocks": "a posted listing's flow blocks, or \"sass\" for the __sass__ blocks of the kernel the op's name names "
              "(sass_pipe)",
    "tsv_path": "a workspace file a TSV reply is written to (sass_pipe)",
}


def _strings(v) -> List[str]:
    if isinstance(v, str):
        return [v] if v.strip() else []
    if isinstance(v, (list, tuple)):
        return [x for x in v if isinstance(x, str) and x.strip()]
    return []


def _of_version(data_dir: Optional[str], v: str) -> List[str]:
    from .. import versions
    k = versions.alias_kernel(v)
    if k:
        # the alias's own kernel, and the owner of the version it names now (a ref set to another
        # kernel's version names that kernel's state): the op reads both
        return [k] + _alias_owner(data_dir, v)
    if v.startswith("v_") and data_dir:
        try:
            return versions.holders(data_dir, v)
        except Exception:                      # noqa: BLE001 — an unreadable store names none
            return []
    return []


def _alias_owner(data_dir: Optional[str], alias: str) -> List[str]:
    """The kernel whose version ``alias`` names right now, or none (no store, no such alias)."""
    if not data_dir:
        return []
    from .. import items, versions
    try:
        iid = versions.alias_item_id(data_dir, alias)
        doc = items.get(data_dir, versions.KIND, iid) if iid else None
    except Exception:                          # noqa: BLE001 — an unreadable head names none
        return []
    k = doc.get("kernel") if isinstance(doc, dict) else None
    return [k] if isinstance(k, str) else []


#: the shape of a stored item's id (rn_, rf_, tr_, td_ and the like, then hex)
_ITEM_ID = re.compile(r"[a-z]{2,4}_[0-9a-f]{12,64}")


def _of_item(data_dir: Optional[str], v: str) -> List[str]:
    """The kernel of the stored item whose id ``v`` is (a run, a trace, a comparison), or none:
    the op reads that item's kernel."""
    if not data_dir or not _ITEM_ID.fullmatch(v):
        return []
    from .. import items
    from ..items.ref_index import item_kernel
    try:
        with items.reading(data_dir) as db:
            for kind in sorted(items.KINDS):
                k = item_kernel(db, kind, v)
                if isinstance(k, str):
                    return [k]
    except Exception:                          # noqa: BLE001 — an unreadable store names none
        return []
    return []


def _of_name(data_dir: Optional[str], v: str) -> List[str]:
    from .validate import _sanitize_name
    if v.startswith(("v_", "patch:", "current:", "ref:", "rebuilt:", "variant:")) \
            or v.endswith(".json"):
        return _of_version(data_dir, v)
    if ":" in v:                                # "<artifact>:<fn>" (a plan's copy_from)
        v = v.split(":", 1)[0]
    nm = _sanitize_name(v)
    return [nm] if nm else []


def _of_id(data_dir: Optional[str], v: str) -> List[str]:
    """A value of an :data:`ID_KEYS` key: a version id or alias, else a stored item's id."""
    if v.startswith(("v_", "patch:", "current:", "ref:", "rebuilt:", "variant:")):
        return _of_version(data_dir, v)
    return _of_item(data_dir, v)


def _of_run(data_dir: Optional[str], v: str) -> List[str]:
    if not data_dir:
        return []
    from .. import items
    try:
        doc = items.get(data_dir, "run", v)
    except Exception:                          # noqa: BLE001 — a bad id names none
        doc = None
    k = doc.get("kernel") if isinstance(doc, dict) else None
    # a failed run (rf_) or a value trace (tr_) is another kind of item
    return [k] if isinstance(k, str) else _of_item(data_dir, v)


def _of_event(data_dir: Optional[str], v: str) -> List[str]:
    if not data_dir:
        return []
    from .. import items
    try:
        doc = items.get(data_dir, "event", v)
    except Exception:                          # noqa: BLE001 — a bad id names none
        return []
    if not isinstance(doc, dict):
        return []
    k = (doc.get("meta") or {}).get("name") or doc.get("kernel")
    return [k] if isinstance(k, str) else []


def _of_subject(_data_dir, v: str) -> List[str]:
    from ..import_artifact import artifact_name
    try:
        return [artifact_name(v)]
    except Exception:                          # noqa: BLE001 — the op refuses a bad subject
        return []


_READ = {"name": _of_name, "version": _of_version, "run": _of_run, "subject": _of_subject,
         "event": _of_event, "id": _of_id}


def kernels_of(op_name: str, body, *, data_dir: Optional[str] = None,
               workdir: Optional[str] = None, actor=None) -> List[str]:
    """Every kernel ``body`` names for ``op_name``, sorted (see the module doc)."""
    if not isinstance(body, dict):
        return []
    from .op_schemas import OP_SCHEMAS
    request = (OP_SCHEMAS.get(op_name) or {}).get("request") or {}
    # an omitted name still names a subject when the schema requires one or defaults it to "live"
    subject = request.get("name") or {}
    default_subject = isinstance(subject, dict) and bool(subject.get("required")
                                                         or subject.get("default") == "live")
    out, raw = set(), set()
    # Missing optional fields name nothing. Read only supplied naming fields, each looked up in the
    # schema rather than walking it, and reuse each field's values for both subject resolution and
    # the raw lane-name filter below.
    supplied = [key for key in body if key in NAMING_KEYS and key in request]
    if supplied:
        from .validate import _sanitize_name
        for key in supplied:
            how = "id" if key in ID_KEYS.get(op_name, ()) else NAMING_KEYS[key]
            if how == "none":
                continue
            if how == "items":
                for entry in body[key] if isinstance(body[key], list) else ():
                    if isinstance(entry, dict):
                        for value in _strings(entry.get("name")):
                            out.update(_of_name(data_dir, value))
                        for value in _strings(entry.get("version_id")):
                            out.update(_of_version(data_dir, value))
                continue
            for v in _strings(body[key]):
                raw.add(_sanitize_name(v))
                out.update(_READ[how](data_dir, v.strip()))
    if default_subject and not _strings(body.get("name")) and not out:
        # Required subject requests retain _req_name's compatibility default. Optional filters,
        # such as an unfiltered run listing, do not refer to that unrelated kernel.
        from .validate import _req_name
        nm, bad = _req_name(body)
        if bad is None and nm:
            out.update(_of_name(data_dir, nm))
    # the lane resolver's subjects beyond the request's own names (a project's targets, a
    # tutorial's kernels, an agent's own copy); a raw value it only sanitized ("ref:aa" as
    # "ref_aa") is no kernel's name, so it is left out
    try:
        from .lanes import _lane_artifact, _lane_keys_for_request
        keys = _lane_keys_for_request(op_name, body, data_dir, workdir, actor)[1]
    except Exception:                          # noqa: BLE001 — a lane read never fails the op
        keys = []
    for k in keys:
        nm = _lane_artifact(k)
        if nm and (nm in out or nm not in raw):
            out.add(nm)
    if not out:
        return []
    from ..items import family
    return sorted(k for k in out if family.kernel_ok(k))


def documented_keys() -> Iterable[str]:
    """Every request key whose type admits a string and whose documentation or own name speaks
    of a kernel, a version, a run or a name (what the classification test walks)."""
    import re
    from .op_schema_keys import SHARED_KEY_DOCS
    from .op_schemas import OP_SCHEMAS
    word = re.compile(r"artifact|kernel|version|v_|\bname|copy|subject|rn_|token|twin|tutorial",
                      re.I)
    out = set()
    for sch in OP_SCHEMAS.values():
        for k, v in (sch.get("request") or {}).items():
            t = v.get("type") if isinstance(v, dict) else v
            d = v.get("doc") if isinstance(v, dict) else None
            if d is None:
                sd = SHARED_KEY_DOCS.get(k)
                d = sd.get("doc") if isinstance(sd, dict) else (sd if isinstance(sd, str) else "")
            t = str(t or "")
            if ("string" in t or "array" in t) and (word.search(d or "") or word.search(k)):
                out.add(k)
    return sorted(out)
