"""Where a launch may read host files from: the data dir, the workdir and the
``KSCOPE_H5_ROOTS`` roots (the H5 explorer's roots, serve/h5_ops.py).

Every path is resolved by toolbox.visible_path under one of the roots before any existence
check, so an outside path never learns whether it exists, and in a person's backend nothing
outside its read jail is looked at. A path into the data dir's item store (an item
reference ``items/<kind>/<id>/<file>``, or a publication's own directory) is opened through
``items.resolve`` (:func:`item_file`), so only a live item's file is ever read.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Optional

from ..toolbox import visible_path
from .context import PlanContext

_ROOTS_ENV = "KSCOPE_H5_ROOTS"
# h5_keep.py:keep_count and serve/run_h5.py:_plan_named_runs, said where a run's .h5 is found gone
# how an agent keeps one over MCP: a named plan's text holding the run id (a lone comment does not evaluate)
# one plan per kept run, so keeping a second never overwrites the first (a plan name is [A-Za-z0-9_-]{1,64})
_KEEP_HEAD = ("to keep one, save a plan that names it: plan {name, function, plan_name: \"keep_<run_id>\", "
              "format, source} with the format and text plan {name, function} shows and a line "
              "\"# <run_id>\", which leaves the kernel's own plan as it is (the page's Keep previous H5 "
              "setting, keep_previous_h5, ")


def h5_keep(limit: Optional[int]) -> str:
    """How an agent keeps a run's .h5, on a serve whose ceiling on Keep previous H5 is ``limit``
    previous runs (None: none, so the setting can keep every run's)."""
    if limit is None:
        return _KEEP_HEAD + "keeps every run's)"
    if limit == 0:
        return _KEEP_HEAD + "keeps no previous run on this server)"
    return _KEEP_HEAD + f"keeps up to {limit} previous {'run' if limit == 1 else 'runs'} on this server)"


def h5_lasts(previous: Optional[int], that: str) -> str:
    """How long run file ``that`` ("a run's .h5", "That .h5") lasts as its kernel runs again, when
    Keep previous H5 keeps ``previous`` runs' .h5 besides the newest (None: every run's)."""
    if previous is None:
        return (f"{that} is not removed for newer runs of its kernel while Keep previous H5 "
                "(keep_previous_h5) keeps every run's")
    if previous == 1:
        return f"{that} lasts until two newer runs of its kernel"
    if previous == 0:
        return (f"{that} lasts until a newer run of its kernel (Keep previous H5, keep_previous_h5, "
                "keeps no previous run here)")
    return (f"{that} lasts until {previous + 1} newer runs of its kernel (Keep previous H5, "
            f"keep_previous_h5, keeps {previous} previous runs here)")


def h5_lifetime(previous: Optional[int], limit: Optional[int]) -> str:
    """The hint where a run's .h5 is found gone, for a workspace whose Keep previous H5 keeps
    ``previous`` runs (None: every run's) under a ceiling of ``limit`` (None: none)."""
    head = (h5_lasts(None, "a run's .h5") + ", and a saved plan that names its run id keeps it "
            "whatever that setting says" if previous is None
            else h5_lasts(previous, "a run's .h5") + ", unless a saved plan names its run id")
    return (head + " (a link to the file does not count); same_as: <run_id> and a reference build "
            "(ref_set) with compare: true check against a run for good; " + h5_keep(limit))


def h5_lifetime_of(data_dir: Optional[str]) -> str:
    """:func:`h5_lifetime` for workspace ``data_dir``'s count and ceiling (h5_keep.py)."""
    from ..h5_keep import keep_count, keep_limit
    return h5_lifetime(keep_count(data_dir), keep_limit(data_dir))


#: the folder of an owner's pinned H5 inputs (:func:`carried_h5_path`), the one hidden folder that
#: holds data files a person is offered (h5x.raw_refusal)
INPUTS_DIR = '.inputs'

#: how the name of every saved data file ends (serve/space_rules.py, "saved data with no record")
SAVED_DATA_SUFFIX = ".data.h5"
#: what a run that finds no saved data file says of it, wherever it looked (:func:`confined`)
SAVED_DATA_LIFETIME = ("a saved data file right in a plan's folder (a plan's .data.h5) may go when its kernel has been "
                       "idle a while or the disk runs short, as the workspace rules' mode and their setting "
                       "unrecorded_data say (the storage popover says how they are set), and one with no record of how "
                       "it was made cannot be made again")

#: the name a conversion of a Python plan gives the data it saves, ``<stem>.<sha256 of its bytes>.data.h5``
#: (serve/plan_ops.py:_freeze_inputs): the name records how the file was made, so the workspace rules let such a
#: file go with its kernel's plan inputs (serve/space_rules.py:_saved_data), and a run asking for it says so
#: (:func:`gone_words`)
CONVERSION_DATA = re.compile(r"(.+)\.([0-9a-f]{64})\.data\.h5")

_MAKER_LINE = re.compile(r"# (\S+) was drawn by the python plan with sha256 ([0-9a-f]{64}) \(seal ([0-9a-f]{16})\)\.")

#: the maker check whose lines prove something, sealed into each line: "own-evaluation" is the check that refuses a
#: conversion whose evaluation loaded a module from beside the plan (``modules_beside``, plan_eval.evaluate), or whose
#: resolved plan or inputs file the running serve's own evaluation did not write (serve/plan_files.py:_own_inputs). A
#: line an older check wrote, "beside" among them, has another seal, so it proves nothing and its file stays.
_MAKER_CHECK = "own-evaluation"


def _seal(data_name: str, text_sha: str) -> str:
    sealed = f"{_MAKER_CHECK}\n{data_name}\n{text_sha}"
    return hashlib.sha256(sealed.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def maker_line(data_name: str, text_sha: str) -> str:
    """The line a conversion writes in the head of the TOML plan it makes, for the data it saved: the file and the
    sha256 of the Python plan's text whose evaluation drew it (plan_eval.plan_text_hash), the text the conversion's
    save puts aside as ``<stem>.py.prev``; the workspace rules let the file go only while that ``.py.prev`` hashes so
    (serve/space_rules.py:_made_by_prev). A seal over both and over the maker check that wrote the line
    (:data:`_MAKER_CHECK`) makes a line whose file name a person replaced, as when editing the plan to use another
    conversion's data, prove nothing, and so does a line an older check wrote."""
    return (f"# {data_name} was drawn by the python plan with sha256 {text_sha} "
            f"(seal {_seal(data_name, text_sha)}).")


def maker_of(line: str) -> Optional[tuple]:
    """``(data file name, sha256 of the Python text that drew it)`` from a line :func:`maker_line` wrote and nobody
    changed since, else None."""
    m = _MAKER_LINE.fullmatch(line)
    return (m[1], m[2]) if m and m[3] == _seal(m[1], m[2]) else None


def gone_words(path: str, workdir: str, projects: Optional[str] = None) -> Optional[str]:
    """What a person reads for the missing file ``path`` when it is a saved data file the workspace rules may have
    removed, else None: a ``<stem>.data.h5`` right in a kernel's plan directory, ``<workdir>/<kernel>/plans/``, or
    right in a project target's plan directory, ``<projects>/<pid>.plans/<tid>/`` (serve/space_rules.py, "saved data
    with no record"). A conversion's name (:data:`CONVERSION_DATA`) reads how it comes back when the conversion
    recorded it, in a kernel's plan directory, or how a conversion may make it again, in a target's, whose
    conversions the rules keep no record of; any other name reads that nothing makes it again. Every path is a real
    path."""
    plans, name = os.path.split(path)
    in_kernel = os.path.basename(plans) == "plans" and os.path.dirname(os.path.dirname(plans)) == workdir
    in_target = (projects is not None and os.path.dirname(os.path.dirname(plans)) == projects
                 and os.path.basename(os.path.dirname(plans)).endswith(".plans"))
    m = CONVERSION_DATA.fullmatch(name)
    if not (m and in_kernel):
        if not (name.endswith(SAVED_DATA_SUFFIX) and name[:-len(SAVED_DATA_SUFFIX)] and (in_kernel or in_target)):
            return None
        if m:
            # a conversion's name in a project target's folder: the rules judge every file there as saved data with no
            # record, so whether a conversion recorded this one is not known here
            return (f"the saved data file {name!r} is not there: the workspace rules may have removed it once its "
                    "kernel was idle or the disk ran short, as their setting unrecorded_data lets them (the storage "
                    "popover says how they are set), since they keep no record of a project target's conversions. If "
                    "a line of the TOML plan's head names this file, evaluating the Python plan whose sha256 that line "
                    f"gives (its text may still be {m[1] + '.py.prev'!r} beside the plan, or in the plan history) and "
                    "converting it again makes this same file when the evaluation draws the same bytes; otherwise "
                    "save the data again and point the plan at the new file")
        return (f"the saved data file {name!r} is not there, and nothing records how it was made: the workspace "
                "rules may have removed it once its kernel was idle or the disk ran short, as their setting "
                "unrecorded_data lets them (the storage popover says how they are set). Nothing makes it again: save "
                "the data again, or evaluate the Python plan that drew it and convert it again, which saves a new "
                "file whose name records its bytes, and point the plan at that file")
    # a conversion's name proves nothing by itself: the rules let such a file go as a conversion's only while its
    # record holds (serve/space_rules.py:_saved_data), and otherwise as saved data with no record
    return (f"the saved data file {name!r} is not there: its name is the one a conversion of a Python plan gives, "
            "and the workspace rules may have removed it with the kernel's plan inputs once the kernel was idle or "
            "the disk ran short. To get it back, make the Python plan that drew it the kernel's plan again: its "
            "sha256 is on the line of the TOML plan's head that names this file, when the conversion wrote one, and "
            f"the rules removed the file as a conversion's only while {m[1] + '.py.prev'!r} held that text, though "
            "a later save may have put another there, and then only the plan history may still keep it. Saving it "
            "puts the TOML plan aside. Then evaluate it, which needs the serve to run your Python plans, and convert "
            "it again with no #plan block in the kernel's source, which makes this same file when the evaluation "
            "draws the same bytes from the kernel as it was. When no line of the TOML plan's head names this file, "
            "nothing recorded how it was made, and the rules may have removed it as saved data with no record, as "
            "their setting unrecorded_data lets them (the storage popover says how they are set): then nothing "
            "makes it again, so save the data again, or convert again and point the plan at the new file")


def carried_h5_path(owner_dir: str, path: str) -> str:
    """The owner's copy of one legacy H5 binding, keyed by its original spelling."""
    key = hashlib.sha256(path.encode("utf8", "surrogatepass")).hexdigest()
    return os.path.join(owner_dir, INPUTS_DIR, key, 'data.h5')


def pinned_h5_path(owner_dir: str, path: str) -> Optional[str]:
    """The owner's pinned copy of one H5 binding when the carry-over made one, else None. The
    bucket's presence decides, so a link planted there still meets the reader's confinement."""
    if not owner_dir or not path:
        return None
    carried = carried_h5_path(owner_dir, path)
    return carried if os.path.lexists(os.path.dirname(carried)) else None


def project_h5_owner(data_dir: str, pid: str) -> str:
    """The project document's input bucket, separate from plans kept for scratch kernels.
    It travels with the project (items/pack.py:project_id) and project_delete erases it."""
    return os.path.join(data_dir, 'projects', f'{pid}.inputs')


def project_input_layers(doc: dict):
    """The ``input`` layers a project document authors: ``defaults.input`` and each entry's."""
    defaults = doc.get('defaults')
    if isinstance(defaults, dict) and defaults.get('input') is not None:
        yield defaults['input']
    entries = doc.get('entries')
    for entry in (entries.values() if isinstance(entries, dict) else ()):
        if isinstance(entry, dict) and entry.get('input') is not None:
            yield entry['input']


def pinned_input(layer, owner_dir: str):
    """A project document's ``input`` layer with each H5 fill read from the project's pinned copy
    where the carry-over made one, so the run confines that copy as it would the original."""
    if not isinstance(layer, dict):
        return layer
    if layer.get('pattern') == 'h5' and isinstance(layer.get('path'), str):
        pinned = pinned_h5_path(owner_dir, layer['path'])
        return layer if pinned is None else dict(layer, path=pinned)
    return {key: pinned_input(value, owner_dir) for key, value in layer.items()}



def h5_bindings(value):
    """The literal H5 paths in resolved JSON or declarative TOML, without evaluating code."""
    if isinstance(value, dict):
        if isinstance(value.get('path'), str) and (
                value.get('pattern') == 'h5' or isinstance(value.get('dataset'), str)):
            yield value['path']
        if isinstance(value.get('h5'), str) and isinstance(value.get('dataset'), str):
            yield value['h5']
        for child in value.values():
            yield from h5_bindings(child)
    elif isinstance(value, list):
        for child in value:
            yield from h5_bindings(child)


def allowed_roots(cfg: PlanContext) -> list:
    """The realpath of every root, in order: the data dir, the workdir, then each
    ``KSCOPE_H5_ROOTS`` entry; each root once."""
    roots = [cfg.data_dir, cfg.workdir]
    if not getattr(cfg, "private_workspace", False):
        roots += [p for p in os.environ.get(_ROOTS_ENV, "").split(os.pathsep) if p]
    out = []
    for r in roots:
        rp = os.path.realpath(r)
        if rp not in out:
            out.append(rp)
    return out


def under_root(path: str, roots) -> bool:
    """Whether ``path`` lies under one of ``roots``; never inside the share-link store, which no
    route may read whatever link leads there."""
    from ..share_store import inside_share_dir
    if inside_share_dir(path):
        return False
    for root in roots:
        try:
            if os.path.commonpath((root, path)) == root:
                return True
        except ValueError:                     # different drives on Windows
            continue
    return False


def _items_rel(cfg: PlanContext, value: str) -> Optional[str]:
    """The data-dir-relative path ``value`` names when it lies in the data dir's item store (an
    absolute path under ``<data dir>/items``, or a relative one whose first parts are ``items`` and
    an item kind), else None."""
    from .. import items
    data_dir = getattr(cfg, "data_dir", None)
    if not data_dir:
        return None
    if os.path.isabs(value):
        droot = os.path.realpath(data_dir)
        rp = visible_path(value)
        if rp is None:
            return None
        try:
            if os.path.commonpath((os.path.join(droot, "items"), rp)) \
                    != os.path.join(droot, "items"):
                return None
        except ValueError:
            return None
        return os.path.relpath(rp, droot)
    parts = os.path.normpath(value).split(os.sep)
    return value if len(parts) >= 3 and parts[0] == "items" and parts[1] in items.KINDS else None


def item_ref(cfg: PlanContext, path: str) -> Optional[str]:
    """The item reference (``items.ref``) of a path into the data dir's item store, which a
    publication's own path (``items/<kind>/<id>@<nonce>/...``) names too, else None."""
    rel = _items_rel(cfg, path) if isinstance(path, str) and path else None
    if rel is None:
        return None
    parts = os.path.normpath(rel).split(os.sep)
    if len(parts) < 3:
        return None
    return os.path.join("items", parts[1], parts[2].rpartition("@")[0] or parts[2], *parts[3:])


def item_file(cfg: PlanContext, field: str, value):
    """``(value, None)`` for a path outside the data dir's item store; for one inside it, ``(the
    live publication's path, None)``, or a refusal: 404 ``item_gone`` once the item has expired,
    been removed or (for a publication's own path) been replaced, 400 for a path that names no
    item's file."""
    from .. import items
    rel = _items_rel(cfg, value) if isinstance(value, str) and value else None
    if rel is None:
        return value, None
    try:
        return items.resolve(cfg.data_dir, rel), None
    except items.ItemError as e:
        return None, (404 if e.code == "item_gone" else 400,
                      {"ok": False, "stage": "request", "code": e.code,
                       "error": f"'{field}': {e}",
                       # a run's .h5 payload (items/run_payloads.py:payload_id)
                       **({"hint": h5_lifetime_of(cfg.data_dir)} if e.code == "item_gone"
                          and re.search(r"payload/rn_[0-9a-f]{24}\.h5", rel) else {})})


def confined(cfg: PlanContext, field: str, value, want: str = "file"):
    """``(realpath, None)`` or ``(None, (code, payload))``. Order: string,
    confinement, existence, so an outside path never learns whether it exists. A path into the
    item store reads its item's live publication (:func:`item_file`)."""
    if not isinstance(value, str) or not value:
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'{field}' must be a non-empty string "
                                     "(a server-side path)"})
    value, err = item_file(cfg, field, value)
    if err is not None:
        return None, err
    roots = allowed_roots(cfg)
    if not os.path.isabs(value):
        # h5_list returns root-relative paths: first allowed root with the file wins, never the CWD
        for root in roots:
            cand = visible_path(os.path.join(root, value))
            if cand is not None and under_root(cand, roots) and os.path.exists(cand):
                value = cand
                break
        else:
            value = os.path.join(roots[0], value)
    rp = visible_path(value)
    if rp is None or not under_root(rp, allowed_roots(cfg)):
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'{field}' path {value!r} resolves "
                                     "outside the allowed roots (server data "
                                     f"dir, workdir); set {_ROOTS_ENV}=<dir["
                                     f"{os.pathsep}dir...]> to allow "
                                     "additional read roots"})
    ok = (os.path.isdir(rp) if want == "dir" else
          os.path.isfile(rp) if want == "file" else os.path.exists(rp))
    if (not ok and want == "file" and not os.path.lexists(rp)
            and (gone := gone_words(rp, os.path.realpath(cfg.workdir),
                                    os.path.realpath(os.path.join(cfg.data_dir, "projects")))) is not None):
        return None, (404, {"ok": False, "stage": "request", "code": "data_expired", "error": f"'{field}': {gone}"})
    if not ok:
        noun = {"dir": "directory", "file": "file"}.get(want, "file or "
                                                              "directory")
        # a saved data file the rules may have removed, named so that the run looked for it elsewhere (a bare name not
        # beside its plan is looked for under each root: wire.py:_plan_h5_path), still says what may have happened
        hint = {"hint": SAVED_DATA_LIFETIME} if want == "file" and str(value).endswith(SAVED_DATA_SUFFIX) else {}
        return None, (404, {"ok": False, "stage": "request",
                            "error": f"'{field}': no such {noun} {value!r}", **hint})
    return rp, None
