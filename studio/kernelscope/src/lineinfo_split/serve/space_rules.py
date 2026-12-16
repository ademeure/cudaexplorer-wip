"""The workspace's rules for what is made again: a kernel idle for a while loses its caches, its
build leftovers and the plan inputs its plan's recipe draws again; the caches of the kernels still
active go once they hold more than a cap, and their plan inputs once the disk holds less free space
than a floor: builds, caches and plan inputs are temporary, and go too whenever the disk runs out of
space in aggregate, while sources, notes and GPU
results stay.

One pass an hour (serve/server.py:_retention_loop) plans the rules for the serve's workspace. In mode
``on``, the default, it removes what it planned; in ``preview``, which a stored setting keeps, it says what it
would remove, which the storage popover shows (webui/wsdata.js) and the op ``workspace_rules`` lists kernel by
kernel, and removes nothing but what ``plan_inputs`` removes in preview too while it is ``on``, its default: a TOML
plan's own ``inputs.h5`` of a kernel idle ``input_idle_days`` (``acts``). The settings are ``retention.rules``
(lineinfo_split/retention.py): per workspace class, ``shared`` (a serve's own workspace) or ``personal`` (a
person's), the mode, how many days idle each rule waits, how many GiB the active kernels' caches may hold and the
free-space floor.

What each rule removes, and what makes it again:

- caches (``cache_idle_days``): every file serve/space.py:recreatable calls a cache (the product
  cache's entries, the ktime, attempt and SASS-trace memos), but the build memo and its digest
  sidecar (:data:`KEPT_CACHES`), every file of the attempt memo and the pristine cache that a serve
  keeps beside the kernels, in ``<workdir>/.serve-memos/<kernel>/`` (serve/space.py:serve_memo_files),
  and every file of four memo directories of ``.products`` (:data:`RULE_MEMOS`), each of which a
  miss makes again: the product memo with its code maps (rsi_core.identity.CodeMaps: an entry whose map is gone only
  misses), the precompiled headers (clang_setup._keyed_pch builds a missing one), the disassembly
  store (rsi_core.nvdisasm opens a missing store anew) and the launch memo (disk_memo.py, a tier
  under in-process memos). The shadow include tree stays, because a header of the person's own may
  sit in it, and so do the memos not named here and the schedule verdicts.
- build leftovers (``build_idle_days``): space.recreatable's ``build`` files (space.BUILD_FILES)
  of a kernel space.rebuildable allows, never while a phased build waits for its upgrade.
- plan inputs (``input_idle_days``): a TOML plan's shape-point evaluations, a plan's own inputs
  file its evaluation does not read (the "plan inputs" section below), and the data a conversion of a
  Python plan saved (:func:`_saved_data`), never an imported kernel's.
- saved data with no record (``unrecorded_data``): every other saved data file, ``*.data.h5`` right
  in a kernel's plan directory or in its project target's, which records nothing of how it was made,
  so nothing makes it again (the "saved data with no record" section below): with the plan inputs,
  idle ``input_idle_days`` or under the floor (``age_and_floor``, the default), only under the floor
  (``floor_only``), or never (``never``).
- the cap (``active_cache_gib``): when the caches of the kernels not yet idle hold more than it,
  the caches of the longest idle of them go first, until they fit or only those of kernels a page
  shows now (:data:`SHOWN_NOW_NS`) are left, which never go.
- the floor (``free_floor_gib``): when the work directory's disk would hold less free space than it
  once what the pass removes anyway has gone, the plan inputs of the kernels not yet idle go too, and
  their saved data with no record unless ``unrecorded_data`` is ``never`` (under ``floor_only`` that
  of the idle kernels too), the longest idle first, until enough would be free, never those of a
  kernel a page shows now. A floor of 0, a person's workspace's default, turns it off.

A kernel's idle time runs from its last activity (:func:`_published`, :func:`_walk_kernel` and
:func:`note_open`): the newest build, run, capture, comparison, event, failed run or note the item
store holds for it, the newest write of its own files (sources, plans, notes, runs, evaluations) and,
for its saved data with no record alone, of the files right in its project target's plan directory,
never of its caches or build files, which background work writes, and the last time a page said it
shows the kernel, which an open page says every few minutes while someone uses it, so a kernel open in a
tab in use is never idle.

Nothing in use goes. A pass judges each kernel's files again under its family, held exclusively
without waiting (items/family.py), which every request on the kernel holds; build leftovers also
under its build lock, taken without waiting (items/buildlock.py); and a plan's inputs and saved data
under the plan's evaluation lock, taken without waiting (serve/plan_files.py:eval_lock). A kernel a
queued or running run job holds (the ``run_jobs`` head) is passed over whole. What a request was
using stays, counted as in use, and goes at a later pass. Only regular files below the kernel's own
work directory, or right in its project target's plan directory, are judged, and each is removed
through its directory's descriptors, opened from the workdir (or the projects directory) down with
no link followed (nofollow.unlink_beneath), so a rule never reaches another workspace, even when a
directory is swapped for a link partway."""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import threading
from rsi_core import forksafe
import time
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

from . import plan_inputs_proof, space

PARTS = ("caches", "builds", "inputs", "unrecorded")
# the caches the rules keep: the build memo and its digest sidecar, a few KB that spare a build of an
# unchanged state its nvcc run, which takes minutes for the largest kernels
KEPT_CACHES = frozenset({"build_memo.json", ".deps_digests.json"})
# the memo directories of .products whose every file a miss makes again (module docstring)
RULE_MEMOS = frozenset({"prodmemo", "clang-pch", "nvdisasm", ".launchmemo"}) | space.OWNED_MEMOS
# the item kinds whose publication is a kernel's activity: a person's or an agent's work, never a
# store's own upkeep (a verification backfill, a memo key, a retention log, a fetched run payload)
ACTIVITY_KINDS = ("version", "run", "capture", "compare", "event", "failed", "runnote", "vnote")
DAY_NS = space.DAY_NS
GIB = 1 << 30
# the days ahead that the plan says what falls due on, if the kernels stay idle
AHEAD_DAYS = 7
_WHAT = "the workspace rules"

# the last pass of each data dir, for the storage popover and status
_LAST: dict = {}
_LAST_LOCK = forksafe.fresh(threading.Lock())
# the kernels pages show, per data dir: {kernel: when a page last said it shows it} (note_open)
_OPEN: Dict[str, Dict[str, int]] = {}
_OPEN_LOCK = forksafe.fresh(threading.Lock())
# how many kernels one data dir remembers as shown, twins included; past it, the longest unshown are forgotten. Only
# a kernel the workspace holds is noted (handler_api._kernel_open_get), so this is far past any workspace's count
_OPEN_MAX = 1 << 16
# a kernel a page showed this recently is in use: the cap leaves its caches, the floor its plan inputs, and the days
# ahead do not count it, since a page says so every 5 minutes (three says' time)
SHOWN_NOW_NS = 15 * 60 * 10 ** 9


def settings(pol: dict, cls: str) -> dict:
    """The rules one workspace class lives under: ``{class, mode}`` and its settings, one for each
    key of retention.RULE_BOUNDS and retention.RULE_CHOICES."""
    return {"class": cls, **pol["rules"][cls]}


def _settings_of(rules: dict) -> dict:
    """The settings of the rules ``rules`` (:func:`settings`), as a pass reports them: all but the class
    and the mode."""
    return {k: v for k, v in rules.items() if k not in ("class", "mode")}


def _published(data_dir: str) -> Dict[str, int]:
    """``{kernel: newest publication ns}`` of the kinds :data:`ACTIVITY_KINDS`, in one statement."""
    from .. import items
    marks = ",".join("?" * len(ACTIVITY_KINDS))
    with items.reading(data_dir) as db:
        rows = db.execute(f"SELECT kernel, MAX(published_ns) FROM pubs WHERE kernel IS NOT NULL "
                          f"AND kind IN ({marks}) GROUP BY kernel", ACTIVITY_KINDS).fetchall()
    from ..names import kernel_of
    out: Dict[str, int] = {}
    for k, ns in rows:
        if isinstance(ns, int):
            # a reference twin's runs use its kernel's plans (plan_owner), so they are its kernel's too
            for name in {k, kernel_of(k)}:
                out[name] = max(out.get(name, 0), int(ns))
    return out


def note_open(data_dir: str, kernel: str, now_ns: Optional[int] = None) -> None:
    """A page shows kernel ``kernel`` now: that is its activity, and its reference twin's, as a write
    of its files is. A page says so on each load and every 5 minutes while it stays open
    (webui/app_load.js:sayKernelOpen, GET /api/kernel_open), so a kernel open in a tab, even one
    nobody touches, never falls idle. Held in this serve's memory, where its passes run: after a
    restart a page says it again before the first pass, which waits 10 minutes
    (server.py:_RETENTION_FIRST_S)."""
    from ..names import kernel_of, twin_name
    now = time.time_ns() if now_ns is None else int(now_ns)
    base = kernel_of(kernel)
    with _OPEN_LOCK:
        shown = _OPEN.setdefault(os.path.realpath(data_dir), {})
        for name in (base, twin_name(base)):
            shown[name] = max(shown.get(name, 0), now)
        if len(shown) > _OPEN_MAX:
            for name, _t in sorted(shown.items(), key=lambda kv: kv[1])[:len(shown) - _OPEN_MAX]:
                del shown[name]


def _shown(data_dir: str) -> Dict[str, int]:
    """``{kernel: when a page last said it shows it}`` (:func:`note_open`)."""
    with _OPEN_LOCK:
        return dict(_OPEN.get(os.path.realpath(data_dir), {}))


def _shown_at(data_dir: str, name: str) -> int:
    """When a page last said it shows kernel ``name`` (:func:`note_open`), else 0."""
    with _OPEN_LOCK:
        return _OPEN.get(os.path.realpath(data_dir), {}).get(name, 0)


def _busy(data_dir: str) -> set:
    """The kernels a queued or running run job holds: a row of their ``run_jobs`` head not ended."""
    from .. import items
    from ..items.job_keys import HEAD
    from ..names import kernel_of
    out = set()
    for kernel, doc in items.heads.read_all(data_dir, HEAD).items():
        jobs = doc.get("jobs") if isinstance(doc, dict) else None
        if any(isinstance(r, dict) and r.get("ended_ns") is None for r in (jobs or {}).values()):
            out |= {kernel, kernel_of(kernel)}       # a twin's job runs on its kernel's plans
    return out


class _Group(NamedTuple):
    """One plan's inputs that go together (:func:`_input_group`): its plan directory ``parts`` below ``top`` (the work
    directory), the plan's stem there, the inputs file's name, the files in the order they go, each ``(path, lstat)``,
    and whether it is the plan's own inputs file, which goes only from an idle kernel (:func:`_reads_own`)."""
    top: str
    parts: tuple
    stem: str
    f: str
    files: List[Tuple[str, os.stat_result]]
    own: bool


class _Kernel:
    """One kernel's files as a rule sees them: what each rule may remove, and its newest own write."""

    def __init__(self, name: str):
        self.name = name
        self.own_ns = 0
        # the newest write right in its project target's plan directory, which only its saved data with no record
        # counts as activity, so every other part goes as it always has
        self.target_ns = 0
        self.files: Dict[str, List[Tuple[str, os.stat_result]]] = {p: [] for p in PARTS}
        # the plan inputs that go (:func:`_input_groups`)
        self.groups: List[_Group] = []
        # the saved data files a conversion made that go: [(stem, path, lstat, own texts)] (:func:`_saved_data`)
        self.data: List[Tuple[str, str, os.stat_result, set]] = []
        # the saved data files with no record that go (:func:`_unrecorded`)
        self.unrecorded: List[_Unrecorded] = []
        self.facts: dict = {}

    def bytes(self, part: str) -> int:
        return sum(st.st_size for _p, st in self.files[part])

    def own_inputs(self) -> Tuple[int, int]:
        """``(bytes, files)`` of its plans' own inputs files, which the floor never takes (:func:`_remove_inputs`)."""
        own = [st.st_size for g in self.groups if g.own for _p, st in g.files]
        return sum(own), len(own)


def _rule_memo(parts) -> bool:
    """Whether the file at ``parts`` of a kernel's work directory lies in one of :data:`RULE_MEMOS`,
    but for a store rsi_core.nvdisasm set aside as another tool's (``*.pre-door*``), which it keeps."""
    return (len(parts) >= 3 and parts[0] == space.PRODUCTS and parts[1] in RULE_MEMOS
            and not (parts[1] == "nvdisasm" and ".pre-door" in parts[-1]))


def _activity_part(parts, builds: set) -> bool:
    """Whether a write of the file at ``parts`` is the kernel's own activity: a file the size rule
    counts as work, a result or a plan input (serve/space.py:_kernel_files), and no lock file."""
    # a lock, or the record of a removed inputs file the rules wrote themselves (serve/plan_inputs_proof.py)
    if parts[-1].endswith((".lock", plan_inputs_proof.RECORD_SUFFIX)):
        return False
    if parts[0] == "plans" and len(parts) > 1:
        return True
    nested = parts[0] in builds and len(parts) > 1
    part, _made = space._work_part(parts[1:] if nested else parts)
    return part in ("work", "results")


def _walk_kernel(data_dir: str, workdir: str, name: str, texts: "_Texts", targets=None) -> Optional[_Kernel]:
    """Kernel ``name``'s files as the rules see them, its directory walked once through no link, or
    None when its work directory is missing or reached through a link. ``texts``: what the
    workspace's texts say about plan inputs (:class:`_Texts`); ``targets``: the project targets' plan
    directories by kernel (:func:`_target_dirs`), listed now when None."""
    from .phased import pending_path
    kdir = os.path.join(workdir, name)
    if not (space._real_dir(kdir) and space._inside(kdir, workdir)):
        return None
    k = _Kernel(name)
    k.groups = _input_groups(data_dir, workdir, name, texts)
    conversions = _conversion_files(data_dir, workdir, name, texts)
    k.data = _saved_data(conversions)
    k.files["inputs"] = [x for g in k.groups for x in g.files] + [(p, st) for _s, p, st, _o in k.data]
    plan_dirs = _plan_dirs(data_dir, workdir, name, _target_dirs(data_dir) if targets is None else targets)
    # a conversion's file whose record holds goes only as a plan input, once a plan found its bytes match its name;
    # one a plan found not to match goes as saved data with no record, and one no plan has read as it is now (its
    # ctime moved since, say) waits for one, as on main
    held = {path for _f, _m, path, st, _own in conversions if _VERIFIED.get(_verified_key(path, st)) is not False}
    k.unrecorded = _unrecorded(data_dir, workdir, name, texts, held, plan_dirs)
    k.files["unrecorded"] = [(x.path, x.st) for x in k.unrecorded]
    # a write right in its project target's plan directory is activity for its saved data with no record, as a write
    # in its own plans is for every part (a person editing a project target's plan keeps that data)
    for top, parts in plan_dirs[1:]:
        d = os.path.join(top, *parts)
        for f in space._listdir(d):
            if not f.endswith(".lock") and (st := space._regular(os.path.join(d, f))) is not None:
                k.target_ns = max(k.target_ns, st.st_mtime_ns)
    builds = set(space._build_dirs(kdir))
    k.facts["build_dir"] = space.build_dir_of(data_dir, name)
    for d, dirs, files in os.walk(kdir):
        dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
        rel = os.path.relpath(d, kdir)
        for f in files:
            parts = (f,) if rel == "." else (*rel.split(os.sep), f)
            path = os.path.join(d, f)
            st = space._regular(path)
            if st is None:
                continue
            what = space.recreatable(parts, k.facts.get("build_dir"), name)
            if what == "caches" and len(parts) == 1 and f in KEPT_CACHES:
                continue
            if what == "caches" or _rule_memo(parts):
                k.files["caches"].append((path, st))
            elif what == "build":
                if "rebuildable" not in k.facts:
                    k.facts["rebuildable"] = space.rebuildable(data_dir, workdir, name)
                if k.facts["rebuildable"][0] and not os.path.lexists(pending_path(workdir, name)):
                    k.files["builds"].append((path, st))
            elif _activity_part(parts, builds):
                # a plan's evaluation is work too, those the rule removes among them
                k.own_ns = max(k.own_ns, st.st_mtime_ns)
    # its memos a serve keeps beside the kernels, caches as the same memos in its .products are, so every rule, the cap
    # and the size rule's step 0 (free_made_again) take them as those; a write of them is no activity, as of those
    k.files["caches"].extend(space.serve_memo_files(workdir, name))
    return k


# ---- plan inputs ----------------------------------------------------------------------------------
#
# A kernel's plan directory holds each plan's text (``<stem>.toml`` or ``.py``), its evaluation
# (``<stem>.resolved.json``, and ``<stem>.inputs.h5`` when a buffer's bytes are drawn on this host or
# an expected array is stored: plan_launch.py:_write_inputs_h5) and the evaluations of its shape points
# (``<stem>+<shape>.resolved.json`` and ``.inputs.h5``). The rule removes two of them, and only of a
# TOML plan, which evaluates again with no trust grant and no GPU (serve/plan_names.py:_eval_blocker),
# and only of a kernel no import brought (space.imported, space._artifact_import), in its own plan directory only
# (a project target's plan tree, which another kernel's run may launch under, never: :func:`_input_groups`):
#
# - a shape point's evaluation, both files, the inputs file first: a resolved plan whose own inputs file is gone
#   counts as stale (serve/plan_wire.py:_own_inputs_gone), so one left alone, by a crash between the two removals
#   or a removal that failed, is evaluated again, while an inputs file left alone would be judged by no later pass
#   either. A shape point is a cache the serve evaluates again whole when it is missing
#   or stale (serve/plan_lookup.py:_shape_stale and _shape_point), so a run of it after the rule draws it again;
# - a plan's own ``inputs.h5`` that its evaluation does not read: the resolved plan binds no buffer or
#   expected array to it and names no ``h5`` (every buffer is a recipe the worker draws,
#   launch/wire.py:_wire_fill). Such a file is a leftover of an older text, which the evaluation path
#   leaves where it was;
# - a plan's own ``inputs.h5`` that its evaluation reads, when the resolved plan names no other h5 file
#   (:func:`_reads_own_only`): the evaluation drew every byte it holds from the plan's text, so a Run
#   evaluates the plan again when it is gone (serve/plan_wire.py:_own_inputs_gone). It goes only after
#   a record of its bytes (serve/plan_inputs_proof.py), which that Run is checked against (such
#   inputs are a cache, so the setting ``plan_inputs`` removes them in mode preview too).
#
# Either only while the resolved plan is a TOML plan's under today's fill rules (seed_policy.FILL_RULES),
# so the evaluation drawn again is the same bytes. Every other evaluation stays whole; a saved data file goes as a
# conversion's (:func:`_saved_data`) or as saved data with no record (:func:`_unrecorded`). Any file another text
# binds stays (:class:`_Texts`), because another plan may read it (docs/LAUNCH_PLAN.md): a bare name in a text says
# the file beside that text's plan, a path, a header or a project's text says every file of that name (but for
# saved data with no record a project plan's ``<tid>/<name>`` says only that file of the target ``<tid>``:
# _Texts._target_scope), and each ``.h5`` path a text holds says the
# file it resolves to, through any link, as a launch resolves it (launch/wire.py:_plan_h5_path,
# launch/roots.py:confined), as does each link in a plan directory. Python code that reads files or
# mentions ``inputs.h5`` may pick such files where no text says which (space._READS_FILES), so then no
# plan input of the workspace goes.

_INPUTS = ".inputs.h5"
_KERNEL_TEXTS = ("launch_spec.json", "plan_versions.json", "bench_ledger.json")
# what ends a path in a text: spaces, quotes, brackets and the separators of TOML, JSON and Python
_STOPS = re.compile(rb"[\s\"'`=,;:()\[\]{}<>|\x00]+")
# a text written this soon before it was read is read again at the next refresh, since a second write
# within the file system's timestamp tick could leave its signature as it was
_SETTLE_NS = 2 * 10 ** 9
# a template (``{shape}``, ``{n}``) in a path a plan binds, which each shape point fills in
_TEMPLATE = re.compile(r"\{[^{}]*\}")
# a relative H5 spelling's base that stands for each root a launch resolves under at the time
# (_Texts._set_roots), so a retargeted root link counts as a launch would see it
_EACH_ROOT = object()
# why a text cannot be opened when it says nothing to a launch either: gone, reached through a link
# (O_NOFOLLOW), or not readable by the serve, which a launch runs as
_SAYS_NOTHING = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EACCES, errno.EPERM, errno.ENAMETOOLONG})
# the most files on disk one templated path is matched against at a pass; past it every plan input stays
_TEMPLATE_MAX = 4096


def _glob_of(spelled: str) -> str:
    """A templated path as a glob that every filled-in spelling fits, its literal parts escaped."""
    import glob
    return "*".join(glob.escape(part) for part in _TEMPLATE.split(spelled))


def _template_matches(path: str, spelled: str, roots, memo: dict) -> Optional[List[str]]:
    """What the absolute ``path``, which ends with the templated spelling ``spelled`` (so a brace in a
    directory above the spelling is no template), can become on disk now: below its untemplated
    directory, part by part, each templated part matched against the names its directory lists. None
    when that cannot be judged without listing outside the roots, so every plan input stays: a
    templated part in a directory that lies outside every root (a launch may still reach a file below
    it through a link back into the workspace, launch/roots.py:confined), or more than
    ``_TEMPLATE_MAX`` paths that fit, or a directory there that cannot be listed. A literal part is
    only looked up, wherever it lies, as an untemplated path is. A directory that is missing or hidden
    by the read jail holds nothing to fit. ``roots`` are the real paths the walk may list."""
    import fnmatch
    from ..launch.roots import under_root
    from ..toolbox import visible_path
    top = os.path.dirname(path[:len(path) - len(spelled) + spelled.index("{")])
    here = [top]
    for part in path[len(top):].lstrip(os.sep).split(os.sep):
        found, seen = [], set()
        for d in here:
            real = visible_path(d, memo)
            if real is None or real in seen or not os.path.isdir(real):
                continue
            seen.add(real)
            if "{" in part:
                if not under_root(real, roots):
                    return None
                try:
                    names = fnmatch.filter(_list_below(real, roots), _glob_of(part))
                except FileNotFoundError:
                    continue
                except OSError:
                    # not listable, or swapped for a link since: a launch may still open a name in it
                    return None
            else:
                names = [part]
            found += [os.path.join(real, n) for n in names if os.path.lexists(os.path.join(real, n))]
            if len(found) > _TEMPLATE_MAX:
                return None
        here = found
    return here


def _list_below(real: str, roots) -> List[str]:
    """The names in directory ``real``, a real path below one of ``roots``, opened down from that root
    with no link followed (nofollow.open_beneath), so a directory swapped for a link after it was
    judged to lie below the root is refused (OSError) rather than listed."""
    from ..nofollow import open_beneath
    root = next(r for r in roots if real == r or real.startswith(r.rstrip(os.sep) + os.sep))
    parts = [p for p in real[len(root):].split(os.sep) if p]
    flags = os.O_RDONLY | os.O_DIRECTORY
    fd = open_beneath(root, parts, flags) if parts else os.open(root, flags | os.O_CLOEXEC)
    try:
        return os.listdir(fd)
    finally:
        os.close(fd)


def _h5_tokens(data: bytes) -> set:
    """Every path a text holds up to an ``.h5``: the text split at :data:`_STOPS`, and each piece
    cut after each ``.h5`` in it. One split, so no text makes the scan slow."""
    out = set()
    if b".h5" not in data:
        return out
    for piece in _STOPS.split(data):
        j = piece.find(b".h5")
        while j >= 0:
            out.add(piece[:j + 3])
            j = piece.find(b".h5", j + 3)
    return out


def _quoted_h5(data: bytes) -> set:
    """Every quoted string of a text, on one line, that holds an ``.h5``, cut after each one: a path
    with a space in it, which :func:`_h5_tokens` splits."""
    out = set()
    if b".h5" not in data:
        return out
    for quote in (b'"', b"'"):
        for piece in data.split(quote)[1::2]:
            if b".h5" in piece and b"\n" not in piece and len(piece) <= 4096:
                out |= {piece[:j + 3] for j in range(len(piece)) if piece.startswith(b".h5", j)}
    return out


def _parse(data: bytes, base: str):
    """A JSON or TOML text parsed, or None when it is neither or does not parse."""
    try:
        if base.endswith((".json", ".json.prev")):
            return json.loads(data)
        if base.endswith((".toml", ".toml.prev")):
            import tomllib
            return tomllib.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, RecursionError):
        pass
    return None


def _strings(doc) -> list:
    """Every string a parsed text holds, keys too."""
    out, todo = [], [doc]
    while todo:
        v = todo.pop()
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, dict):
            todo.extend(v.keys())
            todo.extend(v.values())
        elif isinstance(v, list):
            todo.extend(v)
    return out


def _bound(data: bytes, base: str) -> Tuple[set, set]:
    """``(tokens, bindings)`` a JSON or TOML text holds beyond its bytes: the ``.h5`` paths of its
    decoded strings, when an escape (a backslash) could spell one the byte scan misses, and every H5
    binding it declares, whatever the file is named (launch/roots.py:h5_bindings), with those of each
    TOML text a JSON text carries as a string (a plan history's rows, an in-file plan's blocks in
    ``plans/infile_plans.json``)."""
    from ..launch.roots import h5_bindings
    if not (b"h5" in data or b"dataset" in data or b"\\" in data):
        return set(), set()
    doc = _parse(data, base)
    if doc is None:
        return set(), set()
    strings = _strings(doc)
    tokens = set()
    if b"\\" in data:
        tokens = _h5_tokens("\n".join(strings).encode("utf-8", "surrogatepass"))
    bindings = set(h5_bindings(doc))
    if base.endswith((".json", ".json.prev")):
        for text in strings:
            if "h5" in text and "=" in text:
                inner = _parse(text.encode("utf-8", "surrogatepass"), ".toml")
                bindings |= set(h5_bindings(inner)) if inner is not None else set()
    return tokens, bindings


def _history_mentions(data: bytes) -> bool:
    """Whether a Python row of a plan history (serve/plan_versions.py) mentions ``inputs.h5``; one
    that does not parse counts as mentioning it."""
    try:
        rows = [r for rs in (json.loads(data).get("plans") or {}).values() for r in rs]
    except (ValueError, AttributeError, TypeError, RecursionError):
        return True
    return any(isinstance(r, dict) and r.get("fmt") != "toml" and isinstance(r.get("text"), str)
               and "inputs.h5" in r["text"] for r in rows)


def _sig(path: str, follow: bool = False):
    """What changes when a file or directory changes: its mode, inode, size and times; None if gone or
    out of reach (``_SAYS_NOTHING``). Any other error (an I/O error) raises, so the pass fails and
    removes nothing rather than take the path for gone."""
    try:
        st = os.stat(path) if follow else os.lstat(path)
    except OSError as e:
        if e.errno in _SAYS_NOTHING:
            return None
        raise
    from ..statkey import from_stat
    return (st.st_mode, *from_stat(st))


class _Text:
    """One text as :class:`_Texts` keeps it: its signature and when it was read; the inputs files and
    saved data it names (``names``, ``{(name, scope, target)}``) and names by a template
    (``globs``, ``{(pattern, scope)}``), where scope is the plan directory a bare name means or None
    for any, and target the project target's plan directory that a project plan's ``<tid>/<name>``
    means when saved data with no record is judged (:meth:`_Texts.says`), else None; the paths its H5
    paths may lead to (``cands``) and the real paths they lead to now (``reals``); and whether it is
    code that may pick plan inputs (``code``); and the sha256 of the bytes read (``digest``, None when none were),
    which tells a text read again while it settles from the one read before, whatever its signature says."""
    __slots__ = ("sig", "read_ns", "names", "globs", "cands", "reals", "code", "digest", "unread")

    def __init__(self, sig, read_ns, names=frozenset(), globs=frozenset(), cands=frozenset(), code=False):
        self.sig, self.read_ns, self.names, self.globs, self.cands, self.code = sig, read_ns, names, globs, cands, code
        self.reals: Optional[frozenset] = frozenset()       # None: some path could not be judged
        self.digest: Optional[str] = None
        self.unread = False                                 # taken as code only because it could not be read whole


class _Texts:
    """What the workspace's plan-scope texts say about plan inputs (serve/space.py:_plan_scope, here
    every directory of the work directory taken as a kernel's): each kernel's plan tree, launch spec,
    plan history and bench ledger, the workspace's plan headers, and each project's documents and plan
    trees, reached through no link. Each text is read once and again only when it changes, and what
    its H5 paths lead to is resolved again at each pass (:meth:`refresh`).

    ``by_name`` maps the name of an inputs file or a saved data file to ``{(text, scope, target)}``,
    ``by_glob`` lists ``(pattern, text, scope)`` of templated names (``a+{shape}.inputs.h5``,
    plan_resolve.point_text), ``by_real`` maps a file's real path to the texts and plan-directory
    links that bind it, ``by_python`` maps ``(saved data name, scope)`` that a Python text spells to
    those texts (:meth:`builds`), and ``keep_all`` says no plan input may go: Python code may pick
    them, or a text holds a path that cannot be judged.
    Paths resolve as a launch resolves them, under the read jail (toolbox.visible_path), from the
    text's directory and each root (launch/roots.py:allowed_roots: ``KSCOPE_H5_ROOTS`` only when
    ``extra_roots``, as outside a person's workspace)."""

    def __init__(self, data_dir: str, workdir: str, extra_roots: bool):
        self.data_dir, self.workdir, self.extra_roots = data_dir, workdir, extra_roots
        self.projects = os.path.join(data_dir, "projects")
        self._set_roots()
        self.dirs: Dict[str, tuple] = {}            # dir -> (role, signature, follow)
        self.texts: Dict[str, _Text] = {}
        self.links: Dict[str, tuple] = {}           # link -> (signature, real path)
        self.lock = threading.Lock()
        self.by_name: Dict[str, set] = {}
        self.by_glob: List[Tuple[str, str, Optional[str]]] = []
        self.by_real: Dict[str, set] = {}
        self.by_python: Dict[Tuple[str, Optional[str]], set] = {}
        self.keep_all = False
        self.keep_why: Optional[str] = None
        with self.lock:
            self._add_dir(workdir, "work", follow=True)
            self._add_dir(self.projects, "projects", follow=True)
            self._index()

    def _set_roots(self) -> None:
        """The real roots a launch resolves a path under now, by the launch's own rule
        (launch/roots.py:allowed_roots), asked again at every refresh as each launch asks, so a
        root link retargeted while the serve runs leads where it leads now; and what a template may
        list: those roots and the projects directory the texts are read from, which may be a link
        out of the data directory."""
        from types import SimpleNamespace
        from ..launch.roots import allowed_roots
        self.roots = allowed_roots(SimpleNamespace(data_dir=self.data_dir, workdir=self.workdir,
                                                   private_workspace=not self.extra_roots))
        self.real_roots = [*self.roots, os.path.realpath(self.projects)]

    def _add_dir(self, d: str, role: str, follow: bool = False) -> None:
        """Take in directory ``d`` and what is below it. Its signature is kept only once it is listed in
        full, so a directory an error stopped part way is listed again at the next refresh."""
        sig = _sig(d, follow)
        listed = sig is None or not stat.S_ISDIR(sig[0]) or self._list(d, role)
        self.dirs[d] = (role, sig if listed else None, follow)

    def _open(self, path: str, flags: int) -> int:
        """A descriptor of ``path``, opened down from the work directory or the projects directory with
        no link followed below it (nofollow.open_beneath), so a directory swapped for a link after it
        was indexed never leads a read into another workspace. OSError when it cannot be opened so."""
        from ..nofollow import open_beneath
        for top in (self.workdir, self.projects):
            if path == top:
                return os.open(top, flags | os.O_CLOEXEC)
            if path.startswith(top + os.sep):
                return open_beneath(top, os.path.relpath(path, top).split(os.sep), flags)
        raise FileNotFoundError(errno.ENOENT, "not below the work or projects directory", path)

    def _list(self, d: str, role: str) -> bool:
        """Take in the entries of directory ``d`` of role ``role`` not yet known: ``work`` (the work
        directory: each directory a kernel's, ``plan_headers`` a tree), ``kernel`` (its texts and its
        ``plans`` tree), ``tree`` (every text, link and directory below) or ``projects``. False when
        ``d`` could not be listed."""
        entries = []
        try:
            fd = self._open(d, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with os.scandir(fd) as it:
                    for e in it:
                        try:
                            link = e.is_symlink()
                            entries.append((e.name, link, not link and e.is_dir(follow_symlinks=False)))
                        except OSError:
                            continue
            finally:
                os.close(fd)
        except OSError:
            return False
        for e_name, link, isdir in entries:
            path = os.path.join(d, e_name)
            if link:
                if role == "tree" and path not in self.links:
                    self.links[path] = self._link(path)
            elif isdir:
                sub = {"work": "tree" if e_name == "plan_headers" else "kernel",
                       "kernel": "tree" if e_name == "plans" else None,
                       "tree": "tree",
                       "projects": "tree" if e_name.endswith((".plans", ".programs")) else None}[role]
                if sub is not None and path not in self.dirs:
                    self._add_dir(path, sub)
            elif path not in self.texts and {"work": False, "kernel": e_name in _KERNEL_TEXTS,
                                             "tree": e_name.endswith(space._TEXT_SUFFIXES),
                                             "projects": e_name.endswith(".json")}[role]:
                self._read(path)
        return True

    @staticmethod
    def _link(path: str) -> tuple:
        from ..toolbox import visible_path
        sig = _sig(path)
        return sig, (visible_path(path) if sig is not None and stat.S_ISLNK(sig[0]) else None)

    def _read(self, path: str) -> None:
        now = time.time_ns()
        sig = _sig(path)
        text = _Text(sig, now)
        if sig is not None and stat.S_ISREG(sig[0]):
            try:
                with os.fdopen(self._open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as f:
                    data = f.read(space._MAX_READ + 1) if stat.S_ISREG(os.fstat(f.fileno()).st_mode) else None
            except OSError as e:
                if e.errno not in _SAYS_NOTHING:
                    # a transient error (no descriptors left, an I/O error): it may bind anything until a
                    # refresh reads it, and with no signature the next refresh does
                    self.texts[path] = text = _Text(None, now, code=True)
                    text.unread = True
                    return
                data = None                          # gone, through a link or unreadable: says nothing
            if data is not None and len(data) > space._MAX_READ:
                text = _Text(sig, now, code=True)    # too large to read whole: it may bind anything
                text.unread = True
            elif data is not None:
                text = _Text(sig, now, *self._says(path, data))
                text.reals = self._resolve(text.cands, {}, {})
            if data is not None:
                text.digest = hashlib.sha256(data).hexdigest()
        self.texts[path] = text

    def _scope(self, path: str) -> Optional[str]:
        """The plan directory a bare name in text ``path`` means, or None for any."""
        rel = os.path.relpath(path, self.workdir).split(os.sep)
        if len(rel) == 2 and rel[1] in _KERNEL_TEXTS:
            return os.path.join(self.workdir, rel[0], "plans")
        if len(rel) >= 3 and rel[1] == "plans" and rel[0] != os.pardir:
            return os.path.dirname(path)
        if path.endswith(".resolved.json"):
            # an evaluation's bare names (its own inputs file) are beside it, a project target's too, so a project
            # plan's evaluation never binds its target kernel's same-named evaluation; its TOML text still binds as it
            # says (343 MiB of one store sat in such kernel copies)
            return os.path.dirname(path)
        return None

    def _target_scope(self, path: str, spelled: str) -> Optional[str]:
        """The project target plan directory that ``spelled`` in text ``path`` means, or None for any: in a project's
        plan tree (``<pid>.plans/``) a spelling ``<tid>/<name>`` is the file of that target, the form a conversion of
        a project target's plan writes, relative to the project's plan directory (serve/plan_ops.py:_freeze_inputs,
        with the stem ``<tid>/<plan>``: serve/plan_names.py:_project_stem), so as saved data with no record is
        judged, one target's plan never binds the same-named file of another. It narrows only while that target
        directory is one and no link, since through a link the spelling may reach any file of its name, which
        :meth:`says` asks as it judges, not once as the text is read. Any other path names every file of its name, and
        so does this one for every other part (:meth:`says`)."""
        rel = os.path.relpath(path, self.projects).split(os.sep)
        tid, sep, name = spelled.partition("/")
        if (len(rel) >= 2 and rel[0] != os.pardir and rel[0].endswith(".plans") and sep and "/" not in name
                and "\\" not in spelled and tid not in ("", ".", "..") and name not in ("", ".", "..")):
            return os.path.join(self.projects, rel[0], tid)
        return None

    def _says(self, path: str, data: bytes) -> Tuple[frozenset, frozenset, frozenset, bool]:
        """``(names, globs, cands, code)`` of one text (:class:`_Text`)."""
        from ..launch.roots import SAVED_DATA_SUFFIX
        base = os.path.basename(path)
        code = False
        if base.endswith(space._PYTHON_TEXTS):
            code = bool(space._READS_FILES.search(data)) or b"inputs.h5" in data
        elif base == "plan_versions.json":
            code = space._history_reads(data) or (b"inputs.h5" in data and _history_mentions(data))
        scope = self._scope(path)
        names, globs, cands = set(), set(), set()
        try:
            tokens, bindings = _bound(data, base)
        except RecursionError:
            # nested too deep to read whole: it may bind anything, so no plan input goes while it is there
            tokens, bindings, code = set(), set(), True
        tokens |= _h5_tokens(data) | _quoted_h5(data)
        for spelled in {os.fsdecode(t) for t in tokens} | {b for b in bindings if b}:
            name = re.split(r"[/\\]", spelled)[-1]
            where = scope if name == spelled else None
            if "{" in name:
                # a template a shape point fills in (plan_resolve.point_text): every name it can become
                globs.add((_glob_of(name), where))
            elif name.endswith((_INPUTS, SAVED_DATA_SUFFIX)):          # a conversion's name ends so too
                target = self._target_scope(path, spelled) if name.endswith(SAVED_DATA_SUFFIX) else None
                names.add((name, where, target))
            if os.path.isabs(spelled):
                cands.add((None, spelled))
            else:
                cands.update(((os.path.dirname(path), spelled), (_EACH_ROOT, spelled)))
        suffix = SAVED_DATA_SUFFIX.encode()
        if base.endswith(space._PYTHON_TEXTS) and b"%" in data and suffix in data:
            for line in data.split(b"\n"):              # a line as _quoted_h5 reads one, a carriage return within it
                if b"%" in line and suffix in line:
                    # a line that spells a saved data name beside a %, which may be a printf format ("%s.data.h5" %
                    # stem), may build any such name, whatever its tokens read as: the bare suffix, which names no file
                    # the rules judge (_data_stem refuses it), so that _Texts.builds keeps every saved data file with
                    # no record in this text's scope, or anywhere when the line holds a folder separator
                    names.add((SAVED_DATA_SUFFIX, None if b"/" in line or b"\\" in line else scope, None))
        return frozenset(names), frozenset(globs), frozenset(cands), code

    def _resolve(self, cands, memo: dict, bases: dict) -> Optional[frozenset]:
        """The real paths that the paths ``cands`` (``(base, spelling)``, the base None for an
        absolute spelling or ``_EACH_ROOT`` for each of the roots now) lead to now, each looked at
        only where the read jail lets this process look (toolbox.visible_path): a bare name in a
        directory with one lstat, a templated path by what it can become on disk now
        (:func:`_template_matches`, so a link or a directory it names counts), anything else through
        visible_path. None when a path cannot be judged, and every plan input then stays. A spelling no
        system call takes (a NUL, a lone surrogate) binds nothing. ``memo`` is visible_path's and
        ``bases`` keeps each directory's real path."""
        from ..toolbox import visible_path
        out = set()
        each = [(b, s) for base, s in cands for b in (self.roots if base is _EACH_ROOT else (base,))]
        for base, spelled in each:
            path = spelled if base is None else os.path.join(base, spelled)
            try:
                if "{" in spelled:
                    found = _template_matches(path, spelled, self.real_roots, memo)
                    if found is None:
                        return None
                    out.update(r for r in (visible_path(f, memo) for f in found) if r is not None)
                    continue
                if base is not None and not re.search(r"[/\\]", spelled) and spelled not in (".", ".."):
                    st = os.lstat(path)
                    if not stat.S_ISLNK(st.st_mode):
                        if base not in bases:
                            bases[base] = visible_path(base, memo)
                        if bases[base] is not None:
                            out.add(os.path.join(bases[base], spelled))
                        continue
                real = visible_path(path, memo)
                if real is not None and os.path.lexists(path):
                    out.add(real)
            except (OSError, ValueError):
                continue
        return frozenset(out)

    def _index(self) -> None:
        from ..launch.roots import SAVED_DATA_SUFFIX
        by_name: Dict[str, set] = {}
        by_real: Dict[str, set] = {}
        by_glob = []
        by_python: Dict[Tuple[str, Optional[str]], set] = {}
        keep_all = False
        for path, t in self.texts.items():
            keep_all = keep_all or t.code or t.reals is None
            python = path.endswith(space._PYTHON_TEXTS)
            for name, scope, target in t.names:
                by_name.setdefault(name, set()).add((path, scope, target))
                if python and name.endswith(SAVED_DATA_SUFFIX):
                    by_python.setdefault((name, scope), set()).add(path)
            by_glob += [(pattern, path, scope) for pattern, scope in t.globs]
            for real in t.reals or ():
                by_real.setdefault(real, set()).add(path)
        for path, (_sig_, real) in self.links.items():
            if real is not None:
                by_real.setdefault(real, set()).add(path)
        self.by_name, self.by_glob, self.by_real, self.keep_all = by_name, by_glob, by_real, keep_all
        # why keep_all keeps every input, as free_old's answer says it: a text's own code, else one that could not be
        # read whole or a path that cannot be judged, never both as code that reads files
        self.keep_why = None if not keep_all else (
            "reads" if any(t.code and not t.unread for t in self.texts.values()) else "unread")
        self.by_python = by_python

    def refresh(self, resolve: bool = False, ours=frozenset()) -> bool:
        """Read again every text that changed, take in every text, link and directory made, and drop
        those gone, since the last read: one lstat of each known directory, text and link. With
        ``resolve``, as each pass begins, also resolve again every text's H5 paths, so a link made or
        changed since a text was read counts. -> whether anything changed: a text, link or directory made or
        gone, a text whose signature changed (one made unreadable, unparsable or written while it was read among
        them), or one read again while it settles whose bytes differ now, apart from ``ours``, the paths the
        caller removed itself (a directory whose signature changed only because a file in it was removed or made,
        and no text, link or directory with it, has not changed)."""
        with self.lock:
            changed = dirty = False
            try:
                self._set_roots()                    # as a launch asks them now, for every text read below
                for d, (role, sig, follow) in list(self.dirs.items()):
                    now = _sig(d, follow)
                    if now == sig:
                        continue
                    dirty = True
                    if now is None and role not in ("work", "projects"):
                        del self.dirs[d]                 # its texts and links go one by one below
                        changed = True
                        continue
                    known = len(self.dirs) + len(self.texts) + len(self.links)
                    self._add_dir(d, role, follow)
                    # entries are only taken in here, never dropped, so a count that grew says something was made
                    if self.dirs[d][1] is None or len(self.dirs) + len(self.texts) + len(self.links) != known:
                        changed = True               # an entry made, or a directory that could not be listed
                for path, t in list(self.texts.items()):
                    now = _sig(path)
                    if now is None:
                        del self.texts[path]
                        dirty = True
                        changed = changed or path not in ours
                    elif now != t.sig:
                        self._read(path)
                        changed = dirty = True
                    elif t.sig is not None and t.read_ns - t.sig[4] < _SETTLE_NS:
                        # a text read too soon after its last change is read again until it settles, and counts as
                        # changed when its bytes differ, which its signature may not show yet, or its H5 paths lead
                        # elsewhere now
                        self._read(path)
                        dirty = True
                        if self.texts[path].digest != t.digest or self.texts[path].reals != t.reals:
                            changed = True
                for path, rec in list(self.links.items()):
                    now = self._link(path)
                    if now[0] is None:
                        del self.links[path]
                        changed = dirty = True
                    elif now != rec:
                        self.links[path] = now
                        changed = dirty = True
                if resolve:
                    memo: dict = {}
                    bases: dict = {}
                    for t in self.texts.values():
                        reals = self._resolve(t.cands, memo, bases)
                        if reals != t.reals:
                            t.reals = reals
                            changed = dirty = True
            finally:
                # what changed before an error counts too, so a refresh that fails part way never
                # leaves the index behind what it took in
                if dirty or changed:
                    self._index()
        return changed

    def says(self, path: str, own: set, narrow: bool = False) -> bool:
        """Whether a text not in ``own`` (the file's own texts, such as its resolved plan), or a link,
        binds the file ``path``: by its name, by a template its name fits, or by its real path. With
        ``narrow``, as a plain name of saved data with no record is judged, a project plan's ``<tid>/<name>``
        binds only that target's file, while that target's directory is one and no link
        (:meth:`_target_scope`)."""
        import fnmatch
        d, base = os.path.split(path)

        def elsewhere(target) -> bool:
            return narrow and target is not None and target != d and space._real_dir(target)
        if any(text not in own and scope in (None, d) and not elsewhere(target)
               for text, scope, target in self.by_name.get(base, ())):
            return True
        if any(text not in own and scope in (None, d) and fnmatch.fnmatchcase(base, pattern)
               for pattern, text, scope in self.by_glob):
            return True
        return any(text not in own for text in self.by_real.get(os.path.realpath(path), ()))

    def builds(self, path: str, own) -> bool:
        """Whether a Python text not in ``own`` may build the saved data file ``path``'s name: one that spells an end
        of it, as code that builds a name does (``stem + ".data.h5"``, ``stem + "_in.data.h5"``), in that text's
        scope; a line with a ``%`` beside a saved data name, which may be a printf format, spells the bare suffix, so
        it may build any (:meth:`_says`). Only saved data with no record is judged so (:func:`_kept`); it errs toward
        keeping, and a name built any other way binds nothing. Each end of the name that is a saved data name is
        looked up whole in ``by_python``, with the file's folder as the scope and with none: at most twice a file
        name's length of lookups and no pattern, so no text, however long or many its names, makes it slow."""
        from ..launch.roots import SAVED_DATA_SUFFIX
        d, base = os.path.split(path)
        ends = (base[i:] for i in range(len(base) - len(SAVED_DATA_SUFFIX) + 1))
        return any(text not in own
                   for end in ends for scope in (d, None) for text in self.by_python.get((end, scope), ()))


# each workspace's texts, kept between passes so a pass reads only the texts that changed
_TEXTS: Dict[Tuple[str, str, bool], _Texts] = {}
_TEXTS_LOCK = forksafe.fresh(threading.Lock())


def _texts(data_dir: str, workdir: str, extra_roots: bool) -> _Texts:
    """The workspace's texts (:class:`_Texts`), read through and resolved again now."""
    key = (data_dir, workdir, extra_roots)
    with _TEXTS_LOCK:
        got = _TEXTS.get(key)
        if got is None:
            if len(_TEXTS) >= 8:
                _TEXTS.clear()
            _TEXTS[key] = _Texts(data_dir, workdir, extra_roots)
            return _TEXTS[key]
    got.refresh(resolve=True)
    return got


def _imported(data_dir: str, workdir: str, name: str) -> bool:
    """Whether an import brought kernel ``name``, or its artifact cannot say it did not."""
    return space.imported(data_dir, workdir, name) or space._artifact_import(data_dir, name) is not False


def _evaluation(path: str) -> Tuple[Optional[dict], bytes]:
    """The resolved plan at ``path`` and its bytes, or ``(None, b"")`` when it cannot be read whole."""
    from ..nofollow import read_regular
    try:
        raw = read_regular(path, max_bytes=space._MAX_READ)
        return json.loads(raw), raw
    except (OSError, ValueError, RecursionError):
        return None, b""


def _input_group(d: str, f: str, names: set, texts: _Texts) -> Optional[List[Tuple[str, os.stat_result]]]:
    """The files that go for the inputs file ``f`` of plan directory ``d`` (holding ``names``), in the
    order they go, or None when it stays (the "plan inputs" section above)."""
    from ..seed_policy import FILL_RULES
    x = f[:-len(_INPUTS)]
    stem, plus, _shape = x.partition("+")
    # a TOML plan's, and only while its text is there: an evaluation is never revived without it
    if not stem or stem + ".py" in names or space._regular(os.path.join(d, stem + ".toml")) is None:
        return None
    h5, rj = os.path.join(d, f), os.path.join(d, x + ".resolved.json")
    st, rst = space._regular(h5), space._regular(rj)
    if st is None or rst is None:
        return None
    doc, raw = _evaluation(rj)
    if not (isinstance(doc, dict) and doc.get("format") == "toml" and doc.get("fill_rules") == FILL_RULES):
        return None
    # a plan's own inputs file only when its evaluation reads no h5 file at all, or none but this one (_reads_own_only),
    # which goes after a record of its bytes (_remove_inputs)
    if not plus and (doc.get("h5") or b".h5" in raw) and not _reads_own_only(d, f, doc):
        return None
    if texts.says(h5, own={rj}):
        return None
    # the inputs file first: a removal cut short between the two (a crash) leaves the resolved plan without the file it
    # names, which a Run takes for stale and evaluates again (serve/plan_wire.py:_own_inputs_gone), where the other
    # order would leave an inputs file no later pass can judge without its resolved plan
    return [(h5, st), (rj, rst)] if plus else [(h5, st)]


def _reads_own_only(d: str, f: str, doc) -> bool:
    """Whether the resolved plan ``doc`` beside the inputs file ``f`` in plan directory ``d`` names that file as its
    own (``h5``) and no other h5 file anywhere, nor does the TOML plan's text: then its evaluation drew every byte the
    file holds, and evaluating it again draws them again."""
    import tomllib
    from ..nofollow import read_regular
    if not isinstance(doc, dict) or doc.get("h5") != f:
        return False
    try:
        # the text's keys and values, not its comments, which often say ".h5" (a lesson's "the .h5 keeps all of y")
        text = tomllib.loads(read_regular(os.path.join(d, f[:-len(_INPUTS)] + ".toml"),
                                          max_bytes=space._MAX_READ).decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return False                                 # unreadable or not TOML: it stays
    seen, stack = [], [doc, text]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            stack.extend(x.keys())
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
        elif isinstance(x, str) and ".h5" in x:
            seen.append(x)
    return all(s == f for s in seen)


def _reads_own(d: str, f: str) -> bool:
    """Whether plan directory ``d``'s evaluation beside the inputs file ``f`` reads it (:func:`_reads_own_only`)."""
    return _reads_own_only(d, f, _evaluation(os.path.join(d, f[:-len(_INPUTS)] + ".resolved.json"))[0])


def _readable(top: str, parts) -> bool:
    """Whether the file ``parts`` below ``top`` opens for reading, through no link, and gives its first byte: one
    that does not may hold anything, so the owner's free keeps it."""
    from ..nofollow import open_beneath
    try:
        fd = open_beneath(top, list(parts), os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        os.read(fd, 1)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _input_groups(data_dir: str, workdir: str, name: str, texts: _Texts) -> List[_Group]:
    """The plan inputs of kernel ``name`` the rule removes, each group in the order it goes, of its own plan directory
    only. A project target's plan tree (``<data_dir>/projects/<pid>.plans/<tid>/``) is never reached: another kernel's
    run may launch under such a plan (``plan: {project, target}``) holding none of this kernel's family, so no hold the
    rules take keeps it."""
    out = _plan_input_groups(workdir, name, texts)
    if out and _imported(data_dir, workdir, name):
        return []
    return out


def _plan_input_groups(workdir: str, name: str, texts: _Texts) -> List[_Group]:
    """:func:`_input_groups` for a kernel no import brought, read from its files alone."""
    if texts.keep_all:
        return []
    out = []
    parts = (name, "plans")
    d = os.path.join(workdir, *parts)
    if space._real_dir(d):
        names = set(space._listdir(d))
        for f in sorted(names):
            if f.endswith(_INPUTS) and (group := _input_group(d, f, names, texts)) is not None:
                out.append(_Group(workdir, parts, f[:-len(_INPUTS)].partition("+")[0], f, group,
                                  "+" not in f and _reads_own(d, f)))
    return out


# ---- the owner's free of plan inputs drawn again from their seeds -----------------------------------
#
# The free of old data (serve/space.py:free_old) takes, when its optional line ``seed_inputs`` is on, the
# plan inputs this rule calls made again (:func:`_input_group`): a TOML plan's evaluation whose text is
# there, drawn under today's fill rules (seed_policy.FILL_RULES), with no h5 file bound but its own and no
# other text binding it, of a kernel no import brought. A Run draws such a file again from its seeds and
# checks the bytes against the record kept of them (serve/plan_inputs_proof.py), in 0.1 to 0.3 s at 1 MB,
# 0.6 to 0.8 s at 100 MB and 6 s at 1 GiB on the host. It never takes a Python plan's saved data
# (``<stem>.<sha>.data.h5``), frozen data (``<stem>.data.h5``), an import's launch file (``.launch_<id>.h5``), a
# carried copy (``.inputs/<sha>/data.h5``, ``projects/<pid>.inputs``) or ``made_up.json``, none of which ends
# in ``.inputs.h5`` in a kernel's own plan directory.

def _old_groups(workdir: str, name: str, texts: _Texts, before_ns: int) -> List[_Group]:
    return [g for g in _plan_input_groups(workdir, name, texts)
            if all(st.st_mtime_ns < before_ns for _p, st in g.files)]


def _unvisited(groups: List[_Group], visited: Optional[set]) -> List[_Group]:
    """``groups`` but those ``visited`` holds (``(plan directory, inputs file)``, :func:`_remove_inputs`)."""
    return [g for g in groups if not visited or (os.path.join(g.top, *g.parts), g.f) not in visited]


def regenerable_inputs(data_dir: str, workdir: str, before_ns: int, imported: set) -> List[Tuple[str, int]]:
    """``[(path, bytes)]`` of the plan inputs a Run draws again from their seeds (the section above), last
    written before ``before_ns``, of every kernel folder of ``workdir`` but those in ``imported``. It reads
    files only, with lstat and plain reads through no link, and never the item store, so it may run on a
    live workspace read-only."""
    from .. import items
    texts = _texts(data_dir, workdir, extra_roots=True)
    return [(path, st.st_size) for name in sorted(space._listdir(workdir))
            if name not in imported and items.family.kernel_ok(name) and not name.startswith(".")
            for g in _old_groups(workdir, name, texts, before_ns) for path, st in g.files]


# how long the owner's free means to hold one kernel for its seed-drawn inputs at a time, from taking its family: past
# it, the groups left wait for the next hold (:func:`free_regenerable`'s ``more``). The group under way when it passes
# finishes first (its proof record and the texts' refresh), and the first group is always judged, so a hold lasts
# this long, or the hold's scans of the plan inputs and of the texts when they take longer, plus at most one group
SEED_HOLD_S = 2.0


def free_regenerable(data_dir: str, workdir: str, name: str, before_ns: int, texts: _Texts,
                     stop=lambda: False, seen: Optional[dict] = None, until: Optional[float] = None) -> dict:
    """Remove kernel ``name``'s plan inputs that :func:`regenerable_inputs` lists, as a pass of the rules
    removes them (:func:`_remove_inputs`: each plan's under its evaluation lock, judged again under it, the
    plan's own file after a record of its bytes), under the kernel's family held exclusively without waiting,
    for :data:`SEED_HOLD_S` from taking it plus at most one group, and never while a run job holds it, nor once an
    import brought the kernel -> ``{freed, files, in_use_bytes, moved, more, changed, kept}``. The texts are read
    through again with their H5 paths resolved again first and before each group's files go, and the groups left stay
    when anything but the free's own removals changed (``moved``: the caller, serve/space.py:free_old, judges its
    batch again) or when ``stop`` (a release's drain) answers true; ``more``: the hold's time ran out with groups
    left, which the caller frees in its next hold; ``changed``: the kernel was deleted or imported since the caller's
    plan, so nothing went; ``kept``: a text's Python code may pick any plan input, or a path cannot be judged
    (``_Texts.keep_all``), so nothing went. ``seen``, which the caller keeps across its holds: ``visited``, the groups
    a hold judged, which the next passes over; ``removed``, the files removed, which no refresh counts as a change;
    ``kept_by`` and ``kept_paths``, what a group judged here kept, by reason. ``until``: when the hold's time runs out
    (time.monotonic), when the caller took the family first."""
    from .. import items
    seen = {"visited": set(), "removed": set(), "kept_by": {}, "kept_paths": set()} if seen is None else seen
    tally = {"freed": {"inputs": 0}, "files": {"inputs": 0}, "in_use_bytes": 0, **seen}
    k = _Kernel(name)
    k.groups = _unvisited(_old_groups(workdir, name, texts, before_ns), seen["visited"])
    state = ""
    try:
        with items.family.exclusive(data_dir, [name], what=_WHAT, wait_s=0):
            until = time.monotonic() + SEED_HOLD_S if until is None else until
            if name in _busy(data_dir):
                tally["in_use_bytes"] = sum(st.st_size for g in k.groups for _p, st in g.files)
            # a folder nothing claims is the folder line's (space.py), and an import can land between the
            # caller's look and the hold, so both are asked again under it
            elif items.heads.alive(data_dir, name) and not _imported(data_dir, workdir, name):
                k.groups = _unvisited(_old_groups(workdir, name, texts, before_ns), seen["visited"])
                state = _remove_inputs(workdir, k, texts, tally, stop=stop, resolve=True, until=until)
            else:
                state = "changed"
    except items.ItemError:                          # in use, or its lock cannot be had: kept
        tally["in_use_bytes"] = sum(st.st_size for g in k.groups for _p, st in g.files)
    return {"freed": tally["freed"]["inputs"], "files": tally["files"]["inputs"],
            "in_use_bytes": tally["in_use_bytes"], "moved": state == "moved", "more": state == "paused",
            "changed": state == "changed", "kept": state == "kept"}


# A conversion of a Python plan saves the data its evaluation drew as ``<stem>.<sha256>.data.h5`` in the plan's
# directory (serve/plan_ops.py:_freeze_inputs). The name binds the file's bytes and only the conversion writes it, so
# the name is the record of how it was made: evaluating and converting the plan again makes the same file. So such a
# file right in a kernel's own plan directory goes with the plan inputs, while the Python plan's text that drew it is
# still beside it as ``<stem>.py.prev`` (:func:`_made_by_prev`), under the plan's evaluation lock, and a run that asks
# for it then says so (launch/roots.py:gone_words). The name records the bytes, not the text that drew them, so the
# conversion also writes that text's sha256 in the head of its TOML plan (launch/roots.py:maker_line), and the file goes
# only while the TOML plan or its earlier text says so and ``.py.prev`` hashes to it: a later save or conversion puts
# another text aside, and the plan history keeps 64 rows a plan. It stays while a text other than its own binds it
# (:func:`_own_texts`), by name or by path, whether or not the file is there when the text is read: a Python plan
# that reads it, as one converted back from TOML does, which a conversion cannot make it for, another plan, another
# kernel or a project. Any such binder but a Python plan that reads it could have the file back the way its own TOML
# plan does, by converting the Python plan again, so the kernel's plan history counts as its own whole, other plans'
# rows too. It stays too unless its bytes match its name (:func:`_bytes_match`), because otherwise the name records
# nothing. Every other saved data file in a plan directory, a plain ``<stem>.data.h5`` among them, records nothing (an
# older conversion, a person or their code may have written it) and follows the setting ``unrecorded_data`` (the
# "saved data with no record" section below); the pinned copies under ``.inputs/`` stay, and nothing goes while a text
# the rules cannot judge keeps every plan input or of an imported kernel.

# what reading each saved data file found, by (path, inode, size, mtime, ctime): whether its bytes match the sha256
# its name records. A plan reads each new or changed file once, before it walks the kernel and holding no lock
# (:func:`_read_saved_data`); the walk, and the pass under the kernel's locks, only look here, so a file that changed
# since the plan read it waits for the next plan.
_VERIFIED: Dict[tuple, bool] = {}


def _verified_key(path: str, st: os.stat_result) -> tuple:
    from ..statkey import from_stat
    return (path, *from_stat(st))


def _conversion_files(data_dir: str, workdir: str, name: str, texts: _Texts) -> list:
    """``[(file name, its CONVERSION_DATA match, path, lstat, own texts)]``: the saved data files a conversion made in
    kernel ``name``'s plan directory, each beside the Python plan's text that drew it (:func:`_made_by_prev`) and
    bound by no text but its own, whatever their bytes; none of an imported kernel or while a text the rules cannot
    judge keeps every plan input."""
    from ..launch.roots import CONVERSION_DATA
    d = os.path.join(workdir, name, "plans")
    # the read step runs before the walk's checks, so it lists nothing through a kernel folder that is a link either
    if texts.keep_all or not space._real_dir(os.path.join(workdir, name)) or not space._real_dir(d):
        return []
    listing = sorted(space._listdir(d))
    out, made_of, own_of = [], {}, {}
    for f in listing:
        m = CONVERSION_DATA.fullmatch(f)
        if not m or (st := space._regular(os.path.join(d, f))) is None:
            continue
        # each read once for all of a plan's conversions' files, its own texts only once one has its maker beside it
        if m[1] not in made_of:
            made_of[m[1]] = _made_by_prev(workdir, name, m[1])
        if f not in made_of[m[1]]:
            continue
        if m[1] not in own_of:
            own_of[m[1]] = _own_texts(workdir, name, listing, m[1])
        path, own = os.path.join(d, f), own_of[m[1]]
        if not texts.says(path, own):
            out.append((f, m, path, st, own))
    if out and _imported(data_dir, workdir, name):
        return []
    return out


def _saved_data(conversions: list) -> List[Tuple[str, str, os.stat_result, set]]:
    """``[(plan stem, path, lstat, own texts)]``: of a kernel's conversions' files ``conversions``
    (:func:`_conversion_files`), those that go with its plan inputs, each one a plan found matching its name
    (:data:`_VERIFIED`). Reads no file's bytes."""
    return [(m[1], path, st, own) for _f, m, path, st, own in conversions if _VERIFIED.get(_verified_key(path, st))]


def _read_saved_data(data_dir: str, workdir: str, name: str, texts: _Texts, stopping=None) -> None:
    """Read each saved data file of kernel ``name`` that a conversion made and that no plan has read as it is now,
    and remember whether its bytes match its name (:data:`_VERIFIED`). ``stopping`` is asked between the chunks it
    reads, and when it says yes this raises :class:`Stopped`."""
    for f, m, path, st, _own in _conversion_files(data_dir, workdir, name, texts):
        key = _verified_key(path, st)
        if key not in _VERIFIED and (same := _bytes_match(workdir, name, f, st, m[2], stopping)) is not None:
            if len(_VERIFIED) >= 4096:
                _VERIFIED.clear()
            _VERIFIED[key] = same


def _own_texts(workdir: str, name: str, listing: List[str], stem: str, at: Optional[tuple] = None) -> set:
    """The texts that bind a saved data file of plan ``stem`` of kernel ``name`` as their own: the TOML plan a
    conversion wrote and its earlier text, that TOML plan's evaluations (its own and its shape points', not a Python
    plan's, which may read the file), and the kernel's records of its plans (the launch spec, which a launch and the
    ``launch_spec`` op write, the plan history and the bench ledger), counted whole because any binder in them but a
    Python plan that reads the file has it back by converting the Python plan again, or, for a file with no record,
    loses only what the rules let go. ``listing`` is the plan directory, the kernel's own or ``at`` (``(top, parts)``,
    a project target's, :func:`_plan_dirs`)."""
    top, parts = at or (workdir, (name, "plans"))
    k, d = os.path.join(workdir, name), os.path.join(top, *parts)
    own = {os.path.join(k, t) for t in _KERNEL_TEXTS}
    own |= {os.path.join(d, g) for g in listing if g in (stem + ".toml", stem + ".toml.prev")}
    for g in listing:
        if (g == stem + ".resolved.json" or (g.startswith(stem + "+") and g.endswith(".resolved.json"))) and \
                _toml_evaluation(top, parts, g):
            own.add(os.path.join(d, g))
    return own


def _read_beneath(workdir: str, name: str, f: str) -> Optional[str]:
    """The text of the regular file ``f`` in kernel ``name``'s plan directory (:func:`_read_at`)."""
    return _read_at(workdir, (name, "plans"), f)


def _read_at(top: str, parts: tuple, f: str) -> Optional[str]:
    """The text of the regular file ``f`` in the plan directory ``parts`` below ``top``, read through no link below
    ``top`` and as a plan's text is read (UTF-8, universal newlines: plan_names._read_text), or None when it is
    missing, no regular file, longer than :data:`space._MAX_READ` or not UTF-8."""
    from ..nofollow import open_beneath
    try:
        fd = open_beneath(top, (*parts, f), os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        # judged before the descriptor becomes a file object, which a folder's would refuse to become, leaving it open
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = None                                   # the file object closes it now
            text = fh.read(space._MAX_READ + 1)
    except (OSError, UnicodeDecodeError):
        return None
    finally:
        if fd is not None:
            os.close(fd)
    return text if len(text) <= space._MAX_READ else None


def _toml_evaluation(top: str, parts: tuple, g: str) -> bool:
    """Whether the resolved plan ``g`` in the plan directory ``parts`` below ``top``, read through no link, is a TOML
    plan's."""
    try:
        doc = json.loads(_read_at(top, parts, g) or "null")
    except (ValueError, RecursionError):
        return False
    return isinstance(doc, dict) and doc.get("format") == "toml"


def _made_by_prev(workdir: str, name: str, stem: str) -> set:
    """The names of plan ``stem``'s saved data files in kernel ``name``'s plan directory whose Python plan's text is
    still beside them as ``<stem>.py.prev``: those that the plan's TOML text, or its earlier text, records as drawn by
    a Python plan whose text has the sha256 that ``.py.prev`` has (launch/roots.py:maker_line; the hash of
    plan_eval.plan_text_hash for a plan with no #plan block, which a conversion refuses). A ``.py.prev`` that a later
    save or conversion put there, or a live ``<stem>.py`` alone, makes none, and so does a file no TOML text records,
    such as one an older conversion saved. Every text is read through no link."""
    from ..launch.roots import maker_of
    prev = _read_beneath(workdir, name, stem + ".py.prev")
    if prev is None:
        return set()
    sha = hashlib.sha256(prev.encode("utf-8")).hexdigest()
    made = set()
    for ext in (".toml", ".toml.prev"):
        for line in (_read_beneath(workdir, name, stem + ext) or "").splitlines():
            if (record := maker_of(line)) and record[1] == sha:
                made.add(record[0])
    return made


def _bytes_match(workdir: str, name: str, f: str, st: os.stat_result, digest: str, stopping=None) -> Optional[bool]:
    """Whether the saved data file ``f`` in kernel ``name``'s plan directory holds the bytes whose sha256 is
    ``digest``, read whole through no link, ``stopping`` asked between chunks (:class:`Stopped`); None when it cannot
    be read or is no longer the file judged (``st``)."""
    from ..nofollow import open_beneath
    judged = _verified_key("", st)
    try:
        fd = open_beneath(workdir, (name, "plans", f), os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        # judged before the descriptor becomes a file object, as in _read_beneath, so a folder swapped in leaks none
        if _verified_key("", os.fstat(fd)) != judged:
            return None
        with os.fdopen(fd, "rb") as fh:
            fd = None                                   # the file object closes it now
            sha = hashlib.sha256()
            while chunk := fh.read(1 << 24):
                sha.update(chunk)
                if stopping is not None and stopping():
                    raise Stopped(name)
            now = os.fstat(fh.fileno())
    except OSError:
        return None
    finally:
        if fd is not None:
            os.close(fd)
    return sha.hexdigest() == digest if _verified_key("", now) == judged else None


# ---- saved data with no record --------------------------------------------------------------------
#
# Every other saved data file, a regular ``<stem>.data.h5`` right in a kernel's plan directory or right in its project
# target's (``<data_dir>/projects/<pid>.plans/<tid>/``, serve/plan_names.py:_project_stem, whose builds are the kernel
# names.artifact_name(pid, tid)), records nothing of how it was made: an older conversion wrote a plain
# ``<stem>.data.h5`` and merged later conversions' datasets into it (serve/plan_render.py:_freeze_data), a person or
# their code may write one, and a conversion's ``<stem>.<sha256>.data.h5`` counts so too while the record of it does
# not hold (:func:`_saved_data`). So nothing makes it again. Such files go as the plan inputs
# go, and the setting ``unrecorded_data`` says how: with the plan inputs, idle or under the floor
# (``age_and_floor``, the default), only under the floor (``floor_only``), or never (``never``). Each goes under its
# plan's evaluation lock, the kernel's family held, only while no text but its own binds it (:func:`_own_texts`: a
# Python plan that names it keeps it), and a run asking for it then says what may have happened (launch/roots.py:
# gone_words); no record is left in its place. The pinned copies under ``.inputs/`` stay, and so do a project's older
# flat ``<tid>__<stem>`` files, every file of an imported kernel, every file while a text the rules cannot judge
# keeps every plan input, and a file in a kernel's own plans with a twin of its name right in a root
# (:func:`_root_twin`).


class _Unrecorded(NamedTuple):
    """One saved data file with no record: its plan directory (``parts`` below ``top``, the work directory or the
    projects directory), the stem of its plan, whose evaluation lock guards it, and its path and lstat. Its own texts
    (:func:`_own_texts`) are listed again as it is removed, so none is kept here."""
    top: str
    parts: tuple
    stem: str
    path: str
    st: os.stat_result


def _target_dirs(data_dir: str) -> Dict[str, tuple]:
    """``{kernel: (<pid>.plans, tid)}``: each project target's plan directory, ``<data_dir>/projects/<pid>.plans/
    <tid>/``, a directory that is no link, under the kernel its builds are (names.artifact_name, as the serve finds
    it: serve/plan_files.py). Only a name a project or target may have counts (serve/project_ops.py:_ID_RE), so no
    other directory there is read as one, and a kernel that two targets' names would share (the hash in its name
    collides) has none, so their files stay."""
    from ..names import artifact_name
    from .project_ops import _ID_RE
    top = os.path.join(data_dir, "projects")
    found: Dict[str, List[tuple]] = {}
    for entry in sorted(space._listdir(top)):
        pid = entry[:-len(".plans")]
        if not (entry.endswith(".plans") and _ID_RE.fullmatch(pid) and space._real_dir(os.path.join(top, entry))):
            continue
        for tid in sorted(space._listdir(os.path.join(top, entry))):
            if _ID_RE.fullmatch(tid) and space._real_dir(os.path.join(top, entry, tid)):
                found.setdefault(artifact_name(pid, tid), []).append((entry, tid))
    return {name: pairs[0] for name, pairs in found.items() if len(pairs) == 1}


def _plan_dirs(data_dir: str, workdir: str, name: str, targets: Dict[str, tuple]) -> List[Tuple[str, tuple]]:
    """Kernel ``name``'s plan directories as ``(top, parts below top)``: its own first, then its project target's
    (``targets``, :func:`_target_dirs`)."""
    target = targets.get(name)
    return [(workdir, (name, "plans"))] + ([(os.path.join(data_dir, "projects"), target)] if target else [])


def _data_stem(f: str) -> Optional[str]:
    """The stem of the plan that saved data file name ``f`` belongs to (``<stem>.data.h5``, or a conversion's
    ``<stem>.<sha256>.data.h5``), or None when ``f`` names no saved data file."""
    from ..launch.roots import CONVERSION_DATA, SAVED_DATA_SUFFIX
    if not f.endswith(SAVED_DATA_SUFFIX):
        return None
    m = CONVERSION_DATA.fullmatch(f)
    return (m[1] if m else f[:-len(SAVED_DATA_SUFFIX)]) or None


def _root_twin(texts: _Texts, top: str, f: str) -> bool:
    """Whether the saved data file ``f`` right in a kernel's own plan directory (``top`` the work directory) has a
    twin of its name right in a root. A plan names such a file by its bare name, and a run maps a missing bare name to
    its plan directory only when it is a conversion's (launch/wire.py:_plan_h5_path), so once the file went the run
    would read the twin in its place, unseen (launch/roots.py:confined). So it stays."""
    from ..launch.roots import CONVERSION_DATA
    return top == texts.workdir and not CONVERSION_DATA.fullmatch(f) and any(
        os.path.lexists(os.path.join(r, f)) for r in texts.roots)


def _kept(texts: _Texts, top: str, path: str, own) -> bool:
    """Whether the saved data file with no record ``path``, right in a plan directory below ``top``, stays: a text but
    its own ``own`` binds it, another Python text may build its name (:meth:`_Texts.builds`), or it has a twin in a
    root (:func:`_root_twin`). A plain name reads a project plan's ``<tid>/<name>`` as that target's file alone
    (:meth:`_Texts.says` with ``narrow``); a conversion's name reads every text as the plan inputs do, so a
    conversion's file that another text keeps out of them (:func:`_saved_data`) stays here too."""
    from ..launch.roots import CONVERSION_DATA
    f = os.path.basename(path)
    return (texts.says(path, own, narrow=not CONVERSION_DATA.fullmatch(f)) or texts.builds(path, own)
            or _root_twin(texts, top, f))


def _recorded_now(workdir: str, name: str, x: _Unrecorded) -> bool:
    """Whether the saved data file with no record ``x`` has since become one of kernel ``name``'s conversions' files
    whose record holds (:func:`_made_by_prev`) and whose bytes no plan found to differ from its name, as the walk's
    ``held`` reads it (:func:`_walk_kernel`): a ``.py.prev`` or TOML text put back since the walk makes one, and it
    then goes as a plan input alone, once a plan has read it."""
    from ..launch.roots import CONVERSION_DATA
    m = CONVERSION_DATA.fullmatch(os.path.basename(x.path))
    return (m is not None and (x.top, x.parts) == (workdir, (name, "plans"))
            and os.path.basename(x.path) in _made_by_prev(workdir, name, m[1])
            and _VERIFIED.get(_verified_key(x.path, x.st)) is not False)


def _unrecorded(data_dir: str, workdir: str, name: str, texts: _Texts, held: set,
                dirs: List[Tuple[str, tuple]]) -> List[_Unrecorded]:
    """Kernel ``name``'s saved data files with no record that may go (the section above): each regular ``*.data.h5``
    right in one of its plan directories ``dirs`` (:func:`_plan_dirs`) but those of ``held``, the conversions' files
    whose record holds and whose bytes no plan found to differ from their name, which go as plan inputs only
    (:func:`_saved_data`), and that no text but its own binds; none of an imported kernel
    or while a text the rules cannot judge keeps every plan input. Reads no file's bytes."""
    if texts.keep_all:
        return []
    out = []
    for top, parts in dirs:
        d = os.path.join(top, *parts)
        if not space._real_dir(d):
            continue
        listing = sorted(space._listdir(d))
        own_of: Dict[str, frozenset] = {}
        for f in listing:
            stem, path = _data_stem(f), os.path.join(d, f)
            if stem is None or path in held or (st := space._regular(path)) is None:
                continue
            if stem not in own_of:
                own_of[stem] = frozenset(_own_texts(workdir, name, listing, stem, at=(top, parts)))
            if not _kept(texts, top, path, own_of[stem]):
                out.append(_Unrecorded(top, parts, stem, path, st))
    if out and _imported(data_dir, workdir, name):
        return []
    return out


# ---- the plan --------------------------------------------------------------------------------------

def _free_bytes(workdir: str) -> Optional[int]:
    """The free bytes of the work directory's disk for the floor, or None when they cannot be read. No answer
    carries them: on a people front or a public serve they would tell any signed-in person the box's free
    space. Tests read a fixed figure in place of the test machine's disk (tests/conftest.py)."""
    try:
        return shutil.disk_usage(workdir).free
    except OSError:
        return None


class Stopped(Exception):
    """A pass stopped partway, for a release's drain (:func:`plan`'s ``stopping``)."""


def plan(data_dir: str, workdir: str, rules: dict, now_ns: Optional[int] = None,
         listing: bool = False, stopping=None) -> dict:
    """What the rules ``rules`` (:func:`settings`) would remove now, and what falls due over the
    next :data:`AHEAD_DAYS` days if the kernels stay idle. Reads only. The answer:

    - ``schema``, ``t_ns`` (when it was planned), and ``mode``, ``class`` and ``settings``
      (:func:`_settings_of`), the rules it planned under;
    - ``now``: the bytes of each part (:data:`PARTS`) a pass would remove now, and ``files``, how
      many files;
    - ``active_caches_bytes``: the bytes of the caches of kernels not yet idle that the cap leaves;
    - ``ahead``: per day ahead, ``{day, at_ns, caches, builds, inputs, unrecorded}``, what falls due
      that day;
    - ``free_floor_bytes``: the floor of free space on the work directory's disk under which the plan
      inputs, and the saved data with no record, of the kernels not yet idle go too, and under
      ``unrecorded_data`` ``floor_only`` the idle kernels' saved data with no record too (``free_floor_gib``;
      0 turns it off), but not the free
      space itself (:func:`_free_bytes`);
    - ``kept``: ``in_use``, the kernels a run job holds, passed over;
    - ``kernels`` (with ``listing``): per kernel with anything due, ``{kernel, idle_days, caches,
      builds, inputs, unrecorded, why}``, largest first.

    ``_go`` maps each kernel with files due to ``(its last activity, the parts due, the last activity of its saved
    data with no record)``, and ``_texts``
    is what the workspace's texts say about plan inputs (:class:`_Texts`), both for :func:`apply`.
    ``stopping`` is asked before the texts are read again, before each kernel and between the chunks
    of each saved data file the plan reads; when it says yes the plan raises :class:`Stopped`. A
    drain that stands when the plan begins so costs no read of the workspace, and one that begins
    meanwhile waits for the texts' read, one kernel's walk or one chunk of 16 MiB, at most."""
    from .. import items
    if stopping is not None and stopping():
        raise Stopped("")
    now = time.time_ns() if now_ns is None else int(now_ns)
    published = _published(data_dir)
    shown = _shown(data_dir)
    busy = _busy(data_dir)
    texts = _texts(data_dir, workdir, extra_roots=rules["class"] == "shared")
    idle_ns = {p: int(float(rules[f"{w}_idle_days"]) * DAY_NS)
               for p, w in (("caches", "cache"), ("builds", "build"), ("inputs", "input"), ("unrecorded", "input"))}
    unrecorded = rules["unrecorded_data"]
    targets = _target_dirs(data_dir)
    cap = int(float(rules["active_cache_gib"]) * GIB)
    go: Dict[str, Tuple[int, set, int]] = {}
    idle_inputs = set()                          # the kernels whose plan inputs are due by idle time, not the floor
    lasts: Dict[str, Tuple[int, int]] = {}       # kernel -> (last activity, that of its saved data with no record)
    out_now = dict.fromkeys(PARTS, 0)
    nfiles = dict.fromkeys(PARTS, 0)
    ahead = [dict(day=i + 1, at_ns=now + (i + 1) * DAY_NS, **dict.fromkeys(PARTS, 0))
             for i in range(AHEAD_DAYS)]
    # the kernels whose caches are not yet due, and those whose plan inputs or saved data with no record the floor
    # may take: (last activity, name, the part (waiting only), bytes, files, the day ahead they are counted on,
    # whether a page shows it now), numbers only, so a large workspace's file lists are not all held at once
    active: List[Tuple[int, str, int, int, Optional[int], bool]] = []
    waiting: List[Tuple[int, str, str, int, int, Optional[int], bool]] = []
    rows: Dict[str, dict] = {}
    in_use = []
    for name in space._claimed(data_dir):
        if stopping is not None and stopping():
            raise Stopped(name)
        if not items.family.kernel_ok(name):
            continue
        if name in busy:
            in_use.append(name)
            continue
        _read_saved_data(data_dir, workdir, name, texts, stopping)
        k = _walk_kernel(data_dir, workdir, name, texts, targets=targets)
        if k is None:
            continue
        if unrecorded == "never":
            k.files["unrecorded"] = []
        last = max(published.get(name, 0), k.own_ns, shown.get(name, 0))
        # saved data with no record counts a write in the project target's plan directory too
        last_u = max(last, k.target_ns)
        lasts[name] = (last, last_u)
        shown_now = now - shown.get(name, 0) < SHOWN_NOW_NS
        due = set()
        day_of = dict.fromkeys(PARTS)
        for part in PARTS:
            if not k.files[part] or (part == "unrecorded" and unrecorded == "floor_only"):
                continue                            # under floor_only, saved data with no record waits for the floor
            at = (last_u if part == "unrecorded" else last) + idle_ns[part]
            if at <= now:
                due.add(part)
            else:
                day = (at - now) // DAY_NS
                if day < AHEAD_DAYS and not shown_now:
                    ahead[day][part] += k.bytes(part)
                    day_of[part] = day
        if "caches" not in due and k.files["caches"]:
            active.append((last, name, k.bytes("caches"), len(k.files["caches"]), day_of["caches"], shown_now))
        for part in ("inputs", "unrecorded"):
            # what the floor may take: of the plan inputs, not a plan's own inputs file, which waits for its idle time
            b, n = k.bytes(part), len(k.files[part])
            if part == "inputs":
                b, n = b - k.own_inputs()[0], n - k.own_inputs()[1]
            if part not in due and n:
                waiting.append((last_u if part == "unrecorded" else last, name, part, b, n, day_of[part], shown_now))
        if "inputs" in due:
            idle_inputs.add(name)
        if due:
            go[name] = (last, due, last_u)
            rows[name] = {"kernel": name, "idle_days": round((now - last) / DAY_NS, 2),
                          **{p: k.bytes(p) if p in due else 0 for p in PARTS}, "why": sorted(due)}
            for part in due:
                out_now[part] += k.bytes(part)
                nfiles[part] += len(k.files[part])

    def take(part: str, why: str, last: int, name: str, b: int, n: int, day: Optional[int]) -> None:
        # a part of a kernel not yet idle goes now, and no longer falls due on the day ahead it was counted on
        if day is not None:
            ahead[day][part] -= b
        go.setdefault(name, (lasts[name][0], set(), lasts[name][1]))[1].add(part)
        out_now[part] += b
        nfiles[part] += n
        row = rows.setdefault(name, {"kernel": name, "idle_days": round((now - last) / DAY_NS, 2),
                                     **dict.fromkeys(PARTS, 0), "why": []})
        row[part] += b
        row["why"] = sorted(set(row["why"]) | {why})
    # the cap: the active kernels' caches, the longest idle first, until the rest fit or only kernels a page shows
    # now are left
    held = sum(b for _t, _n, b, _f, _d, _s in active)
    for last, name, b, n, day, shown_now in sorted(active):
        if held <= cap:
            break
        if not shown_now:
            held -= b
            take("caches", "cap", last, name, b, n, day)
    # the floor: when the work directory's disk would hold less free space than the floor once what this pass
    # removes anyway has gone, the plan inputs and saved data with no record not yet due (of kernels not yet idle,
    # and under floor_only that data of idle ones too), the longest idle first, until enough would be free, never of
    # a kernel a page shows now (a run job's kernels are passed over above)
    floor = int(float(rules["free_floor_gib"]) * GIB)
    free = _free_bytes(workdir) if floor else None
    short = floor - free - sum(out_now.values()) if free is not None else 0
    for last, name, part, b, n, day, shown_now in sorted(waiting):
        if short <= 0:
            break
        if not shown_now:
            short -= b
            take(part, "floor", last, name, b, n, day)
    out = {"schema": "kernelscope/workspace-rules@1", "t_ns": now,
           "mode": rules["mode"], "class": rules["class"], "settings": _settings_of(rules),
           "now": out_now, "files": nfiles, "ahead": ahead, "active_caches_bytes": held, "free_floor_bytes": floor,
           "kept": {"in_use": sorted(in_use), "plan_inputs_all_kept": texts.keep_all},
           "_go": go, "_idle_inputs": idle_inputs, "_texts": texts}
    if listing:
        out["kernels"] = sorted(rows.values(), key=lambda r: (-sum(r[p] for p in PARTS), r["kernel"]))
    return out


# ---- removing what a plan says --------------------------------------------------------------------

def _delete_judged(tally: dict, part: str, top: str, path: str, st) -> bool:
    """Delete the file at ``path`` below ``top`` (the work directory, or the projects directory for a project
    target's saved data) if it is still the regular file judged (``st``), reached through no link below ``top``
    (nofollow.unlink_beneath), count it, and say whether it went."""
    from ..nofollow import unlink_beneath
    rel = os.path.relpath(path, top)
    parts = rel.split(os.sep)
    if os.path.isabs(rel) or os.pardir in parts or not unlink_beneath(top, parts, st):
        return False
    tally["freed"][part] += st.st_size
    tally["files"][part] += 1
    return True


def _eval_lock_free(workdir: str, name: str, stem: str) -> Optional[int]:
    """Plan ``stem``'s evaluation lock of kernel ``name`` taken without waiting (:func:`_lock_beneath`)."""
    return _lock_beneath(workdir, (name, "plans"), stem)


def _lock_beneath(top: str, parts: tuple, stem: str) -> Optional[int]:
    """The evaluation lock of plan ``stem`` in the plan directory ``parts`` below ``top`` taken without waiting -> its
    fd, or None when another holds it or it cannot be opened (serve/plan_files.py:eval_lock, which a project target's
    plan takes as ``<tid>/<stem>`` of ``<pid>.plans``, so in the same file). Opened with no link followed below
    ``top``, so it is never made outside that plan directory."""
    from ..nofollow import open_beneath
    try:
        fd = open_beneath(top, (*parts, stem + ".eval.lock"), os.O_CREAT | os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        # held only when a regular file, as plan_ops._shared_eval_lock holds it
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a regular file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def _remove_unrecorded(k: _Kernel, texts: _Texts, tally: dict, unshown=lambda: True) -> None:
    """Remove kernel ``k``'s saved data files with no record (:func:`_unrecorded`), each under its plan's evaluation
    lock taken without waiting and judged again under it: the texts are read through again and their paths resolved
    again, so a binding saved or a link changed since the walk or the file before counts; the kernel must still be
    unshown (a page's say takes no hold, so one may come at any moment, and once one has, the rest stay); no text but
    its own, listed again, may bind it; it must not have become a conversion's file whose record holds
    (:func:`_recorded_now`); and it must still be the file judged (its ctime too, which the unlink does not compare),
    looked at last so the unlink follows at once."""
    for x in k.unrecorded:
        if not unshown():
            return
        fd = _lock_beneath(x.top, x.parts, x.stem)
        if fd is None:
            tally["in_use_bytes"] += x.st.st_size
            continue
        try:
            # every text read through again, and what each of its H5 paths leads to now, so a link changed counts
            texts.refresh(resolve=True)
            if texts.keep_all or not unshown():
                return
            # its own texts listed again too, so an evaluation that is a Python plan's now binds it
            own = _own_texts(texts.workdir, k.name, sorted(space._listdir(os.path.join(x.top, *x.parts))), x.stem,
                             at=(x.top, x.parts))
            if (not _kept(texts, x.top, x.path, own) and not _recorded_now(texts.workdir, k.name, x)
                    and (now := space._regular(x.path)) is not None
                    and _verified_key(x.path, now) == _verified_key(x.path, x.st)):
                _delete_judged(tally, "unrecorded", x.top, x.path, x.st)
        finally:
            os.close(fd)


def _remove_inputs(workdir: str, k: _Kernel, texts: _Texts, tally: dict, unshown=lambda: True,
                   idle: bool = True, only_own: bool = False, stop=None, resolve: bool = False,
                   until: Optional[float] = None) -> str:
    """Remove kernel ``k``'s plan inputs, each plan's under its evaluation lock taken without waiting,
    each group judged again under it and removed in order, stopping at the first file that stays, and
    then, unless ``only_own``, its conversions' saved data files (:func:`_saved_data`).
    A plan's own inputs file goes only from a kernel idle ``input_idle_days`` (``idle``), never by the floor
    alone; ``only_own`` (mode preview) removes those and nothing else.
    Once ``unshown()`` turns false (a page said it shows the kernel), the next group stays whole: a
    group is never cut short by it, since a later pass would no longer judge a shape point whose
    resolved plan went without its inputs file. Every text is read through again first, and again just
    before each group's files go, so a binding saved since, one of a shape point's too, counts. With ``stop``
    (the owner's free, :func:`free_regenerable`), that read also resolves every H5 path again (``resolve``), and
    the groups left stay when it found anything changed but this pass's own removals ("moved": the caller judges
    again), or when ``stop()`` answers true; and past ``until`` (time.monotonic) the groups left wait for the
    caller's next hold ("paused"), once one group was judged. Each plan input group judged is added to
    ``tally["visited"]`` (its directory and file) and each file removed to ``tally["removed"]``, when those sets are
    there, so the caller's next hold passes over the one and counts no change for the other. -> "" when done."""
    ours = tally.get("removed")
    ours = set() if ours is None else ours           # the files the free removed, which no refresh counts
    # the first read through counts too: a text changed (or made unreadable) since the caller's judgment stops the
    # owner's free here, which judges again
    if texts.refresh(resolve=resolve, ours=ours) and stop is not None:
        return "moved"
    if texts.keep_all:                               # Python code may pick any input, or a path cannot be judged
        return "kept" if stop is not None else ""
    visited = tally.get("visited")

    def kept(reason: str, files) -> None:
        """Count the files of a group judged here that stay, by reason, in ``tally["kept_by"]`` when the owner's free
        gave it (each file once, ``tally["kept_paths"]``), so its answer says why each planned input stayed."""
        if "kept_by" in tally:
            row = tally["kept_by"].setdefault(reason, [0, 0])
            for path, st in files:
                if path not in tally["kept_paths"]:
                    tally["kept_paths"].add(path)
                    row[0] += st.st_size
                    row[1] += 1
    judged = False                                   # whether a group was judged in this hold
    by_plan: Dict[tuple, list] = {}
    for g in k.groups:
        by_plan.setdefault((g.top, g.parts, g.stem), []).append((g.f, g.files))
    for (top, parts, stem), groups in by_plan.items():
        d = os.path.join(top, *parts)
        if until is not None and judged and time.monotonic() > until:
            return "paused"
        fd = _lock_beneath(top, parts, stem)
        if fd is None:
            tally["in_use_bytes"] += sum(st.st_size for _f, g in groups for _p, st in g)
            if visited is not None:
                visited.update((d, f) for f, _g in groups)
            continue
        try:
            names = set(space._listdir(d))
            for f, walked in groups:
                if not unshown():
                    return ""
                if until is not None and judged and time.monotonic() > until:
                    return "paused"
                judged = True
                if visited is not None:
                    visited.add((d, f))
                # judged again under the plan's lock: an evaluation may have ended just before it
                now = _input_group(d, f, names, texts)
                if now is None:
                    kept("changed", walked)
                    continue                         # bound since, or changed: it stays
                from ..statkey import from_stat
                if [(p, from_stat(s)) for p, s in now] != [(p, from_stat(s)) for p, s in walked]:
                    tally["in_use_bytes"] += sum(st.st_size for _p, st in walked)
                    continue                         # evaluated again since the walk: in use
                own = "+" not in f and _reads_own(d, f)
                if (own and not idle) or (only_own and not own):
                    continue
                # the file the evaluation reads goes only after a record of its bytes, which the Run that draws it
                # again is checked against (serve/plan_inputs_proof.py); one that cannot be recorded stays
                if own and not plan_inputs_proof.record(os.path.join(d, f)):
                    kept("unread", now)
                    continue
                # a shape point's inputs file is a cache the serve evaluates again whole, so it goes with no record, as
                # the hourly rule takes it; but the owner's free keeps one it cannot read
                if stop is not None and not own and not _readable(top, (*parts, f)):
                    kept("unread", now)
                    continue
                # judged again just before its files go (after an own file's bytes were read), since a plan saved
                # since the last group's may bind it, a shape point's too, or be Python that may read any
                # file
                changed = texts.refresh(resolve=resolve, ours=ours)
                if stop is not None and (changed or stop()):
                    if visited is not None:
                        visited.discard((d, f))      # not judged to its end: the next try judges it
                    return "moved" if changed else ""
                if texts.keep_all or _input_group(d, f, names, texts) is None:
                    kept("changed", now)
                    continue
                for n, (path, st) in enumerate(now):
                    if not _delete_judged(tally, "inputs", top, path, st):
                        kept("changed", now[n:])     # no longer the file judged: it and the rest stay
                        break
                    ours.add(path)
        finally:
            os.close(fd)
    if only_own:
        return ""
    # then each saved data file a conversion made, under its plan's evaluation lock, only while the Python plan's text
    # that drew it is still beside it, no other text binds it, and it is still as a plan read it and found it matching
    # its name (its ctime too, which the unlink does not compare) and still the file judged (_delete_judged). The
    # texts are read first and the file looked at last, so the unlink follows that look at once
    for stem, path, st, own in k.data:
        if not unshown():
            return ""
        fd = _eval_lock_free(workdir, k.name, stem)
        if fd is None:
            tally["in_use_bytes"] += st.st_size
            continue
        try:
            if (os.path.basename(path) in _made_by_prev(workdir, k.name, stem) and not texts.says(path, own)
                    and (now := space._regular(path)) is not None
                    and _verified_key(path, now) == _verified_key(path, st) and _VERIFIED.get(_verified_key(path, now))):
                _delete_judged(tally, "inputs", workdir, path, st)
        finally:
            os.close(fd)
    return ""


def _remove_kernel(data_dir: str, workdir: str, name: str, last: int, due: set, texts: _Texts,
                   tally: dict, last_u: Optional[int] = None, idle_inputs: bool = True,
                   only_own: bool = False, keep: Optional[Callable[[], bool]] = None) -> None:
    """Remove kernel ``name``'s files of the parts ``due``, judged again under its family held
    exclusively without waiting: its last activity must still be ``last`` and no run job may hold it,
    and its saved data with no record goes only while that part's last activity is still ``last_u``
    (``last`` when None: :func:`plan`).
    Build leftovers go under its build lock too, and a plan's inputs and its saved data with no record
    under the plan's evaluation lock (:func:`_remove_inputs`, :func:`_remove_unrecorded`), all taken
    without waiting. What a request holds stays, counted in ``in_use_bytes``. ``keep``, when given, is
    asked before each file as a page's say is, and once it is true the rest stay (:func:`free_made_again`)."""
    from .. import items
    from ..items.buildlock import build_lock
    from .phased import pending_path
    kdir = os.path.join(workdir, name)
    try:
        with items.family.exclusive(data_dir, [name], what=_WHAT, wait_s=0):
            if not (items.heads.alive(data_dir, name) and space._real_dir(kdir) and space._inside(kdir, workdir)):
                return
            if name in _busy(data_dir):
                tally["in_use"].add(name)
                return
            k = _walk_kernel(data_dir, workdir, name, texts)
            shown = _shown_at(data_dir, name)
            if k is None or max(_published(data_dir).get(name, 0), k.own_ns, shown) != last:
                return                              # used or shown since the plan: judged at a later pass
            if "unrecorded" in due and max(last, k.target_ns) != (last if last_u is None else last_u):
                due = due - {"unrecorded"}          # its project target's plan written since: judged later

            def unshown() -> bool:
                # a page's say takes no hold (note_open), nor need what keep asks after (free_made_again's
                # import and open kernel), so either can come while the files go: the rest stay
                return _shown_at(data_dir, name) == shown and not (keep is not None and keep())
            if "caches" in due:
                for path, st in k.files["caches"]:
                    if not unshown():
                        return
                    _delete_judged(tally, "caches", workdir, path, st)
            if "inputs" in due:
                _remove_inputs(workdir, k, texts, tally, unshown, idle_inputs, only_own)
            if "unrecorded" in due:
                _remove_unrecorded(k, texts, tally, unshown)
            if "builds" in due and k.files["builds"]:
                with build_lock(data_dir, name, blocking=False) as lock:
                    if lock.busy or os.path.lexists(pending_path(workdir, name)):
                        tally["in_use_bytes"] += k.bytes("builds")
                        return
                    for path, st in k.files["builds"]:
                        if not unshown():
                            return
                        _delete_judged(tally, "builds", workdir, path, st)
    except items.ItemError:                          # in use, or its lock cannot be had: kept
        tally["in_use"].add(name)


def free_made_again(data_dir: str, workdir: str, name: str, texts: _Texts,
                    opened: Optional[Callable[[], bool]] = None, now_ns: Optional[int] = None) -> int:
    """Remove kernel ``name``'s caches and build leftovers as a pass of the rules would, whatever their idle days ->
    the bytes freed. A person's home over its limit loses these before anything its person made
    (serve/usage.py:WorkspaceUsage._free_made_again), so this keeps what the rules keep, and a little more: a kernel
    a run job holds and one a page showed in the last 15 minutes stay whole, and so does an imported one, whose
    caches the rules would take. The top ``build_memo.json`` and ``.deps_digests.json`` stay (:data:`KEPT_CACHES`),
    and build leftovers go only where ``space.rebuildable`` allows and no phased build waits.
    :func:`_remove_kernel` judges it all again under its holds, and asks again before each file whether the kernel
    is imported, since one deleted and imported again under its name can come after the check here, and whether
    ``opened`` says the home has opened it; once either is true the rest stay. ``texts`` is :func:`_texts` without
    extra roots, read once per step."""
    now = time.time_ns() if now_ns is None else int(now_ns)
    shown = _shown_at(data_dir, name)
    if name in _busy(data_dir) or now - shown < SHOWN_NOW_NS or _imported(data_dir, workdir, name):
        return 0
    k = _walk_kernel(data_dir, workdir, name, texts)
    if k is None or not (k.files["caches"] or k.files["builds"]):
        return 0
    last = max(_published(data_dir).get(name, 0), k.own_ns, shown)
    tally = {"freed": dict.fromkeys(PARTS, 0), "files": dict.fromkeys(PARTS, 0), "in_use_bytes": 0, "in_use": set()}

    def keep() -> bool:
        return _imported(data_dir, workdir, name) or (opened is not None and opened())
    _remove_kernel(data_dir, workdir, name, last, {"caches", "builds"}, texts, tally, keep=keep)
    return tally["freed"]["caches"] + tally["freed"]["builds"]


def acts(rules: dict) -> bool:
    """Whether a pass under the rules ``rules`` (:func:`settings`) removes anything: what is due in mode ``on``, and in
    mode ``preview`` with ``plan_inputs`` ``on`` the idle kernels' plan inputs alone (:func:`apply`)."""
    return rules["mode"] == "on" or (rules["mode"] == "preview" and rules.get("plan_inputs") == "on")


def scope(rules: dict) -> str:
    """What a pass under the rules ``rules`` removes: ``all`` that is due (mode on), ``plan_inputs`` alone, or
    ``nothing`` (:func:`acts`)."""
    return "all" if rules["mode"] == "on" else "plan_inputs" if acts(rules) else "nothing"


def apply(data_dir: str, workdir: str, the_plan: dict, rules: dict, still_on=None) -> dict:
    """Remove what ``the_plan`` (:func:`plan`) says is due, kernel by kernel, each judged again
    (:func:`_remove_kernel`) -> ``{freed, files, in_use_bytes, in_use}``. ``still_on`` is asked
    before each kernel: switching the mode off stops the pass. In mode ``preview`` with ``plan_inputs`` ``on``, only
    the plan inputs that are evaluated again go, of the kernels idle ``input_idle_days`` (since
    a TOML plan's inputs under today's fill rules are a cache): no conversion's saved data, nothing under the floor,
    and no other part."""
    tally = {"freed": dict.fromkeys(PARTS, 0), "files": dict.fromkeys(PARTS, 0),
             "in_use_bytes": 0, "in_use": set()}
    only_inputs = scope(rules) != "all"
    for name, (last, due, last_u) in sorted(the_plan["_go"].items()):
        if still_on is not None and not still_on():
            break
        if only_inputs and name not in the_plan["_idle_inputs"]:
            continue
        _remove_kernel(data_dir, workdir, name, last, {"inputs"} if only_inputs else due, the_plan["_texts"], tally,
                       last_u, idle_inputs=name in the_plan["_idle_inputs"], only_own=only_inputs)
    tally["in_use"] = sorted(tally["in_use"])
    return tally


def run(data_dir: str, workdir: str, rules: dict, *, apply_it: bool, still_on=None, stopping=None,
        now_ns: Optional[int] = None, next_ns: Optional[int] = None) -> dict:
    """One pass: the plan, and in mode ``on`` with ``apply_it`` its removals. Remembered for the
    storage popover (:func:`last`), with ``next_ns``, when the next pass comes. After removals,
    ``now`` and ``files`` say what is still due, which the next pass removes, and ``planned`` what
    was due when this pass began. ``stopping`` (a release's drain) stops the plan between two
    kernels, or two chunks of a saved data file it reads (:func:`plan`), and then the pass answers
    ``{t_ns, stopped}`` and the last pass's answer stands."""
    try:
        p = plan(data_dir, workdir, rules, now_ns=now_ns, stopping=stopping)
    except Stopped:
        return {"t_ns": time.time_ns(), "stopped": True}
    out = {k: v for k, v in p.items() if not k.startswith("_")}
    if next_ns is not None:
        out["next_ns"] = int(next_ns)
    if apply_it and acts(rules):
        applied = apply(data_dir, workdir, p, rules, still_on=still_on)
        out["applied"] = applied
        out["planned"] = {"now": out["now"], "files": out["files"]}
        out["now"] = {q: max(0, out["now"][q] - applied["freed"][q]) for q in PARTS}
        out["files"] = {q: max(0, out["files"][q] - applied["files"][q]) for q in PARTS}
    with _LAST_LOCK:
        _LAST[os.path.realpath(data_dir)] = out
    return out


def last(data_dir: str) -> Optional[dict]:
    """The last pass's answer for this data dir (:func:`run`), or None before the first."""
    with _LAST_LOCK:
        return _LAST.get(os.path.realpath(data_dir))


def note_failure(data_dir: str, why: str) -> None:
    """Remember that the last pass failed, and why, in place of its answer."""
    with _LAST_LOCK:
        _LAST[os.path.realpath(data_dir)] = {"t_ns": time.time_ns(), "error": why}


def note_off(data_dir: str, rules: dict) -> None:
    """Remember that the rules ``rules`` (:func:`settings`) are off, in place of a pass's answer."""
    with _LAST_LOCK:
        _LAST[os.path.realpath(data_dir)] = {
            "t_ns": time.time_ns(), "mode": "off", "class": rules["class"],
            "settings": _settings_of(rules)}


def summary(data_dir: str) -> Optional[dict]:
    """The last pass as the storage popover and status show it: ``{schema, t_ns, mode, class, settings,
    now, files, ahead, active_caches_bytes, free_floor_bytes, kept, next_ns?, applied?, planned?}``
    (:func:`plan`, :func:`run`), ``{t_ns, mode: off, class, settings}`` or ``{t_ns, error}``; None
    before the first pass."""
    got = last(data_dir)
    if got is None:
        return None
    return {k: v for k, v in got.items() if k != "kernels"}
