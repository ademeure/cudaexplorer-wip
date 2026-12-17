"""The authored state of an old store, and the inventory of everything else in its pair.

Each kernel keeps its own files at the same paths in the item store: ``D/<name>.json``,
``D/<name>.fast.json`` (and a focus build's ``D/<name>.focus-<tok>.json``), ``W/<name>/`` without
its memos and build scratch, ``D/drafts/<name>/`` and ``D/tutorials_prior/<name>/``. Its
``index.json`` row becomes its ``picker`` head and its ``kernel_meta.json`` row its ``meta`` head
(catalog_heads.py). Projects keep ``D/projects/``. The workspace's shared records keep their
paths. These files are all copied, never linked, because the new release edits them in place.

:func:`inventory` names every entry of the old pair's top levels: what the carry-over took, what it
leaves out by rule (views, memos, caches, locks, operational state) and, listed in the report,
anything it does not recognise.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tomllib
import re
import stat
from typing import Dict

from ..items import work_memo
from .plan import Plan
from .source import OldPair, SourceError, is_plain_dir, is_plain_file, read_bytes, walk_files

# The serve's shared records at the top of D and W (names.RESERVED_NAMES names each owner).
WORKSPACE_DATA_FILES = ("settings.json", "tutorials_offered.json", "import_events.jsonl",
                        "course_installed.json", "shipped_sources.json")
WORKSPACE_WORK_FILES = ("compileiq_campaigns.json",)
WORKSPACE_WORK_DIRS = ("plan_headers",)

# Catalogs at the top of D that are views or heads in the item store, carried through their rows.
CATALOGS = ("index.json", "kernel_meta.json", "vindex.json", "xindex.json", "rindex.json",
            "tindex.json", "sindex.json", "mindex.json", "gindex.json", "actor_refs.json")

# Top-level entries of D and W the carry-over leaves out by rule, by what they are.
LEFT_OUT_DATA = {
    "store": "the old store (its rows are carried through the item store's kinds)",
    ".proof": "a derived cache of artifact hashes",
    "smside": "a cache of measured SM maps, measured again on use",
    "power_artifacts.jsonl": "operational: pending KernelBox copies of the old serve",
    "versions": "carried as version items",
    "ktime": "carried as captures of their runs",
    "sasstrace": "carried as captures of their runs",
    "ncu_reports": "carried as captures of their runs",
    "h5": "carried as payloads of their runs",
    "retention": "carried as thinned items",
}
LEFT_OUT_WORK = {
    "build_memo.json": "a build memo", ".deps_digests.json": "a build memo",
    "build_memo_deps": "a build memo", ".stages": "operational timing ledger",
    ".calllog": "operational call log", ".sassdump-snapshots": "a cache",
    ".session_memo": "a cache", "failed_runs.json": "carried as failed items",
    "failed_runs.d": "carried as failed items",
}

# These producers own files directly under a kernel's work directory (its memo folders are
# items.work_memo's). Their names have no special meaning inside an authored source tree or shared tree.
_SKIP_NAMES = frozenset({"build_memo.json", ".deps_digests.json", ".import_inbox.json"})
_SKIP_SUFFIXES = (".lock", ".buildlock", ".tmp", ".part", "-shm")
_ARTIFACT = re.compile(r"(?P<name>.+?)(?P<suffix>\.fast|\.focus-[^/]+?(?:\.fast)?)?\.json")
_CAPTURE_FILE = re.compile(r".+\.(?:trace|btdiff|tdiff|sass-trace|comparison|match)\.json")


def _skip_name(name: str) -> bool:
    return (name in _SKIP_NAMES or name.endswith(_SKIP_SUFFIXES) or name.startswith(".staging.")
            or (name.startswith(".") and name.endswith(".claim")))


def _tree(top: str, rel_top: str, plan: Plan, kernel_files: list, label: str,
          *, work_dir: bool = False) -> None:
    """Every file under ``top`` into ``kernel_files`` as (root, rel, source), memos, scratch and
    files already carried in an item left out. Links are preserved separately from regular
    bytes; other non-regular entries are listed."""
    root = "work" if rel_top.startswith("work:") else "data"
    base = rel_top.split(":", 1)[1]
    plan.directories.append((root, base, top))

    def memo(parts, directory=True):
        left = work_dir and work_memo(parts, directory)
        if left:
            plan.report.leave(f"{label}: memos and build scratch")
        return left
    for rel, st in walk_files(top, include_dirs=True, prune=memo):
        parts = rel.split("/")
        where = f"{root}/{base}/{rel}"
        if not stat.S_ISDIR(st.st_mode) and memo(parts, directory=False):
            continue
        if work_dir and len(parts) == 1 and _skip_name(parts[0]):
            plan.report.leave(f"{label}: locks and partial writes")
            continue
        path = os.path.join(top, *parts)
        if stat.S_ISDIR(st.st_mode):
            plan.directories.append((root, f"{base}/{rel}", path))
            continue
        if os.path.abspath(path) in plan.taken:
            continue
        if stat.S_ISLNK(st.st_mode):
            plan.symlinks[path] = os.readlink(path)
        elif not stat.S_ISREG(st.st_mode):
            plan.report.skip(where, "not a regular file")
            continue
        kernel_files.append((root, f"{base}/{rel}", path))


def kernels(old: OldPair, plan: Plan) -> Dict[str, dict]:
    """{kernel: its index.json row} for every row, with the kernels the artifacts at D name."""
    rows: Dict[str, dict] = {}
    listed = old.catalog("index.json", "kernels")
    for row in listed:
        plan.report.saw("picker_row")
        f = row.get("file") if isinstance(row, dict) else None
        m = re.fullmatch(r"([^/]+)\.json", f) if isinstance(f, str) else None
        if m is None:
            plan.report.skip("data/index.json", f"a picker row naming no <name>.json: {f!r:.80}")
            continue
        if m.group(1) in rows:
            plan.report.skip(f"data/index.json {f}", "a second picker row for one artifact; "
                             "the last is carried, as the old picker showed it")
        rows[m.group(1)] = row
    return rows


def collect(old: OldPair, plan: Plan) -> None:
    """Plan every kernel's own files, picker and meta heads, the projects and the shared records."""
    rows = kernels(old, plan)
    order = {name: i for i, name in enumerate(rows)}
    artifacts: Dict[str, list] = {}
    for n in sorted(os.listdir(old.data)):
        m = _ARTIFACT.fullmatch(n)
        if m and n not in CATALOGS and n not in WORKSPACE_DATA_FILES and is_plain_file(
                os.path.join(old.data, n)) and not _CAPTURE_FILE.fullmatch(n):
            artifacts.setdefault(m.group("name"), []).append(n)
    for name in sorted(set(rows) | set(plan.kernels) | set(artifacts)):
        st = plan.kernel(name)
        if st is None:
            continue
        plan.report.saw("kernel")
        if name in rows:
            st.picker, st.picker_order = rows[name], order[name]
        st.files.extend(("data", n, os.path.join(old.data, n)) for n in artifacts.get(name, ()))
        for top, rel in ((os.path.join(old.work, name), "work:" + name),
                         (os.path.join(old.data, "drafts", name), "data:drafts/" + name),
                         (os.path.join(old.data, "tutorials_prior", name),
                          "data:tutorials_prior/" + name)):
            if is_plain_dir(top):
                _tree(top, rel, plan, st.files, "kernel files", work_dir=rel.startswith("work:"))
            elif os.path.islink(top):
                plan.report.skip(rel.replace(':', '/', 1),
                                 'a kernel directory is a symlink; its target is not followed')
    _meta(old, plan)
    _projects(old, plan)
    _workspace(old, plan)
    _plan_inputs(old, plan)


def _meta(old: OldPair, plan: Plan) -> None:
    doc = old.catalog_doc("kernel_meta.json")
    rows = doc.get("kernels") if isinstance(doc.get("kernels"), dict) else {}
    for name, row in sorted(rows.items()):
        plan.report.saw("meta_row")
        if not isinstance(row, dict):
            plan.report.skip(f"data/kernel_meta.json {name}", "a meta row that is not an object")
            continue
        if name not in plan.kernels:
            plan.report.skip(f"data/kernel_meta.json {name}", "tags or an archive mark of a kernel "
                             "the old store no longer holds")
            continue
        if row:
            plan.kernels[name].meta = row


def _projects(old: OldPair, plan: Plan) -> None:
    from ..items.pack import project_id
    top = os.path.join(old.data, "projects")
    if not is_plain_dir(top):
        return
    plan.directories.append(('data', 'projects', top))
    pids = set()
    for rel, st in walk_files(top, include_dirs=True):
        path = os.path.join(top, *rel.split("/"))
        if stat.S_ISDIR(st.st_mode):
            plan.directories.append(('data', f'projects/{rel}', path))
            if '/' not in rel and not rel.endswith('.lock'):
                pids.add(project_id(rel))
            continue
        # The project writer's lock is beside its document. Nested plan inputs
        # and other authored files retain their exact names, including suffixes.
        if '/' not in rel and rel.endswith('.json.lock'):
            plan.report.leave("projects: locks and partial writes")
            continue
        if stat.S_ISLNK(st.st_mode):
            plan.symlinks[path] = os.readlink(path)
        elif not stat.S_ISREG(st.st_mode):
            plan.report.skip(f"data/projects/{rel}", "not a regular file")
            continue
        pids.add(project_id(rel.split('/')[0]))
        plan.workspace.append(("data", f"projects/{rel}", path))
    plan.report.saw("project", len(pids))


def _workspace(old: OldPair, plan: Plan) -> None:
    for name in WORKSPACE_DATA_FILES:
        path = os.path.join(old.data, name)
        if is_plain_file(path):
            plan.report.saw("workspace_file")
            plan.workspace.append(("data", name, path))
    for name in WORKSPACE_WORK_FILES:
        path = os.path.join(old.work, name)
        if is_plain_file(path):
            plan.report.saw("workspace_file")
            plan.workspace.append(("work", name, path))
    for name in WORKSPACE_WORK_DIRS:
        top = os.path.join(old.work, name)
        if is_plain_dir(top):
            files: list = []
            _tree(top, "work:" + name, plan, files, "plan headers")
            plan.report.saw("workspace_file", len(files))
            plan.workspace.extend(files)
    # a closed tutorial prior (tutorials_prior/<name>.closed-<time>/) belongs to no live kernel
    top = os.path.join(old.data, "tutorials_prior")
    if is_plain_dir(top):
        for n in sorted(os.listdir(top)):
            if n not in plan.kernels and is_plain_dir(os.path.join(top, n)):
                files = []
                _tree(os.path.join(top, n), f"data:tutorials_prior/{n}", plan, files,
                      "tutorial priors")
                plan.report.saw("workspace_file", len(files))
                plan.workspace.extend(files)


def inventory(old: OldPair, plan: Plan) -> None:
    """Report every top-level entry of the old pair that nothing carried and no rule leaves out."""
    for n in sorted(os.listdir(old.data)):
        path = os.path.join(old.data, n)
        m = _ARTIFACT.fullmatch(n)
        if n in CATALOGS or n in WORKSPACE_DATA_FILES or n in ("projects", "drafts",
                                                              "tutorials_prior", ".gitkeep"):
            continue
        if n in ('ktime', 'sasstrace', 'ncu_reports', 'h5', 'reports', 'versions') and is_plain_dir(path):
            continue  # _payload_dirs inventories their actual unclaimed files, not the container.
        if n in LEFT_OUT_DATA:
            plan.report.leave(f"data/{n}: {LEFT_OUT_DATA[n]}")
            continue
        if _skip_name(n):
            plan.report.leave("data: locks and partial writes")
            continue
        if os.path.abspath(path) in plan.taken:
            continue
        if m and m.group("name") in plan.kernels and not _CAPTURE_FILE.fullmatch(n):
            continue
        if _CAPTURE_FILE.fullmatch(n):
            plan.report.skip(f"data/{n}", "a capture file no catalog row names")
            continue
        plan.report.skip(f"data/{n}", "not part of an old store's layout")
    for n in sorted(os.listdir(old.work)):
        if n in WORKSPACE_WORK_FILES or n in WORKSPACE_WORK_DIRS or n in plan.kernels:
            continue
        if n in LEFT_OUT_WORK:
            plan.report.leave(f"work/{n}: {LEFT_OUT_WORK[n]}")
            continue
        if _skip_name(n) or re.fullmatch(r"\..+\.supersede", n):
            plan.report.leave("work: locks and operational markers")
            continue
        plan.report.skip(f"work/{n}", "a work directory entry of no kernel the old store holds"
                         if is_plain_dir(os.path.join(old.work, n)) else
                         "not part of an old store's layout")
    _payload_dirs(old, plan)
    _unclaimed_authored(old, plan)


def _unclaimed_authored(old: OldPair, plan: Plan) -> None:
    """A recognized directory does not imply that every file inside it was carried."""
    copied = {os.path.abspath(source) for _root, _rel, source in plan.workspace}
    copied.update(os.path.abspath(source) for state in plan.kernels.values()
                  for _root, _rel, source in state.files)
    reported = {row['path'] for row in plan.report.not_carried}
    for directory in ("drafts", "tutorials_prior"):
        top = os.path.join(old.data, directory)
        if not is_plain_dir(top):
            continue
        for rel, _st in walk_files(top):
            path = os.path.abspath(os.path.join(top, *rel.split("/")))
            if path in copied or f'data/{directory}/{rel}' in reported:
                continue
            if _skip_name(rel.split("/")[-1]):
                plan.report.leave(f"data/{directory}: locks and partial writes")
                continue
            plan.report.skip(f"data/{directory}/{rel}",
                             "no carried kernel owns this authored file")


def _payload_dirs(old: OldPair, plan: Plan) -> None:
    """Files of the payload directories that no carried run or capture took."""
    for d in ("ktime", "sasstrace", "ncu_reports", "h5", "reports", "versions"):
        top = os.path.join(old.data, d)
        if not is_plain_dir(top):
            continue
        for rel, st in walk_files(top):
            path = os.path.join(top, *rel.split("/"))
            if os.path.abspath(path) in plan.taken or _skip_name(rel.split("/")[-1]):
                continue
            if d == "ktime" and rel.endswith(".sqlite"):
                plan.report.leave("data/ktime: query databases, rebuilt on use")
            elif d == "versions" and (rel.startswith(".proof/") or rel.endswith(".ref-stamp.json")):
                plan.report.leave("data/versions: proofs and ref stamps, derived")
            elif d == "reports" and rel.endswith(".numscope.html"):
                plan.report.skip(f"data/{d}/{rel}", "a numscope report: the old store does not say "
                                 "which kernel or run it belongs to, and the item store keeps a "
                                 "report only as a kernel's or a run's")
            else:
                plan.report.skip(f"data/{d}/{rel}", "a payload no carried run, version or capture "
                                 "names")


def _project_document(rel: str):
    """The id of the project whose document ``rel`` is (``projects/<id>.json``), else None."""
    parts = rel.split('/')
    if len(parts) == 2 and parts[0] == 'projects' and parts[1].endswith('.json') \
            and not parts[1].endswith('.index.json'):
        return parts[1][:-len('.json')]
    return None


def _plan_inputs(old: OldPair, plan: Plan) -> None:
    """Retain declared managed H5 inputs with each owning plan, and a project document's own with
    its project (launch/roots.py:project_h5_owner), without evaluating code."""
    from ..launch.roots import (
        carried_h5_path, h5_bindings, project_h5_owner, project_input_layers, under_root)

    owned = {os.path.realpath(source) for state in plan.kernels.values()
             for _root, _rel, source in state.files}
    owned.update(os.path.realpath(source) for _root, _rel, source in plan.workspace)

    def gather(entries, add_file, existing):
        for rel, source in entries:
            pid = _project_document(rel)
            if pid is None and not rel.endswith(('.resolved.json', '.toml')):
                continue
            if rel.endswith('.toml') and not ('/plans/' in '/' + rel or '.plans/' in rel):
                continue
            if source in plan.symlinks:
                continue  # The plan reader treats a symlinked plan as absent.
            raw = read_bytes(os.fspath(source))
            try:
                doc = (tomllib.loads(raw.decode('utf8')) if rel.endswith('.toml')
                       else json.loads(raw))
            except (ValueError, UnicodeDecodeError):
                plan.report.notes.append(f'Unreadable plan input declarations retained unchanged: {rel}')
                continue
            if pid is None and rel.endswith('.resolved.json') and (not isinstance(doc, dict)
                    or doc.get('schema') != 'lineinfo-split/plan@1'):
                continue
            if pid is not None:
                if not isinstance(doc, dict):
                    continue
                # A project run confines its document's paths from the roots, never beside the
                # document, and its pinned copies belong only to that document.
                directory, source_dir = project_h5_owner('', pid), ''
                values = [v for layer in project_input_layers(doc) for v in h5_bindings(layer)]
            else:
                directory = os.path.dirname(rel)
                source_dir = os.path.dirname(os.fspath(source))
                values = h5_bindings(doc)
            for value in dict.fromkeys(values):
                if not value or '\0' in value:
                    continue
                bases = [''] if os.path.isabs(value) else (
                    ([source_dir] if source_dir and os.sep not in value else []) + [old.data, old.work])
                physical = None
                for base in bases:
                    target = os.path.realpath(value if not base else os.path.join(base, value))
                    if not under_root(target, (old.data, old.work)):
                        continue
                    if is_plain_file(target):
                        physical = target
                        break
                if physical is None:
                    plan.report.notes.append(f'Missing or unmanaged H5 input retained unchanged for {rel}: {value}')
                    continue
                if pid is None and physical in owned and (plan.in_place or not os.path.isabs(value)):
                    continue  # Existing owned/generated input files retain their normal update semantics.
                dest = carried_h5_path(directory, value)
                if dest in existing:
                    if existing[dest] != physical:
                        raise SourceError('carryover_input_conflict', f'A plan-owned input path is already claimed: {dest}')
                    continue
                existing[dest] = physical
                add_file(dest, physical)
                plan.report.notes.append(f'Plan-owned input pinned for {rel}: {value} -> {dest}')

    groups = [(state.files, state.generated) for state in plan.kernels.values()]
    groups.append((plan.workspace, plan.generated))
    for entries, generated in groups:
        for role in ('data', 'work'):
            selected = [(rel, source) for root, rel, source in tuple(entries) if root == role]
            existing = {rel:os.path.realpath(source) for rel, source in selected}
            gather(selected, lambda rel, source, role=role: generated.append((role, rel, Path(source))), existing)
