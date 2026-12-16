"""What a workspace's bytes are, by owner and part, and which of its files a build or a tool makes
again: the report half of serve/space.py, which re-exports every name here and describes the parts.

Tests patch some of these names on serve/space.py, so the code here reads each name a test patches
(``_claimed``, ``_ARTIFACT_MAX``), and the one name it takes from space_keep.py (``BUILD_FILES``,
which would otherwise be a circular import), through :func:`_sp` when it runs.
"""
from __future__ import annotations

import json
import os
import stat
from typing import Callable, Dict, Optional, Tuple

from ..names import KERNEL_FILE_DIRS, is_twin, target_dir_name
from ..product_cache import SERVE_MEMOS


def _sp():
    """serve/space.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import space
    return space


PARTS = ("builds", "results", "inputs", "work", "caches")
# Each item kind's part. A kind missing here counts as work, and tests/test_workspace_usage.py
# fails until it has a part of its own.
ITEM_PARTS = {"version": "builds", "vnote": "builds", "memokey": "builds", "thinned": "builds",
              "verification": "builds",
              "run": "results", "runnote": "results", "failed": "results", "payload": "results",
              "capture": "results", "compare": "results", "event": "work"}
# the owners the report lists by name, largest first, about 180 bytes each, so that a reply fits one
# MCP page (64 KiB) for names of ordinary length; the others are summed
TOP = 150

# The caches of a kernel's work directory that a build makes and the next build makes again, each
# a file the code that writes it already deletes or replaces freely: the product cache's entries,
# the ``*.pkl`` files in ``.products/prodmemo`` (pipeline.py:_product_dir, which a sweep bounds) and
# those an older serve left at the top of ``.products``, and the build memo,
# ``build_memo.json`` and ``.deps_digests.json`` (replaced whole by each write) and the ``*.json``
# sidecars at the top of ``build_memo_deps`` (serve/buildmemo.py:_prune_deps_sidecars), and every
# file of the four memos :data:`OWNED_MEMOS` names in ``.products``. The rest of
# ``.products`` is the tools' memos, kept, and its ``verdicts`` the schedule verdicts of the
# kernel's builds (kerneltools/sassedit/verdict.py), which no run makes again. The shadow include
# tree is a cache too, but kept: a build removes only what it listed writing there
# (verify.py:_clear_earlier_writes), and a header of the person's own may sit beside that. A
# stopped ktime or SASS-trace op's ``-tmp.`` directory is swept on its own (serve/shard_patches.py).
MEMO_DEPS = "build_memo_deps"
SHADOW = "shadow"
CACHE_FILES = frozenset({"build_memo.json", ".deps_digests.json"})
PRODUCTS = ".products"
# the ktime build, attempt and SASS trace memos and the pristine cache (ktime/memo.py,
# sasstrace/memo.py, ktime/pristine_cache.py), whose every file a miss makes again; the other memos
# in .products (prodmemo, the launch memo, the CUDA trace's, sass-pipe, nvdisasm, inline-bundles)
# are not among them
OWNED_MEMOS = frozenset({".ktime_memo", ".ktime_attempt", ".sasstrace_memo", "ktime-pristine"})
# The two of them that a serve keeps beside the kernels instead, in <workdir>/.serve-memos/<kernel>/<memo>/
# (product_cache.pickle_memo_dir), out of the kernel's own directory, which the kernel's tools may write. Their files
# are still that kernel's caches, made again as the same memos' files in .products are, so the report, the frees and
# the workspace rules take them as they take those (:func:`serve_memo_files`). A deleted kernel's that are left there
# are the workspace's caches, which only the owner's free of old data takes (space_free.py:_free_unclaimed_memos).
SERVE_MEMO_NAMES = frozenset({".ktime_attempt", "ktime-pristine"})
# The families of ``.products`` an old-data free (:func:`free_old`) takes every old file of, each made
# again on a miss by the code named. Each holds what a tool computed from the kernel's bytes, under a
# key of those bytes and of the code that computed them (code_identity.py), so a missing entry is a miss
# and never a wrong answer.
MEMO_FAMILIES = {
    **{m: "ktime and SASS-trace memos and the pristine cache (ktime/memo.py, sasstrace/memo.py)"
       for m in OWNED_MEMOS},
    "prodmemo": "the product memo; a build makes a missing product again (pipeline.py:_product_dir)",
    "clang-pch": "precompiled headers; clang_setup._keyed_pch builds a missing one",
    "nvdisasm": "the disassembly store; rsi_core.nvdisasm opens a missing store anew",
    ".launchmemo": "launch_spec's disk tier under its in-process memos (disk_memo.py)",
    ".trace_build_memo": "the CUDA trace's build memo; a miss builds the trace again (trace_memo.py)",
    "sass-pipe": "sass_pipe's kept answers; a miss runs the model again (serve/pipe_memo.py)",
    "inline-bundles": "inline-SASS bundles; a miss bundles again (inline_sass/patch.py)",
    "inline-sass-source": "inline-SASS compile sources, which prune themselves after a day (inline_sass/srcdir.py)",
    "missing-headers": "stand-in headers for a parse; a parse writes them again (clang_setup.py)",
    "capture-db": "a capture's SQLite view, made again from the capture (ktime_db.py:_item_db_path)",
    "nvdisasm-refused": "the cubins nvdisasm refused; a miss asks nvdisasm again (nvtools.py)",
    "ctadvisor": "the compile advisor's scratch (serve/compile_advisor.py)",
    "_code": "the code maps of the memos and import checks beside them; a missing map is a miss "
             "(code_identity.py)",
}
# The families of ``.products`` a free keeps, with why. A family named in neither stays too.
KEPT_FAMILIES = {
    "verdicts": "the schedule verdicts of the kernel's builds, which no run makes again "
                "(kerneltools/sassedit/verdict.py)",
    "dump-replay": "a running editor's replay tree, which its own process reclaims "
                   "(kerneltools/sassedit/project.py)",
    "tool-scratch": "a running tool's scratch, which its op removes (toolbox.py:workspace_tmp_path)",
}


def _walk(path: str):
    """``(path relative to path, bytes)`` of every file under ``path``, links and their targets
    not followed; ``("", bytes)`` for ``path`` itself when it is no directory."""
    try:
        st = os.lstat(path)
    except OSError:
        return
    if not os.path.isdir(path) or os.path.islink(path):
        yield "", st.st_size
        return
    stack = [(path, "")]
    while stack:
        cur, rel = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    name = entry.name if not rel else os.path.join(rel, entry.name)
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append((entry.path, name))
                        elif not entry.is_dir(follow_symlinks=True):
                            yield name, entry.stat(follow_symlinks=False).st_size
                    except OSError:                # gone, broken link, or unreadable
                        try:
                            yield name, entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            pass
        except OSError:                            # unreadable directory
            pass


def _plan_part(rel: str) -> str:
    """The part of the file ``rel`` below a plan directory: plan files are work, evaluations and
    saved data are inputs."""
    name = os.path.basename(rel)
    if name.endswith((".toml", ".py", ".py.prev")) or not name.endswith((".h5", ".json")):
        return "work"
    return "inputs"


# the suffixes of a project's entries in D/projects (items/pack.py:project_id names the others)
_PROJECT_SUFFIXES = (".index.json", ".json", ".plans", ".inputs", ".programs", ".expected")


def _project_of(entry: str) -> str:
    return next((entry[:-len(x)] for x in _PROJECT_SUFFIXES if entry.endswith(x)), entry)


def project_targets(data_dir: str, unread: Optional[list] = None) -> Dict[str, Tuple[str, str]]:
    """``{kernel: (project id, target id)}`` for every target of every project document in the
    workspace. The name of each document that is there but cannot be read or parsed, and the
    directory when it is there but cannot be listed, is added to ``unread`` when it is given."""
    from ..names import artifact_name
    top = os.path.join(data_dir, "projects")
    out: Dict[str, Tuple[str, str]] = {}
    for n in sorted(_names_in(top, [] if unread is None else unread)):
        if not n.endswith(".json") or n.endswith(".index.json"):
            continue
        try:
            with open(os.path.join(top, n), "rb") as f:
                doc = json.load(f)
        except FileNotFoundError:
            continue
        except (OSError, ValueError, RecursionError):
            if unread is not None:
                unread.append(n)
            continue
        pid = n[:-len(".json")]
        targets = doc.get("targets") if isinstance(doc, dict) else None
        for t in targets if isinstance(targets, list) else []:
            if isinstance(t, dict) and isinstance(t.get("id"), str):
                try:
                    out[artifact_name(pid, t["id"])] = (pid, t["id"])
                except ValueError:                  # an id no target can have
                    pass
    return out


class _Tally:
    def __init__(self, project_of: Callable[[str], Optional[str]]):
        self.project_of = project_of
        self.parts = dict.fromkeys(PARTS, 0)
        self.rebuild = dict.fromkeys(PARTS, 0)
        self.owners: Dict[Tuple[str, str], dict] = {}

    def owner(self, kernel: Optional[str]) -> Tuple[str, str]:
        if not kernel or not _kernel_name(kernel):
            return ("workspace", "")
        pid = self.project_of(kernel)
        return ("project", pid) if pid else ("kernel", kernel)

    def add(self, key: Tuple[str, str], part: str, size: int, rebuilt: bool = False) -> None:
        self.parts[part] += size
        o = self.owners.setdefault(key, {"parts": dict.fromkeys(PARTS, 0), "rebuild": 0,
                                         "builds": 0, "kernels": set()})
        o["parts"][part] += size
        if rebuilt:
            self.rebuild[part] += size
            o["rebuild"] += size


def report(data_dir: str, workdir: str, top: int = TOP) -> dict:
    """``{usage_bytes, parts, rebuild, owners, rest}``: the size rule's measurement of a
    workspace, each byte under one part (:data:`PARTS`) and one owner. ``rebuild`` is the bytes of
    each part made again when needed, ``owners`` the ``top`` largest owners with their parts and
    build counts, and ``rest`` the number and bytes of the others. The item store is read in one
    statement, and the files are walked as the size rule walks them (usage.py:measure_files)."""
    from .. import items, toolbox
    from ..items.database import FILENAME
    from .usage import all_kernels
    targets = project_targets(data_dir)
    t = _Tally(lambda kernel: (targets.get(kernel) or (None,))[0])
    with items.reading(data_dir) as db:
        rows = db.execute("SELECT kernel,kind,SUM(byte_size),COUNT(*) FROM pubs GROUP BY 1,2 UNION ALL "
                          "SELECT kernel,NULL,SUM(length(CAST(document AS BLOB))),0 FROM heads "
                          "GROUP BY 1").fetchall()
    for kernel, kind, size, n in rows:
        key = t.owner(kernel)
        t.add(key, ITEM_PARTS.get(kind, "work") if kind else "work", size or 0)
        if kind == "version":
            t.owners[key]["builds"] += n
        if kernel:
            t.owners[key]["kernels"].add(kernel)

    names = all_kernels(data_dir, workdir)
    claimed = set(_sp()._claimed(data_dir))
    for name in names:
        key = t.owner(name)
        t.owners.setdefault(key, {"parts": dict.fromkeys(PARTS, 0), "rebuild": 0, "builds": 0,
                                  "kernels": set()})["kernels"].add(name)
        for _rel, size, part, rebuilt in _kernel_files(os.path.join(workdir, name), workdir, name in claimed):
            t.add(key, part, size, rebuilt)
        for _rel, size in _walk(os.path.join(data_dir, "heads", name)):
            t.add(key, "work", size)
        for f in (name + ".json", name + ".fast.json"):
            try:
                t.add(key, "builds", os.lstat(os.path.join(data_dir, f)).st_size)
            except FileNotFoundError:
                pass

    # the workspace's other files, as usage.py:workspace_bytes selects them
    skip = {"items", "heads", *(FILENAME + s for s in ("", "-wal", "-shm", "-journal"))}
    skip.update(n + s for n in names for s in (".json", ".fast.json"))
    for entry in _listdir(data_dir):
        if entry in skip:
            continue
        path = os.path.join(data_dir, entry)
        for rel, size in _walk(path):
            parts = rel.split(os.sep) if rel else []
            if entry == "projects" and parts:
                key = ("project", _project_of(parts[0]))
                if parts[0].endswith((".plans", ".programs")) and len(parts) > 1:
                    part = _plan_part(rel)
                else:
                    part = "inputs" if parts[0].endswith(".inputs") else "work"
                t.add(key, part, size)
            elif entry in ("drafts", "tutorials_prior") and len(parts) > 1 and parts[0] in names:
                t.add(t.owner(parts[0]), "work", size)
            else:
                t.add(("workspace", ""), "work", size)
    from .run_snapshots import STORE, returns_dirs
    # the kernels whose memos beside the kernels a free takes (serve_memo_files), as it takes their .products memos:
    # claimed, with their own directory one reached through no link
    remade = {n for n in _listdir(os.path.join(workdir, SERVE_MEMOS))
              if n in claimed and _real_dir(os.path.join(workdir, n)) and _inside(os.path.join(workdir, n), workdir)}
    for entry in _listdir(workdir):
        # the pending runs' snapshots apart, as usage.py:workspace_bytes counts them
        if entry not in names and entry != STORE:
            for rel, size in _walk(os.path.join(workdir, entry)):
                parts = rel.split(os.sep) if entry == SERVE_MEMOS and rel else []
                if len(parts) >= 3 and parts[1] in SERVE_MEMO_NAMES:
                    # a file of a memo a serve keeps beside the kernels, walked through no link: its kernel's cache,
                    # made again as the same memo's files in .products are, or the workspace's cache once no kernel
                    # of that name has files here (a deleted kernel's)
                    owner = t.owner(parts[0]) if parts[0] in names else ("workspace", "")
                    path = os.path.join(workdir, entry, rel)
                    t.add(owner, "caches", size, parts[0] in remade and _regular(path) is not None)
                else:
                    t.add(("workspace", ""), "work", size)
    for where in returns_dirs(workdir):
        for _rel, size in _walk(where):
            t.add(("workspace", ""), "work", size)
    work = os.path.realpath(workdir)
    scratch = toolbox.workspace_tmp_path(workdir)
    for path in (scratch, scratch + ".locks"):
        if os.path.commonpath((work, os.path.realpath(path))) != work:
            for _rel, size in _walk(path):
                t.add(("workspace", ""), "work", size)

    ranked = sorted(t.owners.items(), key=lambda kv: (-sum(kv[1]["parts"].values()), kv[0]))
    ranked = [(k, o) for k, o in ranked if sum(o["parts"].values()) > 0]
    owners = [{"kind": k[0], "name": k[1], "bytes": sum(o["parts"].values()),
               "parts": o["parts"], "rebuild": o["rebuild"], "builds": o["builds"],
               "kernels": len(o["kernels"])} for k, o in ranked[:top]]
    rest = ranked[top:]
    return {"usage_bytes": sum(t.parts.values()), "parts": t.parts, "rebuild": t.rebuild,
            "owners": owners,
            "rest": {"owners": len(rest), "bytes": sum(sum(o["parts"].values()) for _k, o in rest),
                     "rebuild": sum(o["rebuild"] for _k, o in rest)}}


def _kernel_files(kdir: str, workdir: str, claimed: bool):
    """``(path relative to kdir, bytes, part, made again)`` of every file of kernel directory
    ``kdir``. A tree-form build writes into a directory of its own below it, named after its main
    source (pipeline.py: the build's ``kdir``), whose files have the parts the kernel's own build
    files have. They are counted so but never made again: that directory is known only by the cubin
    in it, and a person's directory may hold one. Nothing below a link, and nothing of a directory
    no kernel claims (items/heads.py: a reserved name such as ``notes`` never builds), is made again."""
    real = claimed and _inside(kdir, workdir)
    builds = set(_build_dirs(kdir))
    for rel, size in _walk(kdir):
        parts = rel.split(os.sep)
        nested = parts[0] in builds and len(parts) > 1
        if parts[0] == "plans" and len(parts) > 1:
            part, rebuilt = _plan_part(rel), False
        else:
            part, rebuilt = _work_part(parts[1:] if nested else parts)
        yield rel, size, part, rebuilt and real and not nested


# the names below a kernel's work directory that are never a tree-form build's own: its plans, runs and
# product cache, and the person's source tree (serve/mcp_versions.py, serve/blocktrace_ops.py: ``tree``).
# A build of shadow.cu writes into ``shadow/``, and its cubins say so.
_NOT_BUILDS = KERNEL_FILE_DIRS | {"runs", PRODUCTS}


def _build_dirs(kdir: str):
    """The directories below kernel directory ``kdir`` that a tree-form build wrote: each holds a
    build's cubin, which only the pipeline names so (pipeline.py: ``split.cubin``,
    ``phase_a.orig.cubin``)."""
    for name in _listdir(kdir):
        path = os.path.join(kdir, name)
        if name not in _NOT_BUILDS and _real_dir(path) and any(
                os.path.isfile(os.path.join(path, f)) for f in ("split.cubin", "phase_a.orig.cubin")):
            yield name


def _kernel_name(name: str) -> bool:
    """Whether ``name`` can be a kernel's: the store's own subjects (``xindex``, ``projects``,
    ``tutorials_offered``) and the other reserved names never are (names.py:RESERVED_NAMES)."""
    from ..names import is_reserved_name
    return not is_reserved_name(name)


def _claimed(data_dir: str):
    """The kernels the item store claims, sorted, less its own subjects: their work directories
    are the only ones a build writes caches into."""
    from .. import items
    return sorted(k for k in items.heads.kernels(data_dir) if _kernel_name(k))


def _work_part(parts) -> Tuple[str, bool]:
    """``(part, made again)`` of the file at ``parts`` of a kernel's work directory, outside its
    plans."""
    top = parts[0]
    if len(parts) == 1:
        if top in CACHE_FILES:
            return "caches", True
        return ("builds" if top.endswith((".cubin", ".ptx")) else "work"), False
    if top == MEMO_DEPS:
        return "caches", len(parts) == 2 and parts[1].endswith(".json")
    if top == SHADOW:
        return "caches", False
    if top == PRODUCTS:
        if parts[1] == "verdicts":
            return "builds", False
        return "caches", parts[1] in OWNED_MEMOS or parts[-1].endswith(".pkl") and (
            len(parts) == 2 or (len(parts) == 3 and parts[1] == "prodmemo"))
    return ("results" if top == "runs" else "work"), False


def _inside(path: str, root: str) -> bool:
    """Whether ``path`` lies below ``root`` through no link, as the report walks it."""
    return os.path.realpath(path) == os.path.join(os.path.realpath(root), os.path.relpath(path, root))


def _listdir(path: str):
    """The names in directory ``path``; none when it is gone or no directory."""
    try:
        return os.listdir(path)
    except OSError:
        return []


def _names_in(path: str, unread: list) -> list:
    """The names in directory ``path``: none when it is not there, and none with ``path`` added to ``unread``
    when it is there but cannot be listed, so whatever it may hold keeps what it might name."""
    try:
        return os.listdir(path)
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError:
        unread.append(path)
        return []


def _lstat_there(path: str, unread: list):
    """The lstat of ``path``: None when it is not there, and None with ``path`` added to ``unread`` when the
    lstat fails for any other reason (a folder above it that cannot be searched)."""
    try:
        return os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError:
        unread.append(path)
        return None


def _real_dir(path: str) -> bool:
    return os.path.isdir(path) and not os.path.islink(path)


def serve_memo_files(workdir: str, name: str):
    """``(path, lstat)`` of each regular file of the memos a serve keeps for kernel ``name`` beside the kernels,
    below ``<workdir>/.serve-memos/<name>/`` in a memo :data:`SERVE_MEMO_NAMES` names, walked as a kernel's own
    directory is: a memo directory that is a link, or is reached through one, yields nothing, and nothing below a
    link is walked. Each path goes through ``workdir`` as given. Only the serve writes ``.serve-memos`` (0700, outside
    every tool's write set), so a removal by path, as :func:`free` and the old-data free make, meets no link a tool
    planted, and the workspace rules' own (nofollow.unlink_beneath) follows none either. Its callers (the report, :func:`free`, the old-data free and the workspace rules) ask of
    the kernel what they ask before they take a cache of its own directory (its claim, its family hold, its
    directory being one through no link), so these files go exactly where the same memos' files in its .products
    would."""
    for memo in sorted(SERVE_MEMO_NAMES):
        top = os.path.join(workdir, SERVE_MEMOS, name, memo)
        if not (_real_dir(top) and _inside(top, workdir)):
            continue
        for d, dirs, files in os.walk(top):
            dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
            for f in files:
                path = os.path.join(d, f)
                st = _regular(path)
                if st is not None:
                    yield path, st


def recreatable(parts, build_dir: Optional[str] = None, kernel: Optional[str] = None) -> Optional[str]:
    """What the file at path ``parts`` below kernel ``kernel``'s work directory is when something
    makes it again: ``"caches"`` (the next build or tool writes it) or ``"build"`` (a build
    leftover, :data:`BUILD_FILES`, at the top of the work directory or in ``build_dir``, the
    kernel's tree-form build directory). None keeps it, and so does every file not named here:
    sources, plan files and their inputs, patches and their cubins, notes, history, saved data, an
    import's files. Without ``kernel`` nothing is a build file, and the kernel's own
    ``<kernel>.cubin`` and ``<kernel>.ptx`` never are, even when its name makes one of them read
    like a leftover (a kernel named ``split`` runs from ``split.cubin``). A ``"build"`` file goes
    only for a kernel :func:`rebuildable` allows."""
    parts = tuple(parts)
    if not parts or any(p in ("", ".", "..") or os.sep in p for p in parts):
        return None
    name = parts[-1]
    _part, made_again = _work_part(list(parts))
    if made_again:
        return "caches"
    if kernel is None or name in (kernel + ".cubin", kernel + ".ptx"):
        return None
    if name in _sp().BUILD_FILES and (len(parts) == 1 or (
            len(parts) == 2 and build_dir is not None and parts[0] == build_dir)):
        return "build"
    return None


def _tree_build_dir(row) -> Optional[str]:
    """The directory below a kernel's work directory that its tree-form build writes, from its
    catalog row: a build names its kernel after its main source and writes in a directory of that
    name, or of ``<name>.build`` for a name the kernel's own folders take (pipeline.py:build_dir,
    names.py:target_dir_name), which for a tree build lies below the kernel's own
    (serve/recompile_prepare.py: ``build_workdir``). So a row whose
    ``kernel`` is not the kernel's own name was built as a tree. None otherwise."""
    built = row.get("kernel") if isinstance(row, dict) else None
    if not (isinstance(built, str) and built) or built.startswith(".") or os.sep in built:
        return None
    built = target_dir_name(built)
    if not _kernel_name(built) or built in _NOT_BUILDS or built in (SHADOW, MEMO_DEPS):
        return None
    return built


def build_dir_of(data_dir: str, name: str) -> Optional[str]:
    """The directory kernel ``name``'s tree-form build writes (:func:`_tree_build_dir`), from its
    catalog row; None for a kernel built from its own ``<name>.cu``, which writes none, and for a row
    that cannot be read."""
    from ..catalog_heads import picker_row
    try:
        row = picker_row(data_dir, name)
    except Exception:                              # noqa: BLE001 - an unreadable row names none
        return None
    return None if isinstance(row, dict) and row.get("kernel") == name else _tree_build_dir(row)


#: the most bytes an artifact file may hold, and decode to, for :func:`_artifact_import` to read
#: it; a bigger one counts as unreadable, so its kernel keeps its build files
_ARTIFACT_MAX = 256 << 20


# the answers of :func:`_artifact_import` by the artifact file's identity (its path, inode, size and
# times), so a pass of the workspace rules each hour reads an artifact again only once it changes
_IMPORT_MEMO: Dict[tuple, Optional[bool]] = {}
_IMPORT_MEMO_MAX = 8192
_UNKNOWN = object()


def _artifact_import(data_dir: str, name: str, path: Optional[str] = None) -> Optional[bool]:
    """Whether the kernel's artifact (at ``path`` when the caller has resolved it,
    versions.artifact_path's) comes from an import: it carries a top-level ``import`` block
    or the import's origin (import_artifact.py:is_import). The file is read through no link and
    decoded as the item store stores it, plain or gzip-encoded (items.decode_payload). None when it
    cannot be read or decoded, which :func:`rebuildable` takes as no. Only an artifact holding the
    word is parsed, and each answer is kept by the open file's identity (:data:`_IMPORT_MEMO`)."""
    from .. import items, versions
    from ..nofollow import open_regular
    try:
        path = versions.artifact_path(data_dir, name) if path is None else path
        fd = open_regular(path, max_bytes=_sp()._ARTIFACT_MAX)
    except (OSError, ValueError, items.ItemError):
        return None
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        key = (path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        got = _IMPORT_MEMO.get(key, _UNKNOWN)
        if got is _UNKNOWN:
            try:
                stored = f.read(_sp()._ARTIFACT_MAX + 1)
            except OSError:
                return None
            got = _artifact_import_of(stored)
            if len(_IMPORT_MEMO) >= _IMPORT_MEMO_MAX:
                _IMPORT_MEMO.clear()                 # another thread may clear it too: got stays ours
            _IMPORT_MEMO[key] = got
        return got


def _gunzip(stored: bytes, cap: int) -> Optional[bytes]:
    """The bytes a gzip-encoded payload holds, every member of it, or None when it is damaged or
    decodes past ``cap``: one zlib call per member, which runs without the GIL, where the gzip
    module's reader loops in Python (an hourly pass of the workspace rules decodes every artifact)."""
    import zlib
    raw, rest = b"", stored
    try:
        while rest:
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            raw += d.decompress(rest, cap + 1 - len(raw))
            if d.unconsumed_tail or len(raw) > cap or not d.eof:
                return None
            rest = d.unused_data.lstrip(b"\x00")    # zero padding after a member, as gzip.GzipFile skips it
    except zlib.error:
        return None
    return raw


def _artifact_import_of(stored: bytes) -> Optional[bool]:
    """:func:`_artifact_import`'s answer for an artifact file's stored bytes."""
    from .. import items
    from ..import_artifact import is_import
    if len(stored) > _sp()._ARTIFACT_MAX:
        return None
    raw = _gunzip(stored, _sp()._ARTIFACT_MAX) if stored[:2] == items.GZIP_MAGIC else stored
    if raw is None:
        return None
    if b'"import"' not in raw:
        return False
    try:
        doc = json.loads(raw)
    except ValueError:
        return None
    return isinstance(doc, dict) and ("import" in doc or is_import(doc))


def imported(data_dir: str, workdir: str, name: str) -> bool:
    """Whether kernel ``name`` came from an import, by its marker (launch/records.py:MARKER) or
    its catalog row (import_artifact.py:ORIGIN), the two the serve itself asks
    (launch/records.py:is_imported). Its artifact's ``import`` block :func:`rebuildable` reads too."""
    from ..catalog_heads import picker_row
    from ..import_artifact import ORIGIN
    from ..launch.records import MARKER
    if os.path.lexists(os.path.join(workdir, name, MARKER)):
        return True
    try:
        row = picker_row(data_dir, name)
    except Exception:                              # noqa: BLE001 - an unreadable row: rebuildable says no
        return False
    return isinstance(row, dict) and row.get("origin") == ORIGIN


def rebuildable(data_dir: str, workdir: str, name: str) -> Tuple[bool, str]:
    """``(True, why)`` when kernel ``name``'s build files are made again by its next build: its
    source is one this serve compiles (``<name>.cu`` beside its build, or a tree under ``tree/``).
    ``(False, why)`` for an imported kernel (an ``import.json`` marker, a catalog row from an
    import, or an artifact with an ``import`` block), whose cubin, PTX, SASS and line table came
    from outside and cannot be made again; for a reference twin, whose build is a reference; and
    whenever anything is unknown."""
    from .. import items
    from ..catalog_heads import picker_row
    from ..launch.records import MARKER
    if not (items.family.kernel_ok(name) and _kernel_name(name)):
        return False, "not a kernel's name"
    if is_twin(name):
        return False, "a reference twin: its build is a reference, which a free never touches"
    kdir = os.path.join(workdir, name)
    if not (_real_dir(kdir) and _inside(kdir, workdir)):
        return False, "its work directory is missing or reached through a link"
    if os.path.lexists(os.path.join(kdir, MARKER)):
        return False, "imported: its cubin, PTX and SASS came from outside and cannot be made again"
    try:
        row = picker_row(data_dir, name)
    except Exception:                              # noqa: BLE001 - unknown: kept
        return False, "its catalog row cannot be read"
    if not isinstance(row, dict):
        return False, "it has no catalog row"
    if row.get("origin") is not None:
        return False, "imported: its catalog row comes from an import"
    marked = _artifact_import(data_dir, name)
    if marked is not False:
        return False, ("imported: its artifact carries an import block" if marked
                       else "its artifact cannot be read")
    if row.get("kernel") == name:
        source = os.path.join(kdir, name + ".cu")
        if _regular(source) is not None:
            return True, f"its source is {name}.cu, which the serve compiles"
        return False, "it has no source the serve compiles"
    if _tree_build_dir(row) is not None and _real_dir(os.path.join(kdir, "tree")):
        return True, "its source is the tree the serve compiles"
    return False, "it has no source the serve compiles"


def _regular(path: str):
    """The lstat of ``path`` when it is a regular file, else None."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return st if stat.S_ISREG(st.st_mode) else None
