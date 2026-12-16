"""GET /api/subjects: projects -> targets -> kernels -> latest versions, read off the
documents the builders write, with per-document memos and budgeted reads, and the boot
catalog warm-up."""
from __future__ import annotations

import contextlib
import json
import os
import stat
import sys
import threading
import time
from typing import Optional

from rsi_core import forksafe
from ..statkey import stat_key

from . import catalog_ops as _catalog_ops
from . import demo_state as _demo_state
from .project_ops import _op_projects

# The comment block at the top of a source file rides /api/subjects as its tooltip.  A
# project target is the row read most, so it gets the generous cap; a scratch row is one
# of a hundred.  A header longer than DOC_READ_BYTES is a file with no header.
DOC_MAX_LINES, DOC_MAX_CHARS = 40, 1600
DOC_SCRATCH_LINES, DOC_SCRATCH_CHARS = 14, 600
DOC_READ_BYTES = 16 * 1024


def lead_comment(text: str, max_lines: int = DOC_MAX_LINES, max_chars: int = DOC_MAX_CHARS) -> str:
    """The comment block at the top of a C/C++/CUDA source as plain text, "" when the file
    opens with code.  The scan is over characters, so ``/* doc */ int x;`` yields ``doc``;
    a preprocessor line stops it.  Capped by lines and characters, and a cut is stated in
    one extra line naming how many comment lines were dropped."""
    src = text or ""
    n = len(src)
    out: list = []
    blanks = 0                      # blank lines held back until real text
    i = 0

    def emit(line: str) -> None:
        nonlocal blanks
        if out:                     # never a leading blank run
            out.extend([""] * min(blanks, 1))
        blanks = 0
        out.append(line.rstrip())

    def emit_block(body: str) -> None:
        for raw in body.split("\n"):
            b = raw.strip()
            if b.startswith("*"):
                b = b[1:]
                if b[:1] == " ":
                    b = b[1:]
            emit(b)

    while i < n:
        j = i
        while j < n and src[j] in " \t\r":
            j += 1
        if j >= n:
            break
        if src[j] == "\n":
            if out:
                blanks += 1
            i = j + 1
            continue
        if src.startswith("//", j):
            eol = src.find("\n", j)
            if eol < 0:
                eol = n
            body = src[j + 2:eol]
            emit(body[1:] if body[:1] == " " else body)
            i = eol + 1
            continue
        if src.startswith("/*", j):
            close = src.find("*/", j + 2)
            if close < 0:
                emit_block(src[j + 2:])
                break
            emit_block(src[j + 2:close])
            i = close + 2
            continue
        break                       # the first line of real content

    while out and not out[-1]:
        out.pop()
    if not out:
        return ""
    kept: list = []
    used = 0
    for line in out:
        if len(kept) >= max_lines:
            break
        add = len(line) + (1 if kept else 0)
        if kept and used + add > max_chars:
            break
        if not kept and len(line) > max_chars:
            line = line[:max_chars]      # one very long first line
            add = len(line)
        kept.append(line)
        used += add
    doc = "\n".join(kept).rstrip()
    cut = len(out) - len(kept)
    if cut:
        doc += "\n… (%d more comment line%s)" % (cut, "" if cut == 1 else "s")
    return doc


def _line_count(text: str) -> int:
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def _directory_identity(path: str):
    from ..statkey import inode_key
    try:
        st = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    return inode_key(st) if stat.S_ISDIR(st.st_mode) else None


@contextlib.contextmanager
def _root_descriptors(roots):
    with contextlib.ExitStack() as stack:
        descriptors = {}
        for root in roots:
            if root in descriptors:
                continue
            try:
                fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            except OSError:
                continue
            stack.callback(os.close, fd)
            descriptors[root] = fd
        yield descriptors


def _checked_child(path: str, root: str, identity, root_fd=None):
    """An ordinary descendant of this answer's resolved root, or None for full resolution.
    Recheck the root and every descendant component for each source. A root replacement or a
    symlink therefore never inherits a previously accepted prefix, even within one answer.
    """
    if identity is None or root_fd is None or not path.startswith(root + os.sep):
        return None
    try:
        # A renamed ancestor can keep the root inode alive behind a new symlink. The kernel's
        # current pathname of this held descriptor detects that move without rescanning every
        # ancestor for every source. Platforms without this pathname use full resolution.
        if os.readlink(f"/proc/self/fd/{root_fd}") != root:
            return None
    except OSError:
        return None
    parts = path[len(root) + 1:].split(os.sep)
    if ".." in parts or _directory_identity(root) != identity:
        return None
    full = root
    for part in parts:
        if part in ("", "."):
            continue
        full = os.path.join(full, part)
        try:
            mode = os.lstat(full).st_mode
        except OSError:
            return None
        if stat.S_ISLNK(mode):
            return None
    return full


def _date_rows(data_dir: str, projects: list, scratch: list) -> None:
    """Give each row its kernel's ``created_ns`` and ``modified_ns`` (items/history_keys.py
    ``kernel_times``), and a project the oldest and newest of its versioned targets'. A row gets a key
    only when its time is known."""
    from ..catalog_heads import kernel_of_file
    from ..items.history_keys import kernel_times
    times = kernel_times(data_dir)
    for srow in scratch:
        if isinstance(srow, dict):
            srow.update(times.get(kernel_of_file(srow.get("file")), {}))
    for prow in projects:
        for trow in prow["targets"]:
            trow.update(times.get(trow.get("artifact_name"), {}))
        versioned = [times[t["artifact_name"]] for t in prow["targets"] if t.get("artifact_name") in times]
        # a target whose creation is unknown may be the oldest, so the project's creation is unknown too
        if versioned and all("created_ns" in t for t in versioned):
            prow["created_ns"] = min(t["created_ns"] for t in versioned)
        modified = [t["modified_ns"] for t in versioned if "modified_ns" in t]
        if modified:
            prow["modified_ns"] = max(modified)


# A kernel whose rows another project's rows also decide: the whole list answers it (_projects_of).
SHARED = "shared"


def _projects_of(cfg, file: Optional[str]):
    """The ids of the projects whose rows a build of ``file`` can change: the one whose target builds it (or its
    reference twin), or none. Every project (None) for the whole list, and when the ownership read is busy, so the
    answer then holds every project row, as the whole list does, rather than failing. :data:`SHARED` when a second
    project claims one of that project's artifacts: the whole list then gives such a row its freshness from the
    last claimant it lists, and only a read of the whole list says which rows that touches."""
    if file is None:
        return None
    from ..items import ItemError
    from ..names import kernel_of
    from .project_owners import claims_all
    try:
        groups = claims_all(cfg.data_dir)
    except ItemError as e:
        if e.code != "project_busy":
            raise
        return None
    claimants = {}                        # artifact name -> the projects that claim it
    for recorded, derived in groups:
        for name, (pid, _tid) in recorded + derived:
            claimants.setdefault(name, set()).add(pid)
    mine = claimants.get(kernel_of(file[:-len(".json")]), set())
    if any(len(pids) > 1 for pids in claimants.values() if pids & mine):
        return SHARED
    return mine


def _family_rows(rows: list, file, projects: list) -> list:
    """``rows`` when ``file`` is None, else the rows a build of ``file`` can change: its own, and
    with ``projects`` holding its project alone, every target's (a target's build moves the
    project's revision, which each target's freshness reads), each with its kernel and its
    reference twin, so the rules that read another row (a twin is hidden beside its kernel and
    inherits its freshness) find that row here too."""
    if file is None:
        return rows
    from ..names import kernel_of
    names = {kernel_of(file[:-len(".json")])} | {kernel_of(t["artifact_name"])
                                                 for p in projects for t in p["targets"]}
    return [r for r in rows if isinstance(r, dict) and kernel_of(str(r.get("file", ""))[:-len(".json")]) in names]


# The most function names, as JSON text, that one row and one answer may list (Subjects._scratch_fn_info). On
# the owner's store the longest list is 1.7 KB (p99 348 bytes) and an answer's lists total about 60 KB, so
# every ordinary kernel and store is listed whole, while a kernel of thousands of functions, or a store of
# many, adds its count and ``functions_cut`` rather than megabytes.
FN_NAMES_MAX_BYTES = 16 * 1024
FN_NAMES_ANSWER_MAX_BYTES = 2 * 1024 * 1024
# The most a row's memo entry holds whole, so list_kernels' query searches a cut row's names
# (Subjects.cut_functions). A descriptor's list has no size bound of its own, so past this only the count is kept.
FN_NAMES_HELD_MAX_BYTES = 1024 * 1024


def _descriptor_facts(desc) -> Optional[dict]:
    """A listed artifact's function names, their count and its source's line count, from the descriptor
    of the version it is the payload of, or None when the descriptor cannot say all of
    :func:`_artifact_facts`, and the listing then reads the artifact. ``versions.version_descriptor``
    writes ``target.functions`` (the sorted names of the artifact's functions, so distinct strings) and
    ``stats.source_lines`` (at least 1, and only when the artifact's own source is a non-empty text) from
    the artifact it describes, by the same rules. It answers only for a descriptor of exactly that shape:
    of the schema that function writes, of a lineage it sets itself and never an import's (whose import
    block only the artifact holds; a patch's lineage is its writer's, and a patched import is still an
    import), and with ``source_lines``, which descriptors before 2026-09 lack for artifacts that have a
    source. Anything else, a damaged descriptor included, is None, never an error."""
    from ..versions import VERSION_SCHEMA
    if not isinstance(desc, dict) or desc.get("schema") != VERSION_SCHEMA:
        return None
    lineage, target, stats = desc.get("lineage"), desc.get("target"), desc.get("stats")
    if not (isinstance(lineage, dict) and lineage.get("kind") in ("source-build", "variant")
            and isinstance(target, dict) and isinstance(stats, dict)):
        return None
    fns, lines = target.get("functions"), stats.get("source_lines")
    if not (isinstance(fns, list) and all(isinstance(f, str) for f in fns) and fns == sorted(set(fns))
            and type(lines) is int and lines >= 1):
        return None
    return {"functions": list(fns), "n_functions": len(fns), "source_lines": lines}


def _artifact_facts(path: str) -> dict:
    """What :func:`_descriptor_facts` says, and an import's import block, read from the artifact itself:
    {} when it cannot be read."""
    from .. import items
    try:
        art = json.loads(items.read_payload(path))
        fns = sorted((art.get("functions") or {}).keys())
        src = art.get("orig_source")
        info = {"functions": fns, "n_functions": len(fns)}
        if isinstance(src, str) and src:
            info["source_lines"] = _line_count(src)
        imp = art.get("import")
        if art.get("origin") == "import" and isinstance(imp, dict):
            info["import"] = {k: imp.get(k) for k in (
                "dsl", "dsl_label", "dsl_version", "subject",
                "captured_at", "host") if imp.get(k) is not None}
        return info
    except (OSError, ValueError, AttributeError):
        return {}


def _row_kernel(fname) -> Optional[str]:
    """The kernel a scratch row's ``<name>.json`` names, or None for any other file."""
    ok = isinstance(fname, str) and os.sep not in fname and fname.endswith(".json")
    return fname[:-len(".json")] if ok else None


def _subjects_rounds(srv, rounds: int = 40) -> int:
    """Call ``srv.subjects_payload()`` (``srv`` is a :class:`Subjects`) until a call leaves no read
    for a later one, at most ``rounds`` times, and return the calls made.  Never raises.

    Each call spends its own read budget, so a later call can only add what an earlier one
    left out. The rounds used to end at the first call under 60 ms, but on the owner's store
    every call costs about 200 ms with its memos full, so all 40 ran, about 9 s of the
    serve's CPU beside the first builds after each restart."""
    made = 0
    try:
        for _ in range(rounds):
            made += 1
            left = getattr(srv, "_subj_reads_left", None)
            srv.subjects_payload()
            if getattr(srv, "_subj_reads_left", None) == left:
                break
    except Exception:
        pass
    return made


class Subjects:
    """The serve's subject catalog, which LiveServer holds as ``subjects``: its memos, its read
    budgets and its boot warm-up. ``op_config`` returns the config of the workspace it lists."""

    # Scratch rows name only the kernel. Their function lists come from the version descriptor, which a
    # build writes beside the artifact (_descriptor_facts), so a listing reads no artifact, whatever its
    # size. A version whose descriptor cannot say them is read from the artifact JSON, whose json.load
    # runs ~100 MB/s. So, for those: a stat-keyed cache, a per-file cap, and a per-call budget that lets
    # a cold tree fill over a few calls.
    _SUBJ_FN_MAX_BYTES = 8 * 1024 * 1024      # per file read: ~70 ms worst case
    _SUBJ_FN_BUDGET_S = 0.25                  # new-file reads per call

    def __init__(self, op_config):
        self._op_config = op_config
        # Reads any call left to a later one, out of budget or raced by an invalidation: the
        # boot warm-up's rounds go on only while a round left one (_subjects_rounds). It only
        # grows, so another thread's call can make the rounds go on, never end them early.
        self._subj_reads_left = 0
        self._subj_fn_cache: dict = {}
        self._subj_doc_cache: dict = {}
        self._source_cache_epoch = 0          # bumped by forget, so a raced read stays out of the memo
        self._catalog_warm_done: Optional[threading.Event] = None

    def forget(self) -> None:
        """Drop the source-comment memo after a workspace's files changed or went."""
        self._source_cache_epoch += 1
        self._subj_doc_cache.clear()

    def _scratch_fn_info(self, rows: list, paths: dict, version_descs: dict) -> None:
        """Give each row its artifact's function list. ``paths`` and ``version_descs`` are the answer's
        ``versions.artifact_paths`` by kernel name, which hold every row's kernel. A row whose names pass
        :data:`FN_NAMES_MAX_BYTES`, or would take the answer's names past :data:`FN_NAMES_ANSWER_MAX_BYTES`,
        lists none and says ``functions_cut`` beside its true ``n_functions``; the page then reads the names
        from the version index (app_nav.js scratchFns)."""
        from .. import items
        cache = self._subj_fn_cache
        spent = 0.0
        listed = 0                    # bytes of names this answer lists so far, in row order
        for row in rows:
            name = _row_kernel(row.get("file"))
            path = paths[name] if name is not None else None
            if path is None:
                continue
            fname = row["file"]
            from ..statkey import from_stat
            try:
                st = os.stat(path)
            except OSError:
                continue
            # the path changes with each version, so it is part of the key
            key = (path, *from_stat(st))
            hit = cache.get(fname)
            if hit is None or hit[0] != key:
                try:
                    size = items.payload_claimed_size(path)
                except OSError:
                    continue
                # every row's weight, decoded, so the client's mega-artifact guard warns before a fetch
                row["bytes"] = size
                info = _descriptor_facts(version_descs[name])
                if info is None:
                    if size > self._SUBJ_FN_MAX_BYTES:
                        continue                   # honest omission, never a stall
                    if spent > self._SUBJ_FN_BUDGET_S:
                        self._subj_reads_left += 1     # a later call reads it
                        continue
                    t0 = time.monotonic()
                    info = _artifact_facts(path)
                    spent += time.monotonic() - t0
                names = len(json.dumps(info["functions"])) if "functions" in info else 0
                if names > FN_NAMES_HELD_MAX_BYTES:
                    info = {k: v for k, v in info.items() if k != "functions"}
                hit = (key, {"bytes": size, **info}, names)
                cache[fname] = hit
            _key, facts, names = hit
            if names > FN_NAMES_MAX_BYTES or listed + names > FN_NAMES_ANSWER_MAX_BYTES:
                facts = {k: v for k, v in facts.items() if k != "functions"}
                facts["functions_cut"] = True
            else:
                listed += names
            row.update(facts)

    def cut_functions(self, fname: str) -> list:
        """The whole function names the memo holds for scratch file ``fname``, so that list_kernels' query
        searches a row the answer marked ``functions_cut`` as it searches a listed one: [] when it holds none
        (names past :data:`FN_NAMES_HELD_MAX_BYTES`, which it never keeps)."""
        hit = self._subj_fn_cache.get(fname)
        return list(hit[1].get("functions") or []) if hit else []

    # A catalog row's `source` is a string, so reading it is bounded: confined to the
    # workdir or data dir, regular files only (a FIFO blocks open() forever), capped in
    # bytes, and only new reads spend the per-call budget.
    _SUBJ_DOC_BUDGET_S = 0.10        # NEW reads per /api/subjects call
    _SUBJ_DOC_CACHE_MAX = 4096

    @staticmethod
    def _confined(path: str, roots, *, resolved_roots: bool = False,
                  root_identities=None, root_fds=None) -> Optional[str]:
        """`path` resolved if it lands inside one of `roots` (a relative path is tried
        against each), else None."""
        if resolved_roots and root_identities is not None:
            for root in roots:
                candidate = path if os.path.isabs(path) else os.path.join(root, path)
                full = _checked_child(candidate, root, root_identities.get(root),
                                      (root_fds or {}).get(root))
                if full is not None:
                    return full
        for root in roots:
            if not root:
                continue
            base = root if resolved_roots else os.path.realpath(root)
            full = os.path.realpath(path if os.path.isabs(path) else os.path.join(root, path))
            if full == base or full.startswith(base + os.sep):
                return full
        return None

    def _source_doc(self, path: str, roots, max_lines: int, max_chars: int, budget: float = None,
                    *, resolved_roots: bool = False, root_identities=None, root_fds=None):
        """``(doc, seconds_spent)``; doc is "" for anything this will not read."""
        epoch = self._source_cache_epoch
        full = self._confined(path, roots, resolved_roots=resolved_roots,
                              root_identities=root_identities, root_fds=root_fds)
        if full is None:
            return "", 0.0
        try:
            st = os.stat(full)
        except OSError:
            return "", 0.0
        if not stat.S_ISREG(st.st_mode):
            return "", 0.0
        from ..statkey import from_stat
        cache = self._subj_doc_cache
        key = (from_stat(st), max_lines, max_chars)
        hit = cache.get(full)
        if hit is not None and hit[0] == key:
            return hit[1], 0.0
        if budget is not None and budget <= 0:
            self._subj_reads_left += 1
            return "", 0.0           # honest omission, never a stall
        t0 = time.monotonic()
        try:
            with open(full, "rb") as f:
                raw = f.read(DOC_READ_BYTES)
            doc = lead_comment(raw.decode("utf-8", "replace"), max_lines, max_chars)
        except OSError:
            doc = ""
        spent = time.monotonic() - t0
        if len(cache) >= self._SUBJ_DOC_CACHE_MAX:
            cache.clear()            # a bound, not a policy
        if epoch == self._source_cache_epoch:
            cache[full] = (key, doc)
        else:
            self._subj_reads_left += 1   # an invalidation raced the read, so a later call reads it
        return doc, spent

    # Project rows memoized by (document stat, build-index stat): parsing every document
    # per call cost 350 ms on the live server (115 documents, 51 MB), and the UI asks after
    # every build.  Only build status and artifact size are refreshed per call.
    _SUBJ_ROW_CACHE_MAX = 1024
    _SUBJ_ROW_CACHE: dict = forksafe.fresh({})        # pid -> (sig, template row, revision)
    _SUBJ_ROW_LOCK = forksafe.fresh(threading.Lock())

    @staticmethod
    def _stat_sig(path):
        try:
            return stat_key(path)
        except TypeError:
            return None

    def _project_template(self, cfg, row: dict, pid: str):
        """``(template, revision)`` of :meth:`_subject_project_template`, from the memo while the
        document and its build index keep their stats. The template is shared, so read it only."""
        from .project2_store import _pindex_path
        from .project_ops import _confined, _projects_dir
        sig = (self._stat_sig(_confined(_projects_dir(cfg), pid)),
               self._stat_sig(_pindex_path(cfg, pid)))
        with self._SUBJ_ROW_LOCK:
            hit = self._SUBJ_ROW_CACHE.get(pid)
        if hit is not None and hit[0] == sig and sig[0] is not None:
            return hit[1], hit[2]
        template, rev = self._subject_project_template(cfg, row, pid)
        with self._SUBJ_ROW_LOCK:
            if sig[0] is not None:
                self._SUBJ_ROW_CACHE[pid] = (sig, template, rev)
                while len(self._SUBJ_ROW_CACHE) > self._SUBJ_ROW_CACHE_MAX:
                    self._SUBJ_ROW_CACHE.pop(next(iter(self._SUBJ_ROW_CACHE)))
        return template, rev

    def _subject_project_row(self, cfg, pid: str, template: dict, rev, paths: dict, selected: dict) -> dict:
        """A project's row from its template, with each target's status, freshness and size now.
        ``paths`` is the answer's ``versions.artifact_paths``, which holds every target's artifact,
        and ``selected`` the answer's arches by GPU type (staleness._selected_arch)."""
        import copy
        from .. import items
        prow = copy.deepcopy(template)
        # as project_entries: only a recorded build whose artifact is on disk counts
        for trow in prow["targets"]:
            apath = paths[trow["artifact_name"]]
            status = "unbuilt"
            if trow.get("built_revision") and apath is not None:
                status = ("built" if trow.get("built_revision") == rev else "stale")
            from .staleness import project_state, state, target_status
            from .tree_record import stat_sha
            fresh = (project_state(cfg, trow, rev, gpu_type=prow.get("gpu_type"), pid=pid, tid=trow["id"],
                                   selected=selected, tree_sha=stat_sha)
                     if status != "unbuilt" else state())
            trow["freshness"] = fresh
            trow["stale"] = fresh["stale"]
            trow["status"] = target_status(fresh, status)
            if status != "unbuilt":
                try:
                    trow["bytes"] = items.payload_claimed_size(apath)
                except OSError:
                    pass
        prow["n_built"] = sum(1 for t in prow["targets"] if t["status"] != "unbuilt")
        return prow

    def _subject_project_template(self, cfg, row: dict, pid: str):
        """The document-derived part of a project row, and the document's revision."""
        from .project2_store import _load_pindex, _load_project2, artifact_name, revision_of
        proj, _err = _load_project2(cfg, pid)   # None for non-@2 docs
        ptargets = _load_pindex(cfg, pid).get("targets") or {}
        rev = revision_of(proj) if proj else None
        tids = ([t.get("id") for t in (proj.get("targets") or [])
                 if isinstance(t, dict)] if proj else sorted(ptargets))
        targets = []
        for tid in tids:
            built = ptargets.get(tid) or {}
            name = built.get("artifact_name") or artifact_name(pid, tid)
            entries = (built.get("entries") or (built.get("scan") or {}).get("entries") or [])
            trow = {
                "id": tid, "artifact_name": name, "built_revision": built.get("built_revision"),
                "arch": built.get("arch"), "version_id": built.get("version_id"),
                "cubin_sha256": built.get("cubin_sha256"), "kernels": entries,
                "n_kernels": len(entries)}
            for key in ("pipeline_version", "nvcc_flags", "unroll_mode"):
                if key in built:
                    trow[key] = built[key]
            trow["entries"] = entries
            tdoc = next((t for t in (proj.get("targets") or [])
                         if isinstance(t, dict) and t.get("id") == tid),
                        None) if proj else None
            if isinstance((tdoc or {}).get("group"), str):
                trow["group"] = tdoc["group"]
            main = (tdoc or {}).get("main")
            if isinstance(main, str) and main:
                trow["main"] = main
                rec = (proj.get("files") or {}).get(main)
                text = rec.get("content") if isinstance(rec, dict) else rec
                if isinstance(text, str):
                    trow["main_lines"] = _line_count(text)
                    trow["doc"] = lead_comment(text[:DOC_READ_BYTES])
            if (proj.get("extra") or {}).get("agent_workspace", {}).get("schema") == "kscope-workspace@1":
                trow["workspace"] = True
            targets.append(trow)
        # older listing rows carry no name or timestamp; the document always does
        prow = {"id": pid,
                "name": row.get("name") or (proj or {}).get("name") or pid, "arch": row.get("arch"),
                "updated_ns": (row.get("updated_ns")
                               or (proj or {}).get("updated_ns")),
                "n_targets": len(targets), "targets": targets}
        if proj:
            files = proj.get("files") or {}
            texts = [rec.get("content") if isinstance(rec, dict) else rec for rec in files.values()]
            prow["n_files"] = len(files)
            prow["source_lines"] = sum(_line_count(t) for t in texts if isinstance(t, str))
            notes = proj.get("notes")
            if isinstance(notes, str) and notes.strip():
                prow["notes"] = notes.strip()[:DOC_MAX_CHARS]
            # a project meant for one GPU: its targets' source-pane builds go there, as its Run does,
            # so it is passed as saved: the Run matches the catalog by that exact spelling
            gt = proj.get("gpu_type")
            if isinstance(gt, str) and gt.strip():
                prow["gpu_type"] = gt
        src = proj if proj else row
        cat = src.get("category")
        if isinstance(cat, str) and cat.strip():
            prow["category"] = cat.strip()
        if src.get("archived") is True:
            prow["archived"] = True
        return prow, rev

    # The boot catalog warm-up: a cold serve's first page asks for the project listing and
    # the subjects at once, and on a big catalog over a cold disk that scan is the page's
    # wait.  Until its first pass ends, a read that opts in (`loading_ok`) answers
    # "loading" with no list (an empty list would read as "no projects"); any other read of
    # the whole list from the page's routes waits for the pass.  A read of one kernel's rows
    # (`?file=`) never waits (handler_api.py _subjects_get).  A serve that never
    # starts a warm-up never says "loading".
    _CATALOG_WAIT_S = 0.5
    _CATALOG_BLOCK_S = 120.0
    _CATALOG_RETRY_MS = 500

    def start_catalog_warm(self) -> Optional[threading.Thread]:
        """Scan the catalog once on a daemon thread; the first pass ends the loading state,
        failed or not.  Once per serve: None when one was already started."""
        if self._catalog_warm_done is not None:
            return None
        done = self._catalog_warm_done = threading.Event()

        def _go():
            t0 = time.monotonic()
            try:
                self.subjects_payload()
            except Exception as e:      # advisory: the reads answer for themselves
                print(f"[serve] catalog warm-up failed: {e}", file=sys.stderr, flush=True)
            finally:
                done.set()
            print(f"[serve] catalog warm in {time.monotonic() - t0:.2f} s", flush=True)
            t1 = time.monotonic()
            made = _subjects_rounds(self)
            print(f"[serve] catalog memos filled in {made} more reads, {time.monotonic() - t1:.2f} s", flush=True)
        t = threading.Thread(target=_go, daemon=True, name="kscope-catalog-warm")
        t.start()
        return t

    def catalog_loading(self, wait_s: float = 0.0) -> bool:
        done = self._catalog_warm_done
        if done is None:
            return False
        return not (done.wait(wait_s) if wait_s > 0 else done.is_set())

    def catalog_answer_loading(self, loading_ok: bool) -> bool:
        if loading_ok:
            return self.catalog_loading(self._CATALOG_WAIT_S)
        self.catalog_loading(self._CATALOG_BLOCK_S)
        return False

    def catalog_loading_payload(self, schema: str) -> dict:
        return {"ok": True, "stage": "loading", "loading": True,
                "schema": schema, "retry_ms": self._CATALOG_RETRY_MS,
                "note": "the serve is still reading its catalog after start; ask again"}

    def subjects_payload(self, file: Optional[str] = None) -> dict:
        """GET /api/subjects and the MCP list_kernels tool.  Read-only.  With ``file`` (a kernel's
        ``<name>.json``), only the rows a build of that kernel can change (:func:`_family_rows`),
        each exactly as the whole list has it: the page's read after it builds the kernel it shows. The one
        exception is a row past the answer's :data:`FN_NAMES_ANSWER_MAX_BYTES`, which the whole list cuts and
        a ``file`` listing, with fewer rows before it, may list whole."""
        cfg = self._op_config()
        from ..items import database
        # A serve lays its store when it starts, so a missing file means the store vanished, and an
        # empty listing would hide that.
        database.require(cfg.data_dir)
        from .validate import catalog_cache_only
        with database.operation(), catalog_cache_only():         # the catalog warm-up and idle-flush threads have no scope
            return self._subjects_payload(cfg, file)

    def _subjects_payload(self, cfg, file=None) -> dict:
        from ..items import views
        wanted = _projects_of(cfg, file)
        if wanted == SHARED:
            return {"ok": False, "code": "shared_artifact", "stage": "request",
                    "error": "another project claims an artifact of this kernel's project: read the whole list"}
        _code, listing = _op_projects(cfg, {})
        templates = []      # (project id, template, revision)
        for row in listing.get("projects") or []:
            pid = row.get("id")
            if wanted is not None and pid not in wanted:
                continue
            # `scratch` is a reserved coordinate no URL can address
            if isinstance(pid, str) and pid.lower() == "scratch":
                continue
            templates.append((pid, *self._project_template(cfg, row, pid)))
        try:
            from ..catalog_heads import picker_rows
            scratch = _family_rows(picker_rows(cfg.data_dir), file, [t for _pid, t, _rev in templates])
        except (OSError, ValueError, AttributeError):
            scratch = []
        # Roots are fixed for this answer, while every artifact and source path is still resolved afresh.
        # Resolving the same long root once per row repeats all its component stats.
        roots = [os.path.realpath(root) for root in (cfg.workdir, cfg.data_dir)]
        # every artifact the answer names, the scratch rows' and the project targets', resolved in one read
        from .. import versions
        names = {_row_kernel(r.get("file")) for r in scratch} - {None}
        names |= {t["artifact_name"] for _pid, template, _rev in templates for t in template["targets"]}
        paths, stored, version_descs = versions.artifact_paths(cfg.data_dir, names, root=roots[1])
        selected = {}       # the arch each GPU type selects, looked up once for the whole answer
        projects = [self._subject_project_row(cfg, pid, template, rev, paths, selected)
                    for pid, template, rev in templates]
        self._scratch_fn_info(scratch, paths, version_descs)
        _catalog_ops.scratch_decorate(cfg.data_dir, scratch)
        from .agent_copy import all_copies
        _copies = all_copies(cfg.workdir)
        for srow in scratch:
            nm = srow.get("file") if isinstance(srow, dict) else None
            if isinstance(nm, str) and nm[:-5] in _copies and nm.endswith(".json"):
                srow["copy_of"] = _copies[nm[:-5]]
        # a kernel's reference twin is part of that kernel, never a kernel of its own; one whose kernel is
        # gone stays listed, so nothing it holds is lost
        from ..import_artifact import ORIGIN
        from .ref_blocks_build import twin_of
        rows = {srow.get("file"): srow for srow in scratch if isinstance(srow, dict)}
        scratch = [srow for srow in scratch
                   if not (isinstance(srow, dict) and isinstance(srow.get("file"), str)
                           and twin_of(cfg, srow["file"], exists=lambda n: n + ".json" in rows,
                                       imported=lambda n: (rows.get(n + ".json") or {}).get("origin") == ORIGIN))]
        from .staleness import decorate
        from .tree_record import stat_sha
        # each tree file's digest is remembered by its stat: a listing holds every recorded tree to its build
        decorate(cfg, scratch, {t["artifact_name"]: t["freshness"] for p in projects for t in p["targets"]},
                 selected=selected, version_ids={n + ".json": v for n, v in stored.items()}, tree_sha=stat_sha)
        _date_rows(cfg.data_dir, projects, scratch)
        # a row whose source moved carries no doc and stays navigable
        root_identities = {root: _directory_identity(root) for root in roots}
        with _root_descriptors(roots) as descriptors:
            left = self._SUBJ_DOC_BUDGET_S
            for srow in scratch:
                src = srow.get("source")
                if not (isinstance(src, str) and src):
                    continue
                doc, spent = self._source_doc(src, roots, DOC_SCRATCH_LINES, DOC_SCRATCH_CHARS, left,
                                              resolved_roots=True, root_identities=root_identities,
                                              root_fds=descriptors)
                left -= spent
                if doc:
                    srow["doc"] = doc
        return {"ok": True, "schema": "lineinfo-split/subjects@1",
                "projects": projects, "scratch": scratch}
