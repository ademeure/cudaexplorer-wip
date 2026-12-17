"""Who has touched a kernel: two sticky marks in its work dir, which kernel_delete reads before a
delete over /mcp.

``made_via_mcp.json``: a request over /mcp made the kernel (it did not exist before that request).
``person_touched.json``: a request that did not come over /mcp wrote the kernel or may have, or a
writer that is no request wrote it. Agents and people share one workspace, and a loopback agent's
actor reads as ``human:local``, so the transport is what tells them apart: the page and every other
client post ``/api/<op>``.

A request marks a kernel in two ways, both set up in dispatch.py:_dispatch_scoped, the one door
every transport's request goes through, by the request's own ``via_mcp``.

Where it writes (:func:`watching`, around every request's dispatch, a read's too, and around the
op in an op worker, which writes in its own process). Every write of a kernel's metadata in the
item store names its kernel (items/written.py: a publication's row, a head, the kernel's claim),
and every whole file put in place through rsi_core.io's writers, or that a writer reports with
rsi_core.io.note_written (a plan evaluator's child, a cross-validation's capture), names the kernel
whose work dir, drafts (``<data>/drafts/<k>/``) or tutorial priors (``<data>/tutorials_prior/<k>/``)
the file really lies in, after symlinks. A person's request marks that kernel person_touched as it
writes, under the op's family hold, unless the write is :func:`housekeeping`, named exactly: the
product cache, a build memo, an op's scratch, a lock file, the marks, and the writes their writers
keep out: a held run's settle and tombstone (items.written.housekeeping) and a plan evaluation's own
resolved plan and inputs, by its stem and shape (plan_launch, plan_files._note_new). An under-mark loses a person's work and an over-mark only refuses
an agent's delete, which the page still makes, so any other lasting write marks: a read that writes
nothing marks nothing, and one that keeps a file (a cross-validation's capture, an init's samples
file) marks. One over /mcp marks made_via_mcp each kernel whose claim it made and whose work dir
was not there when it began, once it ran, but never a kernel a pack brought, since a pack carries
no marks (items/written.py:importing). A removal is no write: a trim or a prune is housekeeping,
and a removal adds none of a person's work, so a person's ``workspace_free {older_than_days: 0}``
that removes an agent's runs marks nothing, and the agent's later delete takes nothing of the
person's. A helper thread watches with the family leases it carries (items.heads.carried). The
kernel comes from the path written, never from what a request says, so a path, a function or a
display name in a request marks nothing.

By what it names, for the writes no watch sees: a compiler's or another subprocess's output (nvcc
and ptxas write the build's files), a file written in place without the atomic writers (an append,
a SQLite file, a copy), and a thread that carries no watch. A request names the kernels its op
holds (op_kernels.kernels_of, which reads each name the way the op does: ``ak.json`` is ak, an
omitted name is ``live``, a stored item's id in a key that carries ids is its kernel, and a and b,
subject, items, version and run ids, a project's targets and an agent's checkout destination all
count), and each one's ``__ref`` twin, less the kernels it only reads from (:data:`_READ_FROM`: a
copy's source, a pinned version's kernel). A request not over /mcp marks each of those that exists
person_touched unless it only reads (:data:`READS`): past the server gate, once it is registered
(so a cancel sees it, and a request held at the gate says so at once), and before it waits for its
families, so a delete already waiting sees the mark, and again under its own family hold once its
op ran (dispatch.py,
:func:`after` with the held names), which covers a kernel it made or one that was made while it
waited, before any delete can take the family. Every request that is not on the read list marks,
an op added later too. A request over /mcp marks made_via_mcp each kernel it names that did not
exist before it and does after, unless a person mark is there. A refused write still marks: the
safe side. Nothing is read off a reply, whose names are no evidence.

The writers that are no request mark through :func:`note_person`: a draft the page saves or drops
(drafts.save and drafts.drop, from handler_api._post_draft), a retention override posted to
/api/settings (handler_api._settings_update), and a file watch's sync into a kernel's work dir,
under that kernel's family hold (handler_api._post_watch). A draft an op keeps (reset, rebuild) is
marked by that op's request, so an agent's own reset over /mcp marks nothing. A file a person edits
in the work dir by hand marks nothing until a request names the kernel. Nothing removes a mark but
the kernel's delete, which removes its work dir, and packs never carry one from a work dir's top
level (items/pack.py), so a kernel from before the marks, or an imported one, has neither and
refuses an /mcp delete.
"""
from __future__ import annotations

import contextlib
import os
import re
import threading
import time
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Tuple

from ..names import KERNEL_MARK_FILES as MARKS

MCP_MARK, PERSON_MARK = MARKS
SCHEMA = "kernelscope/kernel-mark@1"
#: a request with one of these set writes nothing, in every op whose own schema takes the key
_NO_WRITE = ("dry_run", "dump_only", "plan_only", "check_only")
#: ``{op: (key, value)}``: the op's own mode that stores nothing (ktime's check is CPU only, with no
#: build or GPU, and :func:`reads` takes its "full" form too; a trace_diff with ``store: false`` only answers; a dry run ``"submit"`` exports the
#: run's request)
_NO_WRITE_OF = {"ktime": ("check", True), "trace_diff": ("store", False),
                "sassrun": ("dry_run", "submit"), "project_run": ("dry_run", "submit")}
#: the mark a request gives each kernel it writes, by its transport (:func:`watching`; dispatch
#: sets it on a worker's op cfg as ``mark_as``, None for an op no request runs)
PERSON, MCP = "person", "mcp"


def _always(_body) -> bool:
    return True


def _none_of(*keys):
    return lambda body: all(body.get(k) is None for k in keys)


def _climb(body) -> bool:
    from .op_reads import climb
    return climb(body)


def _ref_set(body) -> bool:
    from .op_reads import READ_REQUESTS
    return READ_REQUESTS["ref_set"](body)


def _textedit(body) -> bool:
    from .textedit import readonly_intent
    return readonly_intent(body)


#: The ops of the op table (op_table._OPERATIONS) whose every request only reads: each answers from
#: what is stored and keeps nothing a person would miss once the kernel goes (a cache it fills is
#: made again). Read off the table op by op with each op's handler: the stored-result reads
#: (*_get, run_status), the listings, the h5_* reads, and the analyses and previews of a listing or a
#: stored run, and split_refine's poll of a build's search. An op that stores a record (compare,
#: trace_diff, sass_capture, a run, a build) is not.
_READ_OPS = (
    "comparison_get", "ktime_get", "power_get", "profile_get", "profile_source", "sass_trace_get",
    "sweep_get", "sweep_list", "trace_get", "run_status", "run_result",
    "compileiq_capabilities",
    "compileiq_list", "compileiq_result", "compileiq_servers", "compileiq_status",
    "runs", "state", "undo_list", "trace_list", "projects", "project_load", "project_entries",
    "bench_ledger", "stage_ledger", "workspace_usage", "store_export", "sass_pipes",
    "sass_sb_queues", "split_refine",
    # the workspace rules' dry run walks the workspace as workspace_usage does and removes nothing,
    # whatever the mode (usage._op_workspace_rules, space_rules.plan)
    "workspace_rules",
    "h5_accuracy", "h5_diff", "h5_list", "h5_meta", "h5_slice", "h5_stats",
    # it reads an .h5 as h5_meta does and keeps what it stages on KernelBox only
    "put_artifact",
    "diff", "sass_diff", "ktime_diff", "profile_diff", "ktime_query", "ktime_report",
    "trace_explain", "sass_deps", "sass_range", "sass_provenance", "sass_lint", "sass_banks",
    "sass_pane", "sass_pipe", "latency_recompute", "launch_preview", "readback_preview", "inline_sass_words",
    "inline_sass_optimize",
    # the SASS atlas, the ISA skim and the static diagnosis and check read and keep nothing
    "sass_atlas", "isa_skim", "sass_diagnose", "sass_check",
    "source_preprocessed", "defines_list", "import_ir", "correlate", "library_source", "library_symbol",
    # compile_advisor's nvcc scratch is in the product cache; a share is a copy kept apart from
    # the kernel, which stays when the kernel goes; the assembler and register checks keep nothing
    "compile_advisor", "share_create", "crossval_asm", "crossval_rw",
    # a text search reads the kernels it names in its searcher process
    "kernel_text_search")

#: ``{op: predicate}``: the requests that only read. A mixed op reads in the form its predicate
#: names (the op's own write keys absent, as agent_copy._writes and op_reads.READ_REQUESTS read
#: them). Any op not here marks every kernel it names.
READS = {
    **dict.fromkeys(_READ_OPS, _always),
    "exp_tree": _none_of("select"),                # select checks a node out
    "climb": _climb,                               # status, log, best, show
    "ref_set": _ref_set,
    "plan": _none_of("source", "copy_from", "update"),
    "plan_header": _none_of("source"),
    # a source is saved before it is evaluated; the evaluation's resolved plan and inputs
    # (plans/<stem>.resolved.json and .inputs.h5) are made again by the next one
    "plan_eval": _none_of("source"),
    "plan_generate": lambda body: not body.get("write"),
    # the sweep editor's preview reads; its save writes the plan file, or the source and a build
    "sweep_plan_edit": lambda body: body.get("save") is not True,
    # plan_convert is no read: its preview of a python plan freezes the plan's buffers into the
    # kernel's plans/<stem>.<digest>.data.h5, which the toml it answers with names
    "ref_config": lambda body: body.get("acceptance") is None and body.get("clear") is not True,
    "launch_spec": lambda body: body.get("clear") is not True and all(
        body.get(k) is None for k in ("launch", "build", "seed")),
    "ktime_marks": lambda body: body.get("op") in (None, "list"),
    "inline_sass_ref": lambda body: body.get("inspect") is True,
    "sass_textedit": _textedit,
    "kernel_meta": _none_of("archived", "tags"),
    # a delete removes the marks with the kernel, and a mark it wrote first would change the
    # fingerprint its dry run gave (artifact_delete is the same delete under its older name)
    "kernel_delete": _always,
    "artifact_delete": _always,
}


def reads(op_name: str, body) -> bool:
    """Whether this request only reads (:data:`READS`, or a dry run): it marks nothing. A
    :data:`_NO_WRITE` flag counts only in an op whose own schema takes it, so a stray one on a
    write (a recompile's ``dry_run``) never makes it a read."""
    if not isinstance(body, dict):
        return False
    from .op_schemas import OP_SCHEMAS
    keys = (OP_SCHEMAS.get(op_name) or {}).get("request") or {}
    if any(body.get(k) is True and k in keys for k in _NO_WRITE):
        return True
    if op_name == "ktime":
        # check true and check "full" both plan on the CPU and store nothing
        from .validate import ktime_check_asked
        if ktime_check_asked(body):
            return True
    mode = _NO_WRITE_OF.get(op_name)
    if mode is not None and mode[0] in body and body[mode[0]] == mode[1] \
            and type(body[mode[0]]) is type(mode[1]):
        return True
    predicate = READS.get(op_name)
    try:
        return predicate is not None and bool(predicate(body))
    except Exception:               # noqa: BLE001 — a body the predicate cannot read marks
        return False


def _names(targets: Iterable[str]) -> List[str]:
    """Each kernel and its twin."""
    from ..names import twin_name
    out: List[str] = []
    for t in targets:
        for n in (t, twin_name(t)):
            if n not in out:
                out.append(n)
    return out


#: request keys that name a kernel the op only reads from (another kernel's plan or text it
#: copies, a run its outputs must match, a compare's side 0, the version a reference is pinned
#: to): the op holds that kernel's family but writes nothing of it, so it is not marked. A pin
#: and a comparison stay on the kernel they read as a record, which kernel_delete._outside
#: refuses; a copy keeps no reference to its source (catalog_ops copies its text, build record
#: and plans), so deleting the source changes nothing of it.
_READ_FROM = frozenset({"copy_from", "same_as", "ref"})
_READ_FROM_OF = {"ref_set": frozenset({"version"})}


def _kernels(srv, op_name: str, body, actor) -> List[str]:
    """The kernels this request writes, as its op holds them (op_kernels.kernels_of), without the
    ones it only reads from (:data:`_READ_FROM`)."""
    return _split(srv, op_name, body, actor)[0]


def _split(srv, op_name: str, body, actor) -> Tuple[List[str], List[str]]:
    """``(the kernels this request writes, the ones its op holds that it only reads from)``."""
    from .op_kernels import kernels_of

    def of(b):
        return kernels_of(op_name, b, data_dir=srv.data_dir, workdir=srv.workdir, actor=actor)
    skip = _READ_FROM | _READ_FROM_OF.get(op_name, frozenset())
    if not isinstance(body, dict) or not skip & set(body):
        return of(body), []
    written = of({k: v for k, v in body.items() if k not in skip})
    return written, [k for k in of(body) if k not in written]


def _exists(where, name: str) -> bool:
    """Whether anything of kernel ``name`` is here: its work dir, its artifact or its claim."""
    if os.path.isdir(os.path.join(where.workdir, name)):
        return True
    from .. import items, versions
    try:
        return versions.artifact_claimed(where.data_dir, name) or items.heads.alive(where.data_dir, name)
    except Exception:               # noqa: BLE001 — a name or store the claim table cannot hold
        return False


def _put(where, name: str, mark: str, doc: dict) -> None:
    """Write ``mark`` into ``name``'s work dir unless it is there. Only a work dir that exists gets
    one, never a symlinked one: a kernel with no work dir has no /mcp mark either, so it refuses an
    /mcp delete all the same, and a kernel an op took back leaves no dir behind."""
    d = os.path.join(where.workdir, name)
    if os.path.islink(d) or not os.path.isdir(d):
        return
    path = os.path.join(d, mark)
    if os.path.lexists(path):
        return
    from rsi_core.io import atomic_write_json
    from ..stamps import utc_stamp
    atomic_write_json(path, dict(doc, schema=SCHEMA, at=utc_stamp(time.time())), fsync_dir=True)


def _person(where, names, op_name: str, actor) -> None:
    for n in names:
        if _exists(where, n):
            _put(where, n, PERSON_MARK, {"op": op_name, "actor": actor if isinstance(actor, str) else None})


def keep(request, **state) -> None:
    """Keep the marks' state of one dispatch (``marks``, ``writes``) on its ``request`` for
    :func:`after`. A request object that takes no attribute keeps none, which marks nothing more."""
    for key, value in state.items():
        try:
            setattr(request, key, value)
        except (AttributeError, TypeError):
            pass


def note_person(workdir: str, data_dir: str, targets, op_name: str, actor) -> None:
    """A write that is no request (a draft, a retention override, a watched file's sync): mark
    each existing target and its twin person_touched. Never raises."""
    try:
        from .validate import _sanitize_name
        names = _names(_sanitize_name(t) for t in targets if isinstance(t, str) and t)
        _person(SimpleNamespace(workdir=workdir, data_dir=data_dir), names, op_name, actor)
    except Exception:               # noqa: BLE001 — a mark never fails the write
        pass


def before(srv, op_name: str, body, request) -> Optional[Dict[str, Optional[bool]]]:
    """Past the server gate and before a request waits for its families (dispatch.py's
    _dispatch_in_serve and _dispatch_on_lanes, right before enter_op): mark a person's request on
    the kernels it writes, and note which of them exist -> the note for :func:`after`
    (``{kernel: whether it exists}``, and ``{kernel: None}`` for one the op holds but only reads
    from, which no mark takes), or None for a request that only reads. Never raises; a failure
    notes nothing, so a person's request still marks what its op held."""
    if reads(op_name, body):
        return None
    try:
        actor = getattr(request, "actor", None)
        written, read_from = _split(srv, op_name, body, actor)
        names = _names(written)
        if not getattr(request, "via_mcp", False):
            _person(srv, names, op_name, actor)
        note: Dict[str, Optional[bool]] = {n: None for n in _names(read_from) if n not in names}
        note.update((n, _exists(srv, n)) for n in names)
        return note
    except Exception:               # noqa: BLE001 — a mark never fails the request
        return {}


def after(srv, op_name: str, existed: Optional[Dict[str, Optional[bool]]], request,
          held=()) -> None:
    """Once the op ran, under its family hold (dispatch.py, with the kernels it ``held``) and again
    after the dispatch: a person's request marks what it writes that exists now (one it made too),
    but never one the note says it only reads from; a request over /mcp marks made_via_mcp the
    kernels it made; and the kernels it wrote are marked again (:func:`watching`), now under the
    hold. Never raises."""
    writes = getattr(request, "writes", None)
    if writes is not None:
        writes.finish()
    if existed is None:
        return
    try:
        if not getattr(request, "via_mcp", False):
            only_read = {n for n, was in existed.items() if was is None}
            names = _names([*(n for n, was in existed.items() if was is not None), *held])
            _person(srv, [n for n in names if n not in only_read], op_name,
                    getattr(request, "actor", None))
            return
        for n, was in existed.items():
            if was is False and _exists(srv, n) and \
                    not os.path.lexists(os.path.join(srv.workdir, n, PERSON_MARK)):
                _put(srv, n, MCP_MARK, {"op": op_name})
    except Exception:               # noqa: BLE001
        pass


#: a build's memos in a kernel's work dir, at any depth (a project target's too)
#: the deletes, which take the marks with the kernel: they watch nothing
_DELETES = frozenset({"kernel_delete", "artifact_delete"})
_WORK_CACHE_FILES = frozenset({"build_memo.json", ".deps_digests.json"})
#: an op's scratch dir in its kernel's dir, which the op removes (shard_patches.op_workdir); a
#: kept one (ktime-kept.*) is evidence
_OP_SCRATCH = re.compile(r"(?:ktime|sasstrace)-tmp\.[a-z0-9_]{8}")


def housekeeping(parts) -> bool:
    """Whether a file at ``parts`` (its path under a kernel's work dir, split) is housekeeping,
    which marks nobody: the product cache (``.products/``), a build memo, an op's scratch dir, a
    lock file and the marks. Named exactly: any other file a request writes there is its writer's
    (a frozen plan buffer, an init's samples file, a cross-validation's capture). The writes their
    writers keep out are housekeeping too: a held run's settle and tombstone
    (items.written.housekeeping) and a plan evaluation's own resolved plan and inputs, which the
    evaluator names by its stem and shape and writes unwatched (plan_launch, plan_files._note_new)."""
    from .. import product_cache
    if not parts:
        return True
    name = parts[-1]
    if parts[0] == product_cache.DIRNAME or _OP_SCRATCH.fullmatch(parts[0]):
        return True
    return ((len(parts) == 1 and name in MARKS) or name in _WORK_CACHE_FILES
            or parts[0] == "build_memo_deps" or name.endswith(".lock"))


class _Writes:
    """One request's writes, read where they happen (:func:`watching`): the kernel of each item
    store write (items/written.py) and of each whole file put in place under a kernel's work dir,
    drafts or tutorial priors (rsi_core.io.watching). A person's request marks each such kernel
    person_touched as it writes it; one over /mcp marks made_via_mcp, at its end, each kernel whose
    claim it made and whose work dir was not there when it began (a work dir a person made by hand
    and an agent then built stays nobody's)."""

    def __init__(self, where, mark_as: str, op_name: str, actor):
        self.where, self.mark_as, self.op, self.actor = where, mark_as, op_name, actor
        self.workdir = os.path.realpath(where.workdir)
        self.data_dir = os.path.realpath(where.data_dir)
        self.created: set = set()
        self.pending: set = set()
        self._lock = threading.Lock()       # a helper thread writes too (items.heads.carried)
        self._busy = threading.local()
        self.dirs_before = None
        if mark_as == MCP:
            try:
                self.dirs_before = frozenset(os.listdir(where.workdir))
            except OSError:
                pass                        # unknown: it marks no kernel it made

    def kernel(self, kernel: str, created: bool) -> None:
        from ..items import family
        from ..names import is_reserved_name
        if not family.kernel_ok(kernel) or is_reserved_name(kernel):
            return
        if created:
            with self._lock:
                self.created.add(kernel)
        if self.mark_as == PERSON:
            self._person(kernel)

    def path(self, path: str) -> None:
        kernel = self.owner(path)
        if kernel is not None and self.mark_as == PERSON:
            self._person(kernel)

    def owner(self, path: str) -> Optional[str]:
        """The kernel whose own file ``path`` is, or None: :func:`housekeeping`, the item store
        (whose rows name their kernel) and any other path are no kernel's."""
        from ..items import family
        from ..names import is_reserved_name
        real = os.path.realpath(path)
        for top, nested in ((self.workdir, None), (self.data_dir, ("drafts", "tutorials_prior"))):
            rel = os.path.relpath(real, top)
            parts = rel.split(os.sep)
            if rel.startswith(os.pardir) or not parts[0] or parts[0].startswith("."):
                continue
            if nested is None:
                if len(parts) < 2 or housekeeping(parts[1:]):
                    return None
                name = parts[0]
            elif parts[0] in nested and len(parts) >= 3:
                name = parts[1]
            else:
                continue
            return name if family.kernel_ok(name) and not is_reserved_name(name) else None
        return None

    def _person(self, kernel: str) -> None:
        if getattr(self._busy, "on", False):
            return                          # the mark's own write
        self._busy.on = True
        try:
            if os.path.isdir(os.path.join(self.where.workdir, kernel)):
                _person(self.where, [kernel], self.op, self.actor)
                with self._lock:
                    self.pending.discard(kernel)
            else:
                with self._lock:
                    self.pending.add(kernel)    # its work dir comes later in the request
        except Exception:                   # noqa: BLE001 — a mark never fails the write
            pass
        finally:
            self._busy.on = False

    def finish(self) -> None:
        """The marks left for the end: a kernel written before its work dir was made, and over
        /mcp the kernels made. Under the op's family hold (dispatch.py's :func:`after`, the
        worker's block), and once more as the block ends; a second time changes nothing."""
        with self._lock:
            pending, created = sorted(self.pending), sorted(self.created)
        for kernel in pending:
            self._person(kernel)
        if self.mark_as != MCP or self.dirs_before is None:
            return
        self._busy.on = True
        try:
            for kernel in created:
                if kernel not in self.dirs_before and _exists(self.where, kernel) and \
                        not os.path.lexists(os.path.join(self.where.workdir, kernel, PERSON_MARK)):
                    _put(self.where, kernel, MCP_MARK, {"op": self.op})
        except Exception:                   # noqa: BLE001
            pass
        finally:
            self._busy.on = False


@contextlib.contextmanager
def watching(where, mark_as: Optional[str], op_name: str, actor):
    """Mark what this request writes, where it writes it (:class:`_Writes`), for the length of
    the block: dispatch holds it around every request, a read's too, and an op's worker around
    the op it runs (op_worker.py), since a worker writes in its own process. ``mark_as``:
    :data:`PERSON` or :data:`MCP`; None, or a delete, marks nothing."""
    if mark_as not in (PERSON, MCP) or op_name in _DELETES or where is None \
            or not getattr(where, "workdir", None) or not getattr(where, "data_dir", None):
        yield None
        return
    from rsi_core import io as rio
    from ..items import written
    writes = _Writes(where, mark_as, op_name, actor)
    with written.watching(writes.kernel), rio.watching(writes.path):
        try:
            yield writes
        finally:
            writes.finish()


def read(workdir: str, name: str) -> Dict[str, Optional[dict]]:
    """``{mark: its document, or None when absent}`` for kernel ``name``; an unreadable mark reads
    as present (``{}``), so a damaged person mark still refuses."""
    from ..items.views import read_json_stat
    out: Dict[str, Optional[dict]] = {}
    for mark in MARKS:
        path = os.path.join(workdir, name, mark)
        if not os.path.lexists(path):
            out[mark] = None
            continue
        doc, _st = read_json_stat(path, cap=4096)
        out[mark] = doc if isinstance(doc, dict) else {}
    return out


def agent_made(workdir: str, name: str) -> bool:
    """Whether a request over /mcp made ``name`` and nothing else touched it since."""
    m = read(workdir, name)
    return m[MCP_MARK] is not None and m[PERSON_MARK] is None
