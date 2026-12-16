"""A plan subject and its files: the subject a request names, the plan file in its format, a new
text installed, and its evaluation into ``resolved.json`` and ``inputs.h5`` (docs/LAUNCH_PLAN.md).

Every write of a subject's files happens under its evaluation lock (``eval_lock``): saves and GPU
verbs run in different worker processes, and interleaved evaluations would pair one's
resolved.json with the other's inputs.h5. A toml plan is data evaluated in process; a python plan
runs in a subprocess behind the trust gate, never here.
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
from typing import Dict, Optional, Tuple

from .. import plan_eval, stages
from ..plan_eval import DEFAULT_FORMAT, FORMAT_EXT, FORMATS
from . import plan_infile_layer, providers
from .plan_import import import_plan_context, write_launch_contents
from .plan_names import (_fixes, _prev_path, _project_plan_dir, _project_stem, _read_json,
                         _read_text, _req400, _retire_other, _stem_with_legacy,
                         _unjudged_eval, _writes, broken_refusal, EVAL_LOCK_SUFFIX, EVAL_WANT_SUFFIX,
                         MAIN_PLAN, MAX_SOURCE_BYTES, name_suffix,
                         plan_name_arg, plan_owner, PLAN_NAME_SEP, SHAPE_SEP)
from .plan_subproc import (_collect, _drop, _eval_env, _evaluate_declarative, _kill_group,
                           EVAL_MAX_OUTPUT_CHARS)
from .validate import (_OpConfig, _artifact_subdir, _atomic_output, _ms, _req_name, checked,
                       raise_refusal, Refusal, unknown_keys)

Reply = Tuple[int, dict]

EVAL_TIMEOUT_S = 30.0


# A refused save whose plan files could not be put back: the reply says so (files_restored false)
# rather than claim the old plan is back.
PLAN_FILES_NOT_RESTORED = "plan_files_not_restored"

# Where a Python plan's evaluation stages its files, each in a folder of its own (_make_stage), beside the plan's
# files, as the removed no-retention serve staged them here too (old stores still hold its folders), so a hosted save
# (studio/cloud/persist.py) and a pack (items/__init__.py for a kernel's plans, items/pack.py for a project's) leave
# it out by this name.
STAGE_DIR = ".planstage"


# The keys that name a plan subject; every plan op reads these and its own.
PLAN_SUBJECT_KEYS = frozenset({"name", "function", "project", "target", "plan_name"})


def _eval_timeout_s() -> float:
    """KSCOPE_PLAN_EVAL_TIMEOUT_S, clamped to [5, 600] s; a bad value keeps the default.

    The dsv4 four_layers plan needs ~60 s. The serve still kills the op at min(300 s, --op-timeout).
    """
    raw = os.environ.get("KSCOPE_PLAN_EVAL_TIMEOUT_S")
    if not raw:
        return EVAL_TIMEOUT_S
    try:
        v = float(raw)
    except ValueError:
        print(f"[plan] KSCOPE_PLAN_EVAL_TIMEOUT_S={raw!r} is not a "
              f"number — using {EVAL_TIMEOUT_S:.0f}s", file=sys.stderr,
              flush=True)
        return EVAL_TIMEOUT_S
    return min(600.0, max(5.0, v))


# ---------------------------------------------------------------------------------------------
# The subject


def subject_of(cfg: _OpConfig, body: dict, keys=None, op: str = "plan", symbol_of=None):
    """The plan subject a request names -> ``(subject, None)`` or ``(None, refusal)``.

    ``keys`` is the caller's closed key set (default: the subject keys alone); ``op`` names the
    route in a refusal. ``symbol_of(cfg, name, function) -> (symbol, note)`` spells an artifact's
    function as its built entry; the default reads the built cubin (:func:`_built_symbol`).
    """
    try:
        if not isinstance(body, dict):
            raise Refusal(_req400("the request body must be a JSON object"))
        raise_refusal(unknown_keys(body, keys or PLAN_SUBJECT_KEYS, op))
        function = body.get("function")
        if not isinstance(function, str) or not function.strip() or len(function) > 512:
            raise Refusal(_req400("missing 'function' (the kernel this plan is for)"))
        pname = checked(*plan_name_arg(body.get("plan_name")))
        if body.get("project") is not None:
            return _project_subject(cfg, body, function.strip(), pname, op), None
        return _artifact_subject(cfg, body, function.strip(), pname, op,
                                 symbol_of or _built_symbol), None
    except Refusal as r:
        return None, r.reply


def _persist_refusal(why) -> Refusal:
    return Refusal((200, {"ok": False, "stage": "persist", "error": why}))


def _project_subject(cfg: _OpConfig, body: dict, function: str, pname, op: str) -> dict:
    from .project2_store import _load_project2, _load_pindex, _target_of, artifact_name
    from .project2_launch import _resolve_pindex_entry, _split_fid
    pid = body["project"]
    suffix = name_suffix(pname)
    proj = checked(*_load_project2(cfg, pid))
    tid_hint, function = _split_fid(proj, function, body.get("target"))
    tid = checked(*_target_of(proj, tid_hint))["id"]
    symbol = None
    short = function
    built = (_load_pindex(cfg, pid).get("targets") or {}).get(tid) or {}
    row, _why = _resolve_pindex_entry(built.get("entries") or [], function)
    if row and row.get("symbol"):
        symbol = row["symbol"]
        # the label names the kernel as the project pane does, never by the mangled symbol
        short = row.get("qualified_name") or function
    d, derr = _project_plan_dir(cfg, pid, create=_writes(body, op))
    if derr is not None:
        raise _persist_refusal(derr)
    sub = {"kind": "project", "project": pid, "target": tid,
           "name": artifact_name(pid, tid), "function": symbol or function,
           "symbol": symbol, "dir": d, "stem": _project_stem(d, tid, symbol or function, suffix),
           "short": short, "plan_name": pname or MAIN_PLAN,
           "label": f"{pid} · {tid} · {short}{suffix}"}
    # the target's build holds the blocks of its source: they sit under this plan when a run uses it
    sub.update(project_infile_place(cfg, pid, tid, symbol or function, suffix))
    return sub


def project_infile_place(cfg: _OpConfig, pid: str, tid: str, function: str, suffix: str = "") -> dict:
    """``{infile_dir, infile_stem}``: where a project plan's in-file layer is, the plans directory of the
    target's build (plan_infile_layer.subject_layer)."""
    from .plan_names import plan_stem
    from .project2_store import artifact_name
    # as every plan reader: no symlink along the path, and the directory resolves under the work tree
    d, err = _artifact_subdir(cfg.workdir, artifact_name(pid, tid), "plans", create=False)
    return {"infile_dir": None if err is not None else d, "infile_stem": plan_stem(function) + suffix}


#: the plan ops that may change files under a plan's subject without saving it: a conversion's preview
#: freezes its python plan's buffers into <stem>.data.h5, and an evaluation writes its resolved plan and inputs
_TWIN_REFUSED_OPS = ("plan_convert", "plan_eval")


def _twin_refusal(name: str, kernel: str, body: dict, op: str):
    """``(409, refusal)`` for an op naming reference twin ``name`` that would write under ``kernel``'s plan
    subject, which the twin reads (plan_names.plan_owner), else None: a save, a grant, a conversion even as a
    preview, or an evaluation. Each is the kernel's to make."""
    if op == "plan_trust":
        return 409, {"ok": False, "stage": "request", "code": "part_of_kernel",
                     "error": f"{name!r} is the reference of kernel {kernel!r} and launches with its plans, so "
                              f"a python plan's grant is {kernel!r}'s to give",
                     "hint": f"grant the plan of {kernel}: plan_trust {{name: {kernel!r}, function}}"}
    if _writes(body, op) or op in _TWIN_REFUSED_OPS:
        return 409, {"ok": False, "stage": "request", "code": "part_of_kernel",
                     "error": f"{name!r} is the reference of kernel {kernel!r} and launches with its plans, so "
                              f"its plan is saved, converted and evaluated on {kernel!r}",
                     "hint": f"name {kernel} instead: its reference follows its plan"}
    return None


def _artifact_subject(cfg: _OpConfig, body: dict, function: str, pname, op: str = "plan",
                      symbol_of=None) -> dict:
    raw = body.get("name")
    if isinstance(raw, str) and raw.endswith(".json"):
        # sanitized as is, the artifact's file name would mint a stray '<name>_json/plans' dir
        body = dict(body, name=raw[:-len(".json")])
    name = checked(*_req_name(body))
    if not body.get("name"):
        raise Refusal(_req400("missing 'name' (the artifact) or 'project'"))
    kernel = plan_owner(cfg, name)
    if kernel != name:
        refused = _twin_refusal(name, kernel, body, op)
        if refused is not None:
            raise Refusal(refused)
        # the twin reads its kernel's plan subject: its plans, owned inputs, grants and project plan
        name = kernel
    # a read never makes the plans directory: a second tab's plan read would change the kernel
    # under a delete it confirms (kernel_delete's fingerprint)
    d, derr = _artifact_subdir(cfg.workdir, name, "plans", create=_writes(body, op))
    if derr is not None:
        raise _persist_refusal(derr)
    symbol, note = (symbol_of or _built_symbol)(cfg, name, function)
    suffix = name_suffix(pname)
    fn = symbol or function
    sub = {"kind": "artifact", "name": name, "function": fn,
           "symbol": symbol, "dir": d,
           "stem": _stem_with_legacy(d, "", fn, suffix),
           "plan_name": pname or MAIN_PLAN,
           "label": f"{name} · {fn}{suffix}"}
    if note:
        sub["symbol_note"] = note
    return sub


def _built_symbol(cfg: _OpConfig, name: str, function: str):
    """``(symbol, note)``: ``function`` spelled as the built cubin's entry, or ``(None, None)``.

    Ops run the `_live` twin, which may be built from another revision than the viewer's
    artifact; a one-entry cubin can only mean that entry. Best effort: the dry run refuses.
    """
    from .import_ops import import_symbol
    symbol = import_symbol(cfg, name, function)
    if symbol is not None:
        return symbol, None
    try:
        from .patches import _find_cubin
        from ..entries import display_name, entry_catalog, resolve_symbol
        base = _find_cubin(cfg, name)
        if base is None:
            return None, None
        with open(base, "rb") as bf:
            catalog = entry_catalog(bf.read())
        entry, _why = resolve_symbol(catalog, function)
        if entry is not None:
            return entry["symbol"], None
        if len(catalog) == 1:
            symbol = catalog[0]["symbol"]
            return symbol, (f"function {function!r} is not in the built cubin of "
                            f"{name!r}; the plan is for its only entry "
                            f"{display_name(catalog[0])!r} ({symbol})")
    except Exception:                       # noqa: BLE001 - best effort: the dry run refuses
        return None, None
    return None, None


def project_subject_of(cfg: _OpConfig, sub: dict):
    """The project subject whose target build is this artifact subject, or None."""
    if sub.get("kind") != "artifact":
        return None
    from .project2_store import artifact_project_of
    prov = artifact_project_of(cfg, sub["name"])
    if prov is None:
        return None
    pname = sub.get("plan_name")
    psub, err = subject_of(cfg, {"project": prov[0], "target": prov[1],
                                 "function": sub["function"],
                                 **({"plan_name": pname} if pname
                                    and pname != MAIN_PLAN else {})})
    return None if err is not None else psub


def inherited_subject(cfg: _OpConfig, sub: dict):
    """The project plan subject an artifact without a plan (file or resolved) inherits; read side only.
    An in-file layer is no plan file: it sits under the inherited plan (plan_lookup.locate)."""
    if sub.get("kind") == "artifact" and (
            plan_format_of(sub, with_layer=False) is not None or (os.path.lexists(
                os.path.join(sub["dir"], sub["stem"] + ".resolved.json"))
                and plan_infile_layer.subject_layer(sub) is None)):
        return None
    psub = project_subject_of(cfg, sub)
    return psub if psub is not None and plan_format_of(psub, with_layer=False) is not None else None


#: one request's launch facts by subject, while one_launch_read() holds it, else None
_LAUNCH_READS: contextvars.ContextVar = contextvars.ContextVar("plan_launch_reads", default=None)


@contextlib.contextmanager
def one_launch_read():
    """Within it, subject_launch_facts reads each subject's facts once and answers copies after.

    A plan save reads them to evaluate the plan, then once per comment mode to see whether the
    text is the generated default (plan_ops._generated_placeholders): three reads of about 165 ms
    each on the host for the page's commented default (PERF-TABLE-GB pt7a). The facts come from the
    build and the signature, never from the plan, so one request's reads agree. An artifact built
    from a project target reads twice: the evaluation reads the artifact, the generator its target."""
    reads: dict = {}
    token = _LAUNCH_READS.set(reads)
    try:
        yield
    finally:
        _LAUNCH_READS.reset(token)
        reads.clear()       # a thread that copied this context keeps no answer past the request


def subject_launch_facts(cfg: _OpConfig, sub: dict):
    """Read the subject's signature/default layers without entering a run op."""
    reads = _LAUNCH_READS.get()
    key = (sub["kind"], sub.get("name"), sub.get("project"), sub.get("target"), sub["function"])
    if reads is not None and key in reads:
        return copy.deepcopy(reads[key])
    if sub["kind"] == "project":
        from .project2 import project_plan_facts
        facts, err = project_plan_facts(cfg, sub["project"], sub["target"], sub["function"])
    else:
        from .run import plan_launch_facts
        facts, err = plan_launch_facts(cfg, sub["name"], sub["function"])
    if reads is not None:
        reads[key] = copy.deepcopy((facts, err))
    return facts, err


# ---------------------------------------------------------------------------------------------
# Files and formats


def plan_format_of(sub: dict, with_layer: bool = True) -> Optional[str]:
    """The format of the plan file that exists, or None; with both, the resolved plan's, then toml. A
    main plan with no file but an in-file layer is a TOML plan whose explicit text is empty, unless
    ``with_layer`` is false (docs/PLAN_DEFINES.md §7.2)."""
    base = os.path.join(sub["dir"], sub["stem"])
    have = [f for f in FORMATS if _read_text(base + FORMAT_EXT[f]) is not None]
    if not have:
        main = PLAN_NAME_SEP not in sub["stem"]
        if with_layer and main and plan_infile_layer.subject_layer(sub) is not None:
            return "toml"
        return None
    if len(have) == 1:
        return have[0]
    doc, _why = _read_json(base + ".resolved.json")
    if doc and doc.get("format") in have:
        return doc["format"]
    return have[0]


def plan_paths(sub: dict, fmt: Optional[str] = None) -> Tuple[str, str, str]:
    """``(plan file, resolved.json, inputs.h5)``; ``fmt`` None = the existing file's, else the default."""
    base = os.path.join(sub["dir"], sub["stem"])
    fmt = fmt or plan_format_of(sub) or DEFAULT_FORMAT
    return base + FORMAT_EXT[fmt], base + ".resolved.json", base + ".inputs.h5"


def shape_paths(d: str, stem: str, shape: str) -> Tuple[str, str]:
    """``(resolved.json, inputs.h5)`` of one ``[shapes.<name>]`` point's evaluation."""
    base = os.path.join(d, stem + SHAPE_SEP + shape)
    return base + ".resolved.json", base + ".inputs.h5"


def validate_source(src) -> Optional[Reply]:
    """Why ``src`` cannot be a plan file's text, or None."""
    if not isinstance(src, str):
        return _req400("'source' must be a string (the plan file text)")
    if len(src.encode("utf-8")) > MAX_SOURCE_BYTES:
        return _req400(f"'source' is over {MAX_SOURCE_BYTES} bytes")
    if "\0" in src:
        return _req400("'source' must not contain NUL bytes")
    return None


def write_text(path: str, text: str) -> None:
    parent = os.path.dirname(path) or "."
    if os.path.islink(parent):
        # the nested <tid>/ layer must be a real directory, never a planted symlink
        raise OSError(f"refusing symlinked plan directory {parent}")
    os.makedirs(parent, exist_ok=True)
    with _atomic_output(path) as f:
        f.write(text)


class EvalLockBusy(Exception):
    """Another holder kept a plan's evaluation lock past the wait the caller allowed (``eval_lock``'s ``wait_s``)."""


# how often a bounded wait for the evaluation lock tries it again, in seconds
_LOCK_RETRY_S = 0.1


#: how a plan's lock files are opened: made when missing, never through a symlink, and not inherited by a child
_LOCK_FLAGS = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)


@contextlib.contextmanager
def eval_lock(d: str, stem: str, on_wait=None, wait_s: Optional[float] = None, announce: bool = False):
    """One evaluation of a subject at a time, across processes and serves: flock on ``<stem>.eval.lock``.

    No in-process lock can do this: plan ops and GPU verbs run in different worker processes.
    Yields None, or why the lock is unavailable (the evaluation then runs unserialized and the
    caller says so). ``on_wait`` is called once when another holder makes this wait. ``wait_s``
    bounds that wait (a ktime check's, plan_lookup.CHECK_LOCK_WAIT_S): past it EvalLockBusy is
    raised and nothing is held. None waits as long as the other holder takes.

    ``announce`` (an op that writes or evaluates the plan) holds ``<stem>.eval.want.lock`` shared
    while it waits, so that a ktime check holding the lock gives way to it at the check's next
    checkpoint (:func:`_asked_to_give_way`). A run and a check never announce, because a
    check does not give way to them: a run that waits uses the check's evaluation.
    """
    path = os.path.join(d, stem + EVAL_LOCK_SUFFIX)
    fd = None
    degraded = None
    try:
        parent = os.path.dirname(path) or "."
        if os.path.islink(parent):
            raise OSError(f"refusing symlinked plan directory {parent}")
        os.makedirs(parent, exist_ok=True)
        fd = os.open(path, _LOCK_FLAGS, 0o644)
        import fcntl                  # POSIX only: elsewhere the evaluation runs unserialized
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if on_wait is not None:
                on_wait()
            want = _announce_wait(d, stem) if announce else None
            try:
                with stages.span("plan_eval_lock"):
                    _wait_for_flock(fd, wait_s)
            finally:
                if want is not None:
                    os.close(want)    # the wait is over, so no check need give way to it any more
    except (OSError, ImportError) as e:
        degraded = f"the plan's evaluation lock is unavailable ({e})"
    except EvalLockBusy:
        os.close(fd)
        raise
    try:
        yield degraded
    finally:
        if fd is not None:
            os.close(fd)              # closing the fd releases the flock


def _announce_wait(d: str, stem: str) -> Optional[int]:
    """Hold ``<stem>.eval.want.lock`` shared -> its fd, or None when it cannot be opened or locked, and then
    the op waits unannounced. A check holds it exclusive only for the instant of a probe
    (:func:`_asked_to_give_way`), so the shared lock is taken at once or right after that probe."""
    import fcntl
    fd = None
    try:
        fd = os.open(os.path.join(d, stem + EVAL_WANT_SUFFIX), _LOCK_FLAGS | os.O_NONBLOCK, 0o644)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a regular file")     # a probe reads only a regular file
        fcntl.flock(fd, fcntl.LOCK_SH)
        return fd
    except OSError:
        if fd is not None:
            os.close(fd)
        return None


def _asked_to_give_way(path: str) -> bool:
    """Whether an op waiting for the plan's evaluation lock holds ``path`` (``<stem>.eval.want.lock``)
    shared, which asks the ktime check holding that lock to give way (:func:`eval_lock`'s ``announce``).
    The probe tries the file exclusive without waiting and lets it go at once. A file that is not there,
    cannot be opened or is not a regular file asks nothing, and the open never waits (O_NONBLOCK, so a FIFO
    planted there cannot hold the check, and with it the plan's lock)."""
    import fcntl
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return False
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return False
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    finally:
        os.close(fd)                  # closing the fd lets go of the probe's own hold
    return False


def _wait_for_flock(fd: int, wait_s: Optional[float]) -> None:
    """Take the exclusive flock on ``fd``, waiting at most ``wait_s`` seconds (None: no bound)."""
    import fcntl
    if wait_s is None:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    end = time.monotonic() + wait_s
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            left = end - time.monotonic()
            if left <= 0:
                raise EvalLockBusy(f"waited {wait_s:.1f} s for the plan's evaluation lock, which another op (a save, "
                                   "an evaluation or an edit of the plan) held all that time") from None
            time.sleep(min(_LOCK_RETRY_S, left))


# ---------------------------------------------------------------------------------------------
# Installing a new text: one critical section with its evaluation


_SNAP_SKIP = object()  # neither a file nor a link: the restore leaves it alone


def _snap_entry(p: str):
    if not os.path.lexists(p):
        return None
    if os.path.islink(p):
        return ("link", os.readlink(p))
    if os.path.isfile(p):
        with open(p, "rb") as f:
            return f.read()
    return _SNAP_SKIP


def _plan_snapshot(sub: dict) -> dict:
    """The subject's plan files as they are, for :func:`_plan_restore`.

    The inputs.h5 is kept by a hard link: an evaluation replaces it whole, so the link holds the
    old bytes without a copy.
    """
    base = os.path.join(sub["dir"], sub["stem"])
    paths = ([base + FORMAT_EXT[f] for f in FORMATS]
             + [base + FORMAT_EXT[f] + ".prev" for f in FORMATS]
             + [base + ".resolved.json"])
    snap: dict = {"files": {p: _snap_entry(p) for p in paths},
                  "h5_path": base + ".inputs.h5", "h5": None, "keep": None}
    h5 = snap["h5_path"]
    if os.path.isfile(h5) and not os.path.islink(h5):
        # a fresh name: a .keep a failed restore left behind is the only copy of an older h5
        keep = f"{h5}.keep-{os.getpid()}-{threading.get_ident()}-{time.time_ns()}"
        try:
            os.link(h5, keep)
        except OSError:                 # no hard links here: copy it
            shutil.copyfile(h5, keep)
        snap["h5"], snap["keep"] = ("keep", keep), keep
    else:
        snap["h5"] = _snap_entry(h5)
    return snap


def _put_back(p: str, data) -> None:
    if data is _SNAP_SKIP:
        return
    if data is None:
        # a file the save added: only one that is really not there counts as gone, and any other failure
        # raises, so the restore refuses (plan_files_not_restored) rather than reply the files are back
        with contextlib.suppress(FileNotFoundError):
            os.remove(p)
    elif isinstance(data, tuple) and data[0] == "keep":
        # a no-op when the evaluation left the h5 alone; the caller drops the link either way
        os.replace(data[1], p)
    elif isinstance(data, tuple):
        tmp = f"{p}.relink-{os.getpid()}-{threading.get_ident()}"
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        os.symlink(data[1], tmp)
        os.replace(tmp, p)
    else:
        with _atomic_output(p, "wb") as f:
            f.write(data)


def _plan_restore(sub: dict, snap: dict) -> None:
    """Put the plan files back as snapshotted.

    The resolved plan goes back last: a launch takes a resolved plan that matches its plan file
    without the evaluation lock, so it must never see the old pair beside the refused h5.
    """
    rj = os.path.join(sub["dir"], sub["stem"]) + ".resolved.json"
    _put_back(snap["h5_path"], snap["h5"])
    for p, data in snap["files"].items():
        if p != rj:
            _put_back(p, data)
    _put_back(rj, snap["files"].get(rj))
    snap["files_back"] = True


def _install_plan(sub: dict, fmt: str, text: str):
    """Make ``text`` the plan file -> ``(error_reply or None, moved .prev path)``.

    The other format is retired first, so a failure there leaves both files as they were.
    """
    try:
        moved = _retire_other(sub, fmt)
    except OSError as e:
        other = [f for f in FORMATS if f != fmt][0]
        return (500, {"ok": False, "stage": "persist",
                      "error": f"cannot move the {other} plan file aside to "
                               f"{os.path.basename(_prev_path(sub, other))}: "
                               f"{e} — the save was refused"}), None
    py, _rj, _h5 = plan_paths(sub, fmt)
    try:
        write_text(py, text)
    except OSError as e:
        return (500, {"ok": False, "stage": "persist",
                      "error": f"cannot write the plan file: {e}"
                               + (f" (the {moved} file was already moved aside)"
                                  if moved else "")}), moved
    return None, moved


def install_and_evaluate(cfg: _OpConfig, sub: dict, fmt: str, text: str,
                         *, keep_broken: bool = True, lock_held: bool = False):
    """Install and evaluate as one critical section under the subject's evaluation lock.

    -> ``(error_reply, moved, eval_result)``. Every op that writes a plan file comes through here:
    a write outside the lock could install plan B while a GPU verb evaluates plan A, and the verb
    would dispatch A's launch with B on disk. ``keep_broken=False`` puts every file back
    when the text does not evaluate. A python plan this caller may never evaluate is refused before
    anything is written; one that only awaits a grant lands. ``lock_held`` says the caller already
    holds this subject's lock (plan update's read, merge and save), so it is not taken again.
    """
    if fmt == "python":
        refused = _python_save_refusal(cfg)
        if refused is not None:
            return refused, None, None
    with contextlib.nullcontext() if lock_held else eval_lock(sub["dir"], sub["stem"], announce=True):
        snap = None if keep_broken else _plan_snapshot(sub)

        def restore(moved):
            try:
                _plan_restore(sub, snap)
            except BaseException as e:
                back = bool(snap.get("files_back"))
                if not back:
                    snap["keep"] = None         # the old h5's only copy stays on disk
                if not isinstance(e, Exception):
                    raise
                why = ("the plan's files were put back, but the restore could not finish"
                       if back else "the plan's files could not all be put back")
                after = ("The plan's files are as they were before it" if back else
                         "Some of the plan's files may still hold what the refused save wrote")
                raise Refusal((500, {"ok": False, "stage": "persist", "code": PLAN_FILES_NOT_RESTORED,
                                     "files_restored": back,
                                     "error": (f"the save was refused, and {why} ({type(e).__name__}: {e}). "
                                               f"{after}"),
                                     "hint": "try again" if back else
                                             "save the plan again to put its files in order"})) from e
        try:
            # An imported kernel's generated plans name its launches' captured contents, which only
            # a save writes (plan_import.write_launch_contents). Each file it adds joins the
            # snapshot as absent, so a refused save takes it back with the plan's other files.
            refused, added = write_launch_contents(cfg, sub)
            if snap is not None:
                snap["files"].update(dict.fromkeys(added))
            if refused is not None:
                for p in added:
                    _put_back(p, None)
                return refused, None, None
            try:
                err, moved = _install_plan(sub, fmt, text)
            except BaseException:
                # an unexpected error with the new text on disk
                if snap is not None:
                    other = [f for f in FORMATS if f != fmt][0]
                    restore(_prev_path(sub, other))
                raise
            if err:
                if snap is None or not moved:       # else the restore below takes them back
                    for p in added:
                        _put_back(p, None)
                if snap is not None and moved:
                    restore(moved)
                    err = (err[0], dict(err[1], error=err[1]["error"].replace(
                        f" (the {moved} file was already moved aside)",
                        " (the other format's file was put back)")))
                    moved = None
                return err, moved, None
            try:
                ev = evaluate_subject_locked(cfg, sub, fmt)
            except BaseException:
                if snap is not None:
                    restore(moved)
                raise
            if snap is not None and not ev.get("ok") and not _unjudged_eval(ev):
                restore(moved)
                return broken_refusal(ev), None, ev
            _note_saved(cfg, sub, fmt, text, ev)
            return None, moved, ev
        finally:
            if snap is not None and snap["keep"] is not None:
                _drop(snap["keep"])       # the link, never the plan's h5


def _note_saved(cfg, sub: dict, fmt: str, text: str, ev) -> None:
    """Record the save for the working state it was made for (serve/plan_versions.py); a
    failure only warns, since the plan itself is saved."""
    if cfg is None:
        return
    from . import plan_versions
    try:
        resolved = None
        if isinstance(ev, dict) and ev.get("ok"):
            with open(plan_paths(sub, fmt)[1]) as f:
                resolved = json.load(f)
        plan_versions.note_saved(cfg, sub, fmt, text, resolved)
    except (OSError, ValueError) as e:
        if isinstance(ev, dict):
            ev.setdefault("warnings", []).append(
                f"which state this plan was saved for was not recorded ({type(e).__name__}), "
                "so Work from here cannot bring it back")


def _python_save_refusal(cfg: _OpConfig):
    """``(403, refusal)`` when the trust gate refuses this caller whatever a grant says, else None."""
    refusal = providers.principal_refusal(cfg, what="the python plan")
    if refusal is None:
        return None
    return 403, {"ok": False, "stage": "trust", "code": "plan_trust",
                 "saved": False,
                 "error": (refusal.get("error") or "refused")
                 + " — the plan was not saved; the existing plan is "
                   "untouched",
                 "fixes": _fixes("trust")[:2]}


# ---------------------------------------------------------------------------------------------
# Evaluation


def evaluate(cfg: _OpConfig, sub: dict, params: list,
             fmt: Optional[str] = None, shape: Optional[str] = None, *,
             keep_on_failure: bool = False, deadline: Optional[float] = None) -> dict:
    """Evaluate the plan into its own resolved plan and inputs file. A failed evaluation removes the resolved plan,
    so no launch takes it, unless ``keep_on_failure`` (a ktime check's, TOML only, with its ``deadline``):
    :func:`_evaluate_declarative_kept`."""
    if fmt is None:
        fmt = plan_format_of(sub)
    if fmt is None:
        return {"ok": False, "stage": "request", "error": f"no plan file for {sub['label']}"}
    if keep_on_failure and fmt != "toml":
        raise ValueError("only a TOML evaluation keeps the last one when it fails: a ktime check runs no python plan")
    py, rj, h5 = plan_paths(sub, fmt)
    if shape is not None:
        rj, h5 = shape_paths(sub["dir"], sub["stem"], shape)
    plan_src = _read_text(py)
    infile = plan_infile_layer.subject_layer(sub)
    if plan_src is None and not (fmt == "toml" and infile is not None):
        return {"ok": False, "stage": "request", "error": f"no {fmt} plan file for {sub['label']}"}
    job = _eval_job(cfg, sub, py, fmt, params, rj, h5, shape, infile)
    t0 = time.monotonic()
    if fmt == "toml" and keep_on_failure:
        return _evaluate_declarative_kept(sub, job, t0, deadline)
    if fmt == "toml":
        return _evaluate_declarative(job, rj, t0)
    return _evaluate_python(cfg, sub, job, plan_src, rj, t0)


def _stage_job(job: dict, stem: str) -> Tuple[str, dict]:
    """``(stage, staged job)``: a new stage folder for one evaluation of the plan ``stem`` (:func:`_make_stage`), and
    the job with its resolved plan and inputs file named inside it under their own names. The evaluator still names
    the inputs file in the resolved plan, and in its own-inputs rule, by the published name (``published_h5`` and
    ``h5_rel``, which _eval_job set). OSError when the folder cannot be made."""
    rj, h5 = job["out_json"], job.get("out_h5")
    stage = _make_stage(os.path.dirname(rj), stem)
    return stage, dict(job, out_json=os.path.join(stage, os.path.basename(rj)),
                       out_h5=os.path.join(stage, os.path.basename(h5)) if h5 else None)


def _evaluate_declarative_kept(sub: dict, job: dict, t0: float, deadline: Optional[float] = None) -> dict:
    """A TOML evaluation that leaves the last evaluation's resolved plan and inputs file as they were unless it
    succeeds by ``deadline`` (a ktime check's): it writes into a stage of its own (:func:`_stage_job`), and only a
    success that ended by the deadline is published, the inputs file first and the resolved plan second
    (:func:`_publish_stage`), which removes the resolved plan when it cannot follow the new inputs file. Only a
    kill or crash between those two renames, or an error that also stops that removal, leaves a new inputs file
    beside the old resolved plan, which is stale, so no evaluating request takes it. The publish follows the
    deadline re-check directly, at most 60 s after the check's plan lookup began.

    The check gives way to an op that waits for the plan's lock to write or evaluate it: it asks at each
    checkpoint of the evaluation and once more before the publish (:func:`_asked_to_give_way`), and when asked it
    stops as the stage ``yield`` and drops its stage, as a stopped evaluation does."""
    rj, h5 = job["out_json"], job["out_h5"]
    try:
        stage, staged = _stage_job(job, sub["stem"])
    except OSError as e:
        return {"ok": False, "stage": "write", "error": f"the evaluation's files cannot be staged: {e.strerror}",
                "elapsed_ms": _ms(t0)}
    stage_rj, stage_h5 = staged["out_json"], staged["out_h5"]
    want = os.path.join(sub["dir"], sub["stem"] + EVAL_WANT_SUFFIX)
    out = None
    try:
        with plan_eval.evaluation_gives_way(lambda: _asked_to_give_way(want)):
            out = _evaluate_declarative(staged, stage_rj, t0, deadline)
        if out.get("ok") and deadline is not None and time.monotonic() > deadline:
            # its last step ran past the deadline: what it made is dropped, as a stopped evaluation's is
            out = {"ok": False, "stage": "deadline",
                   "error": f"it ended {time.monotonic() - deadline:.1f} s past its deadline", "elapsed_ms": _ms(t0)}
        elif out.get("ok") and _asked_to_give_way(want):
            out = {"ok": False, "stage": "yield",
                   "error": "it gave way before its publish to another op that waits for the plan's evaluation lock",
                   "elapsed_ms": _ms(t0)}
    finally:
        if out is None or not out.get("ok"):
            _drop_stage(stage)
    for key in ("error", "tb"):
        if isinstance(out.get(key), str):
            out[key] = _unstaged(out[key], stage, os.path.dirname(rj))
    if not out.get("ok"):
        return out
    failed, _version, placed = _publish_stage(stage, stage_rj, rj, stage_h5, h5, resolved=True, drop_unpaired=True)
    if failed is not None or not placed:
        return {"ok": False, "stage": "write", "error": failed or "the evaluation's resolved plan was not staged",
                "elapsed_ms": _ms(t0)}
    return out


def _eval_job(cfg: _OpConfig, sub: dict, py: str, fmt: str, params: list, rj: str, h5: str,
              shape: Optional[str], infile: Optional[dict] = None) -> dict:
    """What the evaluator is told, as it reads it (lineinfo_split.plan_eval). ``h5`` is
    where the evaluation writes the inputs file, which the evaluator's own-inputs rule compares a binding
    with (``published_h5``, plan_resolve._reaches_own_inputs). ``plan_dir`` is that file's directory, where
    the launch reads a bare name from (plan_lookup.locate's ``pdir``, launch/wire.py:_plan_h5_path): a
    project plan's files live in ``<tid>/`` under ``sub["dir"]``. ``infile`` is the kernel's in-file layer
    (serve/plan_infile_layer.py), which the evaluator merges under the plan file's state."""
    from . import plan_header
    from .h5_ops import _allowed_roots
    from ..sasspatch import _MAX_BUF_ELEMS, _MAX_GEN_BUF_BYTES
    job = {"plan_path": py, "format": fmt, "params": params,
           "out_json": rj, "out_h5": h5,
           "h5_rel": os.path.basename(h5),
           "gen_buf_max_bytes": int(_MAX_GEN_BUF_BYTES),
           # run(inputs) may read an h5-bound input: the H5 explorer's roots, confined in the child
           "h5_roots": [os.path.realpath(r) for r in _allowed_roots(cfg)],
           "h5_max_elems": int(_MAX_BUF_ELEMS),
           "published_h5": h5,
           "plan_dir": os.path.dirname(h5),
           "header_dirs": plan_header.eval_header_dirs(cfg, sub["dir"])}
    if shape is not None:
        job["shape"] = shape
        job["check_shapes"] = False
    if infile is not None:
        job["infile"] = dict(infile)
    ictx = import_plan_context(cfg, sub)
    if ictx is not None:
        job["import_launch"] = ictx
    return job


def _evaluate_python(cfg: _OpConfig, sub: dict, job: dict, plan_src: str, rj: str,
                     t0: float) -> dict:
    """The plan's python (and its header) in a host subprocess, only for a principal whose trust
    allows it; a refusal keeps any existing resolution.

    No preexec_fn on the Popen, and this is load-bearing: it makes CPython run the at-fork hooks
    in the child, and sass-isa's resident-client hook then waits forever on a pipe lock another
    thread held at fork. The evaluator applies its own resource limits (plan_eval._apply_limits)
    before any user code runs.
    """
    material = None
    if getattr(cfg, "trust_local_python", None) == "ask":
        # One hash for both the grant check and the child's verification: two reads could disagree
        # under a concurrent write, and the child must run exactly what was granted.
        material = providers.plan_trust_material(plan_src, job["header_dirs"])
    refusal = providers.require_local_python(
        cfg, what="the python plan", plan_dir=sub["dir"], stem=sub["stem"],
        plan_src=plan_src, header_dirs=job["header_dirs"],
        material=material)
    if refusal is not None:
        return refusal
    if material is not None:
        job["trust"] = material
    proc = None
    # the kernel's whole work dir, since an init may write outside the plan dir
    root = os.path.dirname(sub["dir"]) if os.path.basename(sub["dir"]) == "plans" else sub["dir"]
    before = _listing(root)
    # The child writes its resolved plan and inputs file, under their own names, into a private folder this serve
    # makes for this evaluation alone (_make_stage), and this serve puts them in place once the child and its process
    # group are gone (_publish_stage): the inputs file first and the resolved plan second, as the child did, so a
    # launch, which takes a resolved plan without the evaluation lock, never sees a new resolved plan beside an old
    # inputs file, and the version of the inputs file the note binds is the one this serve published itself, with no
    # word from the child, whose process the plan's own code shares.
    rj_out, h5 = job["out_json"], job.get("out_h5")
    try:
        stage, child_job = _stage_job(job, sub["stem"])
    except OSError as e:
        _drop(rj)
        return {"ok": False, "stage": "write", "error": f"the evaluation's files cannot be staged: {e.strerror}",
                "elapsed_ms": _ms(t0)}
    stage_rj, stage_h5 = child_job["out_json"], child_job["out_h5"]
    failed = published = None
    timed_out = False
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "lineinfo_split.plan_eval"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
            cwd=sub["dir"], env=_eval_env(),
            start_new_session=True)
        r_out, r_err = _collect(proc, json.dumps(child_job), _eval_timeout_s())
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(proc)
        _drop(rj)
        return {"ok": False, "stage": "timeout",
                "error": f"the plan did not finish in {_eval_timeout_s():.0f} s "
                         "(init_once()/run() must be quick host work)",
                "elapsed_ms": _ms(t0)}
    except OSError as e:
        return {"ok": False, "stage": "spawn",
                "error": f"cannot start the plan evaluator: {e}",
                "elapsed_ms": _ms(t0)}
    finally:
        # a plan that spawned something detached does not outlive its eval
        _kill_group(proc, only_if_running=True)
        # what the child staged stands where it would have stood had the child renamed it there itself; a timed-out
        # evaluation's resolved plan is dropped, as is one its child had put in place itself
        failed, published, rj_placed = _publish_stage(stage, stage_rj, rj_out, stage_h5, h5, resolved=not timed_out)
        _note_new(root, before, own=(rj, h5, stage_rj, stage_h5))
    if failed is not None:
        _drop(rj)
        return {"ok": False, "stage": "write", "error": failed, "elapsed_ms": _ms(t0)}
    published_dir = os.path.dirname(rj_out)
    out = _python_result(_unstaged(r_out, stage, published_dir), _unstaged(r_err, stage, published_dir), rc, rj, t0)
    if out.get("ok") and not rj_placed:
        # the child said it resolved, but no resolved plan of its own is in place beside the inputs file it staged
        _drop(rj)
        return {"ok": False, "stage": "write", "error": "the evaluation's resolved plan was not staged",
                "elapsed_ms": _ms(t0)}
    if out.get("ok"):
        _note_own_evaluation(rj, h5, out.get("resolved"), published)
    return out


def _make_stage(d: str, stem: str) -> str:
    """A new private folder (mode 0700) where one evaluation of the plan ``stem`` stages its files:
    ``<d>/.planstage/<16 hex of the stem>-<12 random hex>``, ``d`` being the folder of the plan's files, so the stage
    is on their file system. Hosted saves and packs leave ``.planstage`` out
    (:data:`STAGE_DIR`), which is made when missing but never followed as a symlink. The folder's own name has a
    fixed length, so no staged file has a longer name than it has where it is published, and no other evaluation,
    nor a program an earlier one left running, knows it. The caller holds the plan's evaluation lock, so another
    folder of this stem's there is one an earlier evaluation left (its serve was killed, say), and it goes first
    (:func:`_remove_stage`); no other entry is touched. Both go through a descriptor of ``.planstage``, so a symlink
    put there meanwhile is never followed."""
    top = os.path.join(d, STAGE_DIR)
    with contextlib.suppress(FileExistsError):
        os.mkdir(top)                       # as any folder beside the plan: a group may share it
    top_fd = _open_dir(top)
    try:
        prefix = hashlib.sha256(os.fsencode(stem)).hexdigest()[:16] + "-"
        leftover = re.compile(re.escape(prefix) + "[0-9a-f]{12}")
        with contextlib.suppress(OSError):
            for name in os.listdir(top_fd):
                if leftover.fullmatch(name):
                    _remove_stage(top_fd, name)
        name = prefix + os.urandom(6).hex()
        os.mkdir(name, 0o700, dir_fd=top_fd)
    finally:
        os.close(top_fd)
    return os.path.join(top, name)


def _open_dir(path: str) -> int:
    """A descriptor of the real folder at ``path``, opened without blocking; a symlink there (ENOTDIR on Linux) or
    anything that is no folder (a FIFO included) raises."""
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)


def _remove_stage(top_fd: int, name: str) -> None:
    """Remove the stage folder ``name`` in the ``.planstage`` open at ``top_fd`` when it is a real folder that holds
    only regular files and symlinks, which are unlinked first. Every step goes through a descriptor, so nothing is
    followed, at that name or above it, and nothing is removed recursively: a symlink or anything else that is no
    folder at that name, a folder holding anything else, and a removal that fails all leave the folder there."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                     dir_fd=top_fd)
    except OSError:
        return
    try:
        with os.scandir(fd) as entries:
            names = [(e.name, e.is_symlink() or e.is_file(follow_symlinks=False)) for e in entries]
        if all(plain for _name, plain in names):
            for entry, _plain in names:
                os.unlink(entry, dir_fd=fd)
            os.rmdir(name, dir_fd=top_fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _publish_stage(stage: str, stage_rj: str, rj: str, stage_h5: Optional[str], h5: Optional[str], *,
                   resolved: bool, drop_unpaired: bool = False):
    """Put in place what the child staged in the folder ``stage``, then remove the folder (:func:`_remove_stage`), and
    return ``(error, version, resolved_placed)``. The inputs file goes first, then, when ``resolved``, the resolved
    plan, but only when the inputs file was put in place or the resolved plan names none, so a new resolved plan
    never stands beside an old inputs file. ``error`` is None when all that was staged is in place (nothing staged is
    no error), else why not; then the resolved plan stays out. ``version`` is the inputs file's that this serve
    published, or None, and ``resolved_placed`` whether the resolved plan was put in place. With ``drop_unpaired``
    (a ktime check's) a resolved plan that does not follow the inputs file put in place is removed, the last one or
    a new one that a failed check after its rename left, so the new inputs file never stands beside a resolved plan
    of another evaluation, as a run's failed evaluation removes its resolved plan."""
    try:
        error, placed, version = _put_in_place(stage_h5, h5, "inputs file") if h5 else (None, False, None)
        resolved_placed = False
        if error is None and resolved:
            error, resolved_placed, _ = _put_in_place(stage_rj, rj, "resolved plan", only_without_inputs=not placed)
        if drop_unpaired and placed and not resolved_placed:
            _drop(rj)
        return error, version, resolved_placed
    finally:
        _drop_stage(stage)


def _drop_stage(stage: str) -> None:
    """Remove the stage folder ``stage`` and what is left in it (:func:`_remove_stage`); a failure leaves it to the
    next evaluation of its plan (:func:`_make_stage`)."""
    with contextlib.suppress(OSError):
        top_fd = _open_dir(os.path.dirname(stage))
        try:
            _remove_stage(top_fd, os.path.basename(stage))
        finally:
            os.close(top_fd)


def _put_in_place(staged: str, path: str, what: str, *, only_without_inputs: bool = False):
    """Rename the file the child staged at ``staged`` over ``path`` and return ``(error, placed, version)``. The file
    is opened without following a symlink or blocking on a FIFO and held across the rename, and only a regular file
    that is still the one at ``path`` after the rename counts as put in place (a program the plan started may swap
    the name meanwhile). ``version`` is its :func:`_file_identity` read from that descriptor when its device, inode,
    size and mtime did not change across the rename, else None, which records no maker. With
    ``only_without_inputs`` the file is a resolved plan, put in place only when its ``h5`` names no inputs file.
    Nothing staged is no error; on an error the staged file is removed, and the reply's words (``what`` and the
    system's reason) name no path."""
    try:
        fd = os.open(staged, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return None, False, None
    except OSError as e:
        _drop(staged)
        return f"the evaluation's {what} could not be opened: {e.strerror}", False, None
    try:
        held = os.fstat(fd)
        if not stat.S_ISREG(held.st_mode):
            error = f"the evaluation's {what} is not a regular file"
        elif only_without_inputs and _names_inputs(fd):
            error = f"the evaluation's {what} names an inputs file the evaluation did not write"
        else:
            os.replace(staged, path)
            from ..statkey import inode_key
            after, at_name = os.fstat(fd), os.lstat(path)
            if inode_key(at_name) != inode_key(held):
                return f"the evaluation's {what} changed while it was put in place", False, None
            same = _file_identity(after)[:4] == _file_identity(held)[:4]
            return None, True, (_file_identity(after) if same else None)
    except OSError as e:
        error = f"the evaluation's {what} could not be put in place: {e.strerror}"
    finally:
        os.close(fd)
    _drop(staged)
    return error, False, None


def _names_inputs(fd: int) -> bool:
    """Whether the resolved plan open at ``fd`` may name an inputs file: its ``h5`` is not null, or it is no JSON
    object."""
    with open(fd, "rb", closefd=False) as f:
        try:
            resolved = json.loads(f.read())
        except (ValueError, RecursionError):
            return True
    return not isinstance(resolved, dict) or resolved.get("h5") is not None


def _unstaged(text: str, stage: str, published_dir: str) -> str:
    """The child's output ``text`` with the stage folder's path put back to the folder ``published_dir`` its files
    are published in, as written, as an error shows a file name (its repr), and each of those as JSON writes it: the
    child's errors and traceback name the paths it wrote, and no reply names a stage. A path is put back only where
    no letter, digit, ``_``, ``.`` or ``-`` follows it, so a longer name that starts with it is left as it is."""
    forms = [(stage, published_dir), (repr(stage)[1:-1], repr(published_dir)[1:-1])]
    put_back = dict(forms + [(json.dumps(s)[1:-1], json.dumps(p)[1:-1]) for s, p in forms])
    any_form = "|".join(re.escape(s) for s in sorted(put_back, key=len, reverse=True))
    return re.sub(rf"(?:{any_form})(?![\w.-])", lambda m: put_back[m.group()], text or "")


#: what this process's own last successful evaluation of a Python plan wrote, by the resolved plan's path as given and
#: as the file system resolves it: the resolved plan, and which version of the inputs file beside it
#: (:func:`_file_identity`), as this serve put it in place itself (:func:`_put_in_place`). A conversion records the
#: maker of its saved data only from exactly those (:func:`_own_inputs`). It lives in memory, so it is empty after a
#: restart and in another worker, and a resolved plan or an inputs file that older code wrote, a person restored, or a
#: refused save put back (making the snapshot's hard link moves the inputs file's ctime, and so does removing the link
#: or renaming it back over a file the refused evaluation wrote) matches no entry and records no maker until the plan
#: is evaluated again.
_OWN_EVALUATIONS: Dict[Tuple[str, str], Tuple[dict, tuple]] = {}


def _file_identity(st: os.stat_result) -> tuple:
    """Which version of a file ``st`` describes: a write to the file moves its ctime, which no caller can set, and a
    file put in its place is another inode."""
    from ..statkey import from_stat
    return from_stat(st)


def _own_key(rj: str) -> Tuple[str, str]:
    return os.path.abspath(rj), os.path.realpath(rj)


def _note_own_evaluation(rj: str, h5: Optional[str], resolved, published: Optional[tuple]) -> None:
    """Note what this evaluation wrote, only when ``rj`` parses to exactly the resolved plan the evaluator returned
    and the inputs file at ``h5`` is still the version this serve ``published`` (:func:`_put_in_place`), so a file
    another writer put there since is not taken for the evaluation's; on any doubt the plan keeps no entry, which
    records no maker."""
    key = _own_key(rj)
    _OWN_EVALUATIONS.pop(key, None)
    try:
        with open(rj, "rb") as f:
            written = json.loads(f.read())
        inputs = _file_identity(os.stat(h5)) if h5 else None
    except (OSError, ValueError):
        return
    if isinstance(resolved, dict) and written == resolved and inputs is not None and inputs == published:
        _OWN_EVALUATIONS[key] = (written, inputs)


def _own_inputs(rj: str, resolved: dict) -> Optional[tuple]:
    """The version of the inputs file that this process's own last evaluation of the plan wrote, when ``resolved``,
    the resolved plan a conversion has just read at ``rj``, is exactly the one it wrote (:data:`_OWN_EVALUATIONS`);
    else None. The conversion compares it with the version whose bytes it froze."""
    noted = _OWN_EVALUATIONS.get(_own_key(rj))
    return noted[1] if noted is not None and noted[0] == resolved else None


def _listing(d: str) -> dict:
    """``{path: statkey.from_stat}`` of each file under ``d`` but its product cache."""
    from .. import product_cache
    from ..statkey import from_stat
    out = {}
    for top, dirs, files in os.walk(d):
        if top == d:
            dirs[:] = [x for x in dirs if x != product_cache.DIRNAME]
        for f in files:
            p = os.path.join(top, f)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            out[p] = from_stat(st)
    return out


def _note_new(d: str, before: dict, own=()) -> None:
    """Tell the request's watch of each file the evaluator's child made or changed under the
    kernel's work dir ``d`` (an init_once() may write a file its bindings name), but the
    evaluation's ``own`` products (its stem's or shape's resolved.json and inputs.h5), which are
    housekeeping: a child's writes reach no watcher otherwise (serve/kernel_marks.py)."""
    from rsi_core.io import note_written, watchers
    if not watchers():
        return
    own = {os.path.realpath(p) for p in own if p}
    for p, key in _listing(d).items():
        if before.get(p) != key and os.path.realpath(p) not in own:
            note_written(p)


def _python_result(r_out: str, r_err: str, rc, rj: str, t0: float) -> dict:
    """The evaluator's last stdout line as its result; anything else is an evaluation failure."""
    r_out = (r_out or "")[-EVAL_MAX_OUTPUT_CHARS:]
    r_err = (r_err or "")[-EVAL_MAX_OUTPUT_CHARS:]
    try:
        out = json.loads(r_out.strip().splitlines()[-1]) if r_out.strip() else None
    except ValueError:
        out = None
    if not isinstance(out, dict):
        _drop(rj)
        return {"ok": False, "stage": "eval",
                "error": "the plan evaluator returned no result "
                         f"(exit {rc})",
                "stderr": r_err[-4000:], "elapsed_ms": _ms(t0)}
    if r_err.strip() and not out.get("ok"):
        out.setdefault("stderr", r_err[-4000:])
    if not out.get("ok"):
        _drop(rj)
    out["elapsed_ms"] = _ms(t0)
    return out


def evaluate_subject(cfg: _OpConfig, sub: dict, fmt: Optional[str] = None) -> dict:
    with eval_lock(sub["dir"], sub["stem"], announce=True):
        return evaluate_subject_locked(cfg, sub, fmt)


def evaluate_subject_locked(cfg: _OpConfig, sub: dict,
                            fmt: Optional[str] = None,
                            shape: Optional[str] = None, *,
                            keep_on_failure: bool = False, deadline: Optional[float] = None) -> dict:
    """The subject's signature, then the evaluation; the caller holds the eval lock. A failure
    removes the resolved plan unless ``keep_on_failure`` (a ktime check's, with its ``deadline``:
    :func:`evaluate`)."""
    facts, refusal = subject_launch_facts(cfg, sub)
    if refusal is not None:
        _py_, rj, _h5 = plan_paths(sub)
        if shape is not None:
            rj = shape_paths(sub["dir"], sub["stem"], shape)[0]
        if not keep_on_failure:
            with contextlib.suppress(OSError):
                os.remove(rj)           # no resolution outlives a refused signature
        p = refusal[1]
        return {"ok": False, "stage": "subject",
                "error": "the kernel's signature is not available: "
                         + str(p.get("error")),
                "code": p.get("code")}
    params = [dict(p, param=i) for i, p in enumerate(facts["params"])]
    return evaluate(cfg, sub, params, fmt, shape=shape, keep_on_failure=keep_on_failure, deadline=deadline)
