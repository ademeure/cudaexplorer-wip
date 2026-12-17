"""/api/h5_* ops: hermetic, read-only wrappers over :mod:`lineinfo_split.h5x`
(which documents every reply shape), so they stay on a ``--no-allow-run`` server.

Every posted path must realpath-resolve under the data dir, the workdir or a
``KSCOPE_H5_ROOTS`` root, checked before any existence disclosure; a refusal
names the variable, which comes from the worker's environment snapshot (changing
it needs a restart). There is no fd-pinned copy: the ops only read, so a swap
after the check can at worst redirect a read within the same roots. Failures are
400 for a bad request or h5x refusal, 404 for a missing file or dataset.

An op that reads only local .h5 files runs in the serve, beside every other read, with no lane
(serve/op_reads.py:as_read), so one person's slow read never delays another's. None pages a buffer
home itself: a run file that still waits for its full buffers is the background fetch's
(serve/h5_fetch.py:full), which the serve starts right after each run.

A stored run's .h5 is a payload item (items/run_payloads.py). Listings and replies name it by its
reference (``items/payload/<id>/<file>``, rooted at the data dir), which stays valid when an
upgrade republishes the file, and every read opens the item's live publication
(launch/roots.py:item_file), so an expired or removed run's file is ``item_gone``.
"""
from __future__ import annotations

import os
import re
import stat
import time
from typing import Optional, Tuple


from .validate import _OpConfig, _exc_payload, _ms, refuse
from .. import h5x, items
# The root confinement is the launch package's: a plan's h5 inputs resolve under the same
# roots with no serve (plan_file).
from ..launch.roots import (  # noqa: F401
    h5_lifetime_of, under_root, allowed_roots as _allowed_roots, confined as _root_confined, item_file, item_ref)


def _live(cfg: _OpConfig, rp: str) -> str:
    """``rp`` read again through its item: a publication's own path (which an upgrade may have
    replaced since) -> its item's live publication; any other path as it is. Raises
    ``items.ItemError`` (``item_gone``) for an item that is gone."""
    ref = item_ref(cfg, rp)
    return rp if ref is None else items.resolve(cfg.data_dir, ref)


def _shown(cfg: _OpConfig, rp: str) -> str:
    """The path a reply names: an item's file by its reference, absolute under the data dir as a
    listing roots it, so the page and an agent hold a path no upgrade invalidates; any other file
    by its own path."""
    ref = item_ref(cfg, rp)
    return rp if ref is None else os.path.join(os.path.realpath(cfg.data_dir), ref)


def _gone(cfg: _OpConfig, field: str, e: Exception, compared: bool = False) -> Tuple[int, dict]:
    """A file that went between the path check and the read, said as launch/roots.py:item_file says
    one gone before it (every caller reads an .h5), and, for a file a comparison reads, as
    :func:`_confined` says it."""
    code = getattr(e, "code", "item_gone")
    gone = code == "item_gone"
    return 404, {"ok": False, "stage": "request", "code": code, "error": f"'{field}': {e}",
                 **({"hint": h5_lifetime_of(cfg.data_dir)} if gone else {}),
                 **({"kept": _not_kept(cfg)} if gone and compared else {})}


def _not_kept(cfg: _OpConfig) -> str:
    from .run_h5 import not_kept_words
    return not_kept_words(cfg.data_dir)


def _listed(cfg: _OpConfig, e: dict) -> Optional[dict]:
    """A walked listing entry, an item's file named by its reference (None for one that is not a
    live item's: a stage, a replaced or expired publication)."""
    full = os.path.join(e["root"], e["path"])
    ref = item_ref(cfg, full)
    if ref is None:
        return e
    try:
        live = items.resolve(cfg.data_dir, ref)
    except items.ItemError:
        return None
    if os.path.realpath(live) != os.path.realpath(full):
        return None
    return dict(e, root=os.path.realpath(cfg.data_dir), path=ref)


# the fields that name an earlier run's file a comparison reads (h5_diff, h5_accuracy)
_COMPARED = ("path_a", "path_b", "path_x")


def _confined(cfg, field: str, value, want: str = "file"):
    """launch/roots.py:confined. A path into the item store answers ``item_gone`` for an item that
    is gone, and a compared run's .h5 that is gone also says, in ``kept``, what Keep previous H5
    keeps here (run_h5.not_kept_words)."""
    rp, err = _root_confined(cfg, field, value, want=want)
    if err is not None and field in _COMPARED and err[1].get("code") == "item_gone" and "hint" in err[1]:
        err[1]["kept"] = _not_kept(cfg)
    return rp, err


def _with_saved(reply: Tuple[int, dict], *sides) -> Tuple[int, dict]:
    """``reply`` (an answer or a refusal) with ``saved_outputs``, run_h5.saved_note's sentence, when
    "Saved outputs" cut short an output one of ``sides`` ((path, dataset), either None) reads: its
    stats, a slice past it or a comparison then covers only what the run saved."""
    from .run_h5 import saved_note
    notes = [n for p, ds in sides if p and ds for n in [saved_note(p, ds)] if n]
    if notes:
        reply[1]["saved_outputs"] = " ".join(dict.fromkeys(notes))
    return reply


def _req_int(body: dict, name: str, default: int, lo: int, hi: int):
    v = body.get(name, default)
    if isinstance(v, bool) or not isinstance(v, int):
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'{name}' must be an integer"})
    if not (lo <= v <= hi):
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'{name}' must be in [{lo}, {hi}]"})
    return v, None


def _req_shape2(body: dict):
    v = body.get("shape")
    if v is None:
        return None, None
    ok = (isinstance(v, list) and len(v) == 2
          and all(isinstance(x, int) and not isinstance(x, bool)
                  and (x == -1 or 1 <= x <= (1 << 40)) for x in v))
    if not ok:
        return None, (400, {"ok": False, "stage": "request",
                            "error": "'shape' must be [rows, cols] — two "
                                     "integers >= 1 (one may be -1)"})
    return [int(v[0]), int(v[1])], None


def _req_tol(body: dict, name: str, default: float):
    v = body.get(name, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not (0 <= v < float("inf")):
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'{name}' must be a finite "
                                     "non-negative number"})
    return float(v), None


def _h5x_call(stage: str, fn, *args, cfg=None, files=(0,), **kwargs):
    """One h5x call -> ``(result, None)`` or ``(None, (code, payload))``:
    NotFound 404, other refusals 400, anything else ``_exc_payload``. With ``cfg``, a call that
    fails runs once more on the live publication of each stored run's file among its arguments
    at the positions ``files`` (never a dataset name), which a background fetch may have replaced
    since it was resolved (serve/h5_fetch.py)."""
    res, err = _h5x_call_once(stage, fn, *args, **kwargs)
    if err is None or cfg is None:
        return res, err
    live = [_live_quiet(cfg, a) if i in files else a for i, a in enumerate(args)]
    if live == list(args):
        return res, err
    return _h5x_call_once(stage, fn, *live, **kwargs)


def _live_quiet(cfg, value):
    """``value`` read again through its item when it is a stored run's file, else as it is."""
    if not (isinstance(value, str) and value.endswith(".h5")):
        return value
    try:
        return _live(cfg, value)
    except items.ItemError:
        return value


def _h5x_call_once(stage: str, fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs), None
    except h5x.NotFound as e:
        return None, (404, {"ok": False, "stage": "request",
                            "error": str(e)})
    except ValueError as e:
        return None, (400, {"ok": False, "stage": "request",
                            "error": str(e)})
    except Exception as e:
        return None, (200, _exc_payload(stage, e))


def _resolve_ds(path, name, notes: list, cfg=None):
    """``(key, None)`` or ``(None, refusal)`` for dataset ``name`` in ``path``
    (h5x.resolve_dataset: a run's output ``p`` is ``out_p``), noted in ``notes``."""
    if path is None:
        return name, None
    res, err = _h5x_call("read", h5x.resolve_dataset, path, name,
                         _program_step_aliases(cfg, path)
                         if cfg is not None else None, cfg=cfg)
    if err is not None:
        return None, err
    key, note = res
    if note and note not in notes:
        notes.append(note)
    return key, None


_STEP_INPUTS_RE = re.compile(r"^s(\d+)\.inputs\.h5$")


def _program_step_aliases(cfg, path: str) -> Optional[dict]:
    """``{buffer: (param, note)}`` for a program step's input file
    (``<pid>.programs/<prog>/s<i>.inputs.h5`` stores buffers under the kernel's
    parameter names), ``(None, why)`` for a buffer two parameters bind, or None
    for any other file. Only when the file's plan names the current program
    text's sha (program_ops.step_toml); best effort, never a refusal."""
    import hashlib
    m = _STEP_INPUTS_RE.match(os.path.basename(path))
    sdir = os.path.dirname(path)
    pdir = os.path.dirname(sdir)
    if m is None or not os.path.basename(pdir).endswith(".programs"):
        return None
    step = int(m.group(1))

    def text_of(p):
        rp, err = _confined(cfg, "path", p)
        if err is not None:
            return None
        from .program_ops import read_confined
        got, bad = read_confined(os.path.dirname(rp), rp)
        return got if bad is None else None
    try:
        import h5py
        import tomllib
        step_text = text_of(os.path.join(sdir, f"s{step}.toml"))
        prog_text = text_of(sdir + ".toml")
        if step_text is None or prog_text is None:
            return None
        with h5py.File(path, "r") as f:
            made_by = f.attrs.get("plan_sha256")
        if isinstance(made_by, bytes):
            made_by = made_by.decode()
        stamp = re.search(r"^# program sha256 ([0-9a-f]{64})\b", step_text, re.M)
        if (made_by != hashlib.sha256(step_text.encode("utf-8")).hexdigest()
                or stamp is None or stamp.group(1)
                != hashlib.sha256(prog_text.encode("utf-8")).hexdigest()):
            return None
        args = tomllib.loads(prog_text).get("steps")[step].get("args")
    except Exception:                       # an alias only
        return None
    if not isinstance(args, dict):
        return None
    by_buf: dict = {}
    for pn, v in args.items():
        if isinstance(v, dict) and isinstance(v.get("buf"), str):
            by_buf.setdefault(v["buf"], []).append(str(pn))
    prog = os.path.basename(sdir)
    out = {}
    for buf, pns in by_buf.items():
        if len(pns) == 1:
            out[buf] = (pns[0], f"{buf!r} read as {pns[0]!r}: program "
                        f"{prog!r} step {step} binds its buffer {buf} to "
                        f"parameter {pns[0]}, the name this file stores")
        else:
            out[buf] = (None, f"program {prog!r} step {step} binds buffer "
                        f"{buf!r} to parameters {pns}: name one")
    return out


def _set_row_notes(notes: list, *sides) -> None:
    """A note in ``notes`` for each ``(path, dataset)`` the run judged row by row as sets (its
    ``set_row`` attribute, serve/run_h5.py): these ops compare by position, so a row in another order
    differs here though the run's set check accepts it."""
    import h5py
    for path, ds in sides:
        if not path or not isinstance(ds, str):
            continue
        try:
            with h5py.File(path, "r") as f:
                k = int(f[ds].attrs["set_row"]) if ds in f and "set_row" in f[ds].attrs else 0
        except (OSError, KeyError, ValueError, TypeError, OverflowError):
            continue                    # an attribute of another kind is no set reference
        if k > 0:
            notes.append(f"{ds} is a reference the run judged row by row as sets (set_row = {k}): "
                         "this compares by position, so a row whose elements come in another order "
                         "differs here though the run's set check accepts it")


def _noted(notes: list) -> dict:
    """The reply key naming which dataset a bare name read."""
    return {"dataset_note": "; ".join(notes)} if notes else {}


H5_LIST_KEYS = frozenset({"root"})
# `fetch: false`: read what the file holds now and page nothing home
H5_META_KEYS = frozenset({"path", "fetch"})
H5_SLICE_KEYS = frozenset({"path", "dataset", "offset", "count", "stride", "shape", "col_count",
                           "exact"})
H5_STATS_KEYS = frozenset({"path", "dataset", "bins"})
H5_DIFF_KEYS = frozenset({"path_a", "dataset_a", "path_b", "dataset_b", "atol", "rtol",
                          "worst_k", "reference"})
H5_ACCURACY_KEYS = frozenset({"path_a", "dataset_a", "path_b", "dataset_b", "path_x",
                              "dataset_x", "max_points", "heat_rows", "heat_cols",
                              "shape"})
H5_CASE_COMPARE_KEYS = frozenset({"suite_dir", "case", "actuals", "atol", "rtol",
                                  "worst_k"})


# run files a scoped listing summarizes (h5x.run_summary), newest first
_MAX_RUN_SUMMARIES = 400
_RUN_FILE_RE = re.compile(r"rn_[0-9a-f]{24}\.h5")


def _regular_under(path: str, roots) -> bool:
    """A regular file (not a link) under an allowed root: all a listing may open."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and under_root(os.path.realpath(path), roots)


def _run_files(root: str, roots) -> list:
    """Every ``runs/rn_*.h5`` of an artifact directory, listed before the capped
    walk so the newest runs are never pushed past it."""
    d = os.path.join(root, "runs")
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return []
    out = []
    for fn in names:
        full = os.path.join(d, fn)
        if not _RUN_FILE_RE.fullmatch(fn) or not _regular_under(full, roots):
            continue
        st = os.lstat(full)
        out.append({"path": os.path.join("runs", fn), "root": root,
                    "bytes": int(st.st_size), "mtime": int(st.st_mtime),
                    "kind": "file"})
    return out


def _kernel_of_root(cfg: _OpConfig, artifact_dir: str) -> Optional[str]:
    """The kernel a root is the work directory of, or None for any other root."""
    wd = os.path.realpath(cfg.workdir)
    return os.path.basename(artifact_dir) if os.path.dirname(artifact_dir) == wd else None


def _payload_entries(cfg: _OpConfig, artifact_dir: str, role: str, *, listed=None,
                     locations=None, **mark) -> list:
    """The ``role`` .h5 payload items of the kernel whose work directory is ``artifact_dir``
    (items/run_payloads.py), newest first, as listing entries rooted at the data dir."""
    from lineinfo_split.items import run_payloads
    name = _kernel_of_root(cfg, artifact_dir)
    if name is None:
        return []
    droot = os.path.realpath(cfg.data_dir)
    out = []
    if listed is None:
        listed = items.list_located(cfg.data_dir, "payload", kernel=name)
    for doc, directory in listed:
        if doc["meta"].get("role") != role:
            continue
        try:
            full = run_payloads.file_path(cfg.data_dir, doc, directory=directory)
            st = os.lstat(full)
        except (OSError, ValueError, items.ItemError):
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        reference = run_payloads.ref(doc)
        if locations is not None:
            locations[reference] = full
        out.append({"path": reference, "root": droot,
                    "bytes": int(st.st_size), "mtime": int(st.st_mtime), "kind": "file",
                    **mark})
    out.sort(key=lambda e: (-e["mtime"], e["path"]))
    return out


def _op_h5_list(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """List the .h5/.pt files under the allowed roots, or under ONE root.

    A scoped listing (``root`` given) also names its runs: the root's
    ``runs/rn_*.h5`` come first (never cut by the walk cap), every
    KernelScope run file among them and the newest ``_MAX_RUN_SUMMARIES``
    other entries carries ``run: {run_id, artifact, function, gpu_type,
    mode, patch_id, written_at, written_ns, written, written_from}``
    (h5x.run_summary; the pane orders runs by ``written``, never mtime), and
    Every entry is confined (a regular file under an allowed root) before it is opened.
    The unscoped listing stays a plain file walk."""
    t0 = time.monotonic()
    roots = _allowed_roots(cfg)
    scoped = body.get("root") is not None
    if scoped:
        rp, err = _confined(cfg, "root", body.get("root"), want="dir")
        if err is not None:
            return err
        roots = [rp]
    res, err = _h5x_call("list", h5x.list_files, roots)
    if err is not None:
        return err
    entries, truncated = res
    entries = [x for x in (_listed(cfg, e) for e in entries) if x is not None]
    if scoped:
        from .run_gpu import export_identity
        identity = export_identity(cfg)
        allowed = _allowed_roots(cfg)
        kernel = _kernel_of_root(cfg, roots[0])
        listed = items.list_located(cfg.data_dir, "payload", kernel=kernel) \
            if kernel is not None else []
        locations = {}
        # a stored run's .h5 is its payload item; a run never stored left scratch in runs/
        runs = _payload_entries(cfg, roots[0], "h5", listed=listed, locations=locations) \
            + _run_files(roots[0], allowed)
        have = {e["path"] for e in runs}
        entries = runs + [e for e in entries if e["path"] not in have]
        order = list(range(len(runs))) + sorted(
            range(len(runs), len(entries)),
            key=lambda i: -(entries[i].get("mtime") or 0))[:_MAX_RUN_SUMMARIES]
        for i in order:
            e = entries[i]
            full, miss = locations.get(e["path"]), None
            if full is None:
                full, miss = item_file(cfg, "path", os.path.join(e["root"], e["path"]))
            if miss is not None or not _regular_under(full, allowed):
                continue
            run = h5x.run_summary(full)
            if run:
                e["run"] = identity(run)
    return 200, {"ok": True, "stage": "done", "roots": roots,
                 "entries": entries, "truncated": truncated,
                 "elapsed_ms": _ms(t0)}


def _sides_shown(cfg: _OpConfig, res: dict) -> dict:
    """A compare's reply with each side's file named as every reply names it (:func:`_shown`)."""
    return {k: (dict(v, path=_shown(cfg, v["path"]))
                if k in ("a", "b", "x") and isinstance(v, dict)
                and "path" in v else v) for k, v in res.items()}


def _op_h5_meta(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The dtype, shape and attributes of one dataset of a run's H5 file."""
    t0 = time.monotonic()
    rp, err = _confined(cfg, "path", body.get("path"), want="any")
    if err is not None:
        return err
    if os.path.isdir(rp):
        suite, err = _h5x_call("read", h5x.suite_meta, rp)
        if err is not None:
            return err
        return 200, {"ok": True, "stage": "done", "path": _shown(cfg, rp), "kind": "dir",
                     "suite": suite, "elapsed_ms": _ms(t0)}
    rep = None
    fetch = body.get("fetch", True)
    if not isinstance(fetch, bool):
        return refuse(400, "request", "bad_request",
                      "'fetch' must be a boolean: false reads the file as it is, "
                      "paging no buffer home")
    if rp.endswith(".h5") and fetch:
        # a run file may hold only a head of each buffer; opening it asks for
        # the data, so upgrade first (advisory)
        from .h5_fetch import full
        rep = full(rp, cfg)
        try:
            rp = _live(cfg, rp)                 # a stored run's upgrade is a new publication
        except items.ItemError as e:
            return _gone(cfg, "path", e)
    meta, err = _h5x_call("read", h5x.file_meta, rp, cfg=cfg)
    if err is not None:
        return err
    rp = _live_quiet(cfg, rp)                   # the file the read opened, after any retry
    if isinstance(meta.get("attrs"), dict):
        from .run_gpu import export_identity
        meta = dict(meta, attrs=export_identity(cfg)(meta["attrs"]))
    extra = {}
    # say why a buffer is still glimpse-length
    if isinstance(rep, dict):
        if rep.get("failed"):
            extra["full_fetch_failed"] = rep["failed"]
        if rep.get("deferred"):
            extra["full_fetch_deferred"] = rep["deferred"]
    try:                       # the size after any upgrade rewrote it
        extra["bytes"] = int(os.path.getsize(rp))
    except OSError:
        pass
    return 200, {"ok": True, "stage": "done", "path": _shown(cfg, rp), "kind": "file",
                 "suite": None, **meta, **extra, "elapsed_ms": _ms(t0)}


def reads_local_h5_files(cfg: _OpConfig, body: dict, fields,
                         max_bytes: Optional[int] = None) -> bool:
    """Whether H5 read ``body`` surely opens only local .h5 files, the ones its ``fields`` name, so
    it may run in the serve process. Only a regular .h5 file does. A folder loads every case of a
    suite and a .pt file is a torch.load of up to 512 MiB, and neither can be cancelled in the
    serve, so they keep the lane, as does a path that is refused or cannot be looked at, and a body
    that names no file. The check reads the real path, so a folder or a .pt file behind a name that
    ends in .h5 keeps the lane too. A run file whose buffers are still on KernelBox passes: the
    read waits for the background fetch rather than fetching (serve/h5_fetch.py:full). With
    ``max_bytes`` (a whole-dataset read), the files' datasets must hold at most that many bytes
    together once read (:func:`_logical_bytes`, never the files' compressed size) and none may still
    wait for its buffers."""
    named = [body.get(f) for f in fields if body.get(f) is not None]
    if not named:
        return False
    try:
        from . import h5_fetch
        from .run_h5 import full_pending
        background = h5_fetch.installed(cfg)
        total = 0
        for value in named:
            rp, err = _confined(cfg, "path", value, want="any")
            if err is not None or not rp.endswith(".h5") or not os.path.isfile(rp):
                return False
            pending = full_pending(rp)
            if not background and pending and body.get("fetch") is not False:
                return False            # no background fetch here: its lane pages it home
            if max_bytes is not None:
                # a waiting run file grows to its full buffers' size, which it does not say yet
                if pending:
                    return False
                total += _logical_bytes(rp, max_bytes - total)
                if total > max_bytes:
                    return False
        return True
    except Exception:                    # noqa: BLE001 - unsure, so the lane runs it
        return False


def _logical_bytes(path: str, limit: int) -> int:
    """The bytes the datasets of h5 file ``path`` hold once read, which a compressed or unwritten
    dataset hides from the file's size; past ``limit``, or for a file h5py cannot walk, more than
    it (a read that may be big keeps its lane)."""
    try:
        import h5py
        total, seen = 0, [0]

        def add(_name, obj):
            nonlocal total
            seen[0] += 1
            if isinstance(obj, h5py.Dataset):
                total += int(obj.size) * int(obj.dtype.itemsize)
            if total > limit or seen[0] > 4096:
                return True                     # stops the walk
            return None
        with h5py.File(path, "r") as f:
            f.visititems(add)
        return total if seen[0] <= 4096 else limit + 1
    except Exception:                    # noqa: BLE001 - unsure, so the lane runs it
        return limit + 1


def _page_home(cfg: _OpConfig, *paths) -> Tuple[dict, list, Optional[Tuple[int, dict]]]:
    """Upgrade head-only run .h5 files before reading, as h5_meta does: a diff
    of a 10-value glimpse misreads the buffer. Advisory -> (reply keys naming
    what could not be fetched, the paths to read, None) or a refusal as the third: a stored run's
    upgrade republishes its payload, so each item path is read again through its item, before
    its own upgrade (the same file named twice was upgraded once already) and after it."""
    from .h5_fetch import deadline, full
    extra: dict = {}
    out = list(paths)
    until = deadline()                  # one wait for all the op's files
    for i, rp in enumerate(paths):
        if not (isinstance(rp, str) and rp.endswith(".h5")):
            continue
        try:
            rp = _live(cfg, rp)
        except items.ItemError as e:
            return extra, out, _gone(cfg, "path", e, compared=len(paths) > 1)
        try:
            rep = full(rp, cfg, until)
        except Exception:
            rep = None
        try:
            out[i] = _live(cfg, rp)
        except items.ItemError as e:
            return extra, out, _gone(cfg, "path", e, compared=len(paths) > 1)
        if not isinstance(rep, dict):
            continue
        if isinstance(rep.get("failed"), dict) and rep["failed"]:
            extra.setdefault("full_fetch_failed", {}).update(rep["failed"])
        if isinstance(rep.get("deferred"), list) and rep["deferred"]:
            extra.setdefault("full_fetch_deferred", []).extend(rep["deferred"])
    return extra, out, None


def _op_h5_slice(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """A slice of one dataset of a run's H5 file as JSON (bounded)."""
    t0 = time.monotonic()
    rp, err = _confined(cfg, "path", body.get("path"))
    if err is not None:
        return err
    offset, err = _req_int(body, "offset", 0, 0, 1 << 60)
    if err is not None:
        return err
    # the count cap clamps rather than refusing
    count, err = _req_int(body, "count", 256, 1, 1 << 60)
    if err is not None:
        return err
    stride, err = _req_int(body, "stride", 1, 1, 1 << 48)
    if err is not None:
        return err
    shape, err = _req_shape2(body)
    if err is not None:
        return err
    col_count = None
    if body.get("col_count") is not None:
        col_count, err = _req_int(body, "col_count", 1, 1, 1 << 48)
        if err is not None:
            return err
    exact = body.get("exact", False)
    if not isinstance(exact, bool):
        return refuse(400, "request", "bad_request",
                      "'exact' must be a boolean: true sends each value as text that names "
                      "it exactly")
    notes: list = []
    ds, err = _resolve_ds(rp, body.get("dataset"), notes, cfg)
    if err is not None:
        return err
    # paged home only once the name resolves: a miss answers at once
    extra, (rp,), err = _page_home(cfg, rp)
    if err is not None:
        return err
    asked = min(count, h5x._MAX_SLICE_COUNT)
    res, err = _h5x_call("read", h5x.slice_dataset, rp, ds, cfg=cfg,
                         offset=offset, count=asked,
                         stride=stride, shape=shape, col_count=col_count, exact=exact)
    if err is not None:
        return _with_saved(err, (rp, ds))
    reply = (200, {"ok": True, "stage": "done", "path": _shown(cfg, rp),
                   "dataset": ds, **_noted(notes), **res, **extra,
                   "elapsed_ms": _ms(t0)})
    # only a slice that reaches past the values the file holds
    past = offset + stride * (asked - 1) >= int(res.get("total") or 0)
    return _with_saved(reply, (rp, ds)) if past else reply


def _op_h5_stats(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Summary statistics (min, max, mean, NaN/Inf counts) of one dataset of a run's H5 file."""
    t0 = time.monotonic()
    rp, err = _confined(cfg, "path", body.get("path"))
    if err is not None:
        return err
    bins, err = _req_int(body, "bins", 64, 2, 1024)
    if err is not None:
        return err
    notes: list = []
    ds, err = _resolve_ds(rp, body.get("dataset"), notes, cfg)
    if err is not None:
        return err
    # paged home only once the name resolves: a miss answers at once
    extra, (rp,), err = _page_home(cfg, rp)
    if err is not None:
        return err
    res, err = _h5x_call("read", h5x.dataset_stats, rp, ds, bins=bins, cfg=cfg)
    if err is not None:
        return _with_saved(err, (rp, ds))
    return _with_saved((200, {"ok": True, "stage": "done", "path": _shown(cfg, rp),
                              "dataset": ds, **_noted(notes), **res, **extra,
                              "elapsed_ms": _ms(t0)}), (rp, ds))


def _op_h5_diff(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Element-wise difference, with explicit A or B as the relative-tolerance reference (default B)."""
    t0 = time.monotonic()
    pa, err = _confined(cfg, "path_a", body.get("path_a"))
    if err is not None:
        return err
    pb = None
    if body.get("path_b") is not None:
        pb, err = _confined(cfg, "path_b", body.get("path_b"))
        if err is not None:
            return err
    atol, err = _req_tol(body, "atol", 1e-5)
    if err is not None:
        return err
    rtol, err = _req_tol(body, "rtol", 1e-5)
    if err is not None:
        return err
    worst_k, err = _req_int(body, "worst_k", 16, 0, h5x._MAX_WORST_K)
    if err is not None:
        return err
    reference = body.get("reference", "b")
    if not isinstance(reference, str) or reference not in ("a", "b"):
        return refuse(400, "request", "bad_request", "'reference' must be 'a' or 'b'")
    notes: list = []
    da, err = _resolve_ds(pa, body.get("dataset_a"), notes, cfg)
    if err is not None:
        return err
    db_name = body.get("dataset_b")
    db, err = _resolve_ds(pb if pb is not None else pa,
                          db_name if db_name is not None
                          else (body.get("dataset_a") if pb is not None
                                else None), notes, cfg)
    if err is not None:
        return err
    extra, (pa, pb), err = _page_home(cfg, pa, pb)
    if err is not None:
        return err
    res, err = _h5x_call("compare", h5x.diff_datasets, pa, da, pb, db, cfg=cfg, files=(0, 2),
                         atol=atol, rtol=rtol, worst_k=worst_k, reference=reference)
    sides = ((pa, da), (pb if pb is not None else pa, db))
    if err is not None:
        return _with_saved(err, *sides)
    _set_row_notes(notes, *sides)
    # the page prints the reading; res holds the numbers behind it
    # imported here because a ktime preload loads this module and never words a diff
    from . import run_outcome
    return _with_saved((200, {"ok": True, "stage": "done", **_sides_shown(cfg, res),
                              **run_outcome.diff_reading(res), **_noted(notes), **extra,
                              "elapsed_ms": _ms(t0)}), *sides)


def _op_h5_accuracy(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Accuracy of one dataset against a reference (absolute/relative error, ULP) between two runs' H5 files."""
    t0 = time.monotonic()
    pa, err = _confined(cfg, "path_a", body.get("path_a"))
    if err is not None:
        return err
    pb = px = None
    if body.get("path_b") is not None:
        pb, err = _confined(cfg, "path_b", body.get("path_b"))
        if err is not None:
            return err
    if body.get("path_x") is not None:
        px, err = _confined(cfg, "path_x", body.get("path_x"))
        if err is not None:
            return err
    max_points, err = _req_int(body, "max_points", 2000, 16, 8192)
    if err is not None:
        return err
    heat_rows, err = _req_int(body, "heat_rows", 96, 8, 256)
    if err is not None:
        return err
    heat_cols, err = _req_int(body, "heat_cols", 160, 8, 512)
    if err is not None:
        return err
    shape, err = _req_shape2(body)
    if err is not None:
        return err
    notes: list = []
    names = {}
    # dataset_b defaults to dataset_a's name read in path_b, never its resolved key
    asked_b = body.get("dataset_b")
    if asked_b is None and pb is not None:
        asked_b = body.get("dataset_a")
    for key, path, asked in (("dataset_a", pa, body.get("dataset_a")),
                             ("dataset_b", pb if pb is not None else pa,
                              asked_b),
                             ("dataset_x", px, body.get("dataset_x"))):
        names[key], err = (_resolve_ds(path, asked, notes, cfg)
                           if asked is not None else (None, None))
        if err is not None:
            return err
    # paged home only once the names resolve, as h5_diff does: an error map of a
    # 10-value glimpse misreads the buffer
    extra, (pa, pb, px), err = _page_home(cfg, pa, pb, px)
    if err is not None:
        return err
    res, err = _h5x_call("compare", h5x.accuracy_detail, pa,
                         names["dataset_a"], pb, names["dataset_b"],
                         px, names["dataset_x"], max_points=max_points,
                         heat_rows=heat_rows, heat_cols=heat_cols,
                         shape=shape, cfg=cfg, files=(0, 2, 4))
    sides = ((pa, names["dataset_a"]), (pb if pb is not None else pa, names["dataset_b"]))
    # its X axis, read from path_x or else path_a, may be a capped output too
    read = sides + ((px if px is not None else pa, names["dataset_x"]),)
    if err is not None:
        # its shape refusal is one Saved outputs can cause, so it says which run to make again
        return _with_saved(err, *read)
    _set_row_notes(notes, *sides)
    return _with_saved((200, {"ok": True, "stage": "done", **_sides_shown(cfg, res), **_noted(notes),
                              **extra, "elapsed_ms": _ms(t0)}), *read)


def _op_h5_case_compare(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Compare the same case across several runs' H5 files, one row per run."""
    t0 = time.monotonic()
    sd, err = _confined(cfg, "suite_dir", body.get("suite_dir"), want="dir")
    if err is not None:
        return err
    case = body.get("case")
    if (not isinstance(case, str) or not case or "/" in case or "\\" in case
            or case in (".", "..")):
        return 400, {"ok": False, "stage": "request",
                     "error": "'case' must be a plain case FILE name inside "
                              "'suite_dir' (no path separators)"}
    if not os.path.isfile(os.path.join(sd, case)):
        return 404, {"ok": False, "stage": "request",
                     "error": f"'case': no such case file {case!r} in "
                              f"{body.get('suite_dir')!r}"}
    actuals = body.get("actuals")
    if (not isinstance(actuals, list) or not actuals
            or len(actuals) > h5x._MAX_ACTUALS):
        return 400, {"ok": False, "stage": "request",
                     "error": "'actuals' must be a non-empty list of at most "
                              f"{h5x._MAX_ACTUALS} {{data_b64, encoding, "
                              "dtype, shape}} objects"}
    atol, err = _req_tol(body, "atol", 1e-5)
    if err is not None:
        return err
    rtol, err = _req_tol(body, "rtol", 1e-5)
    if err is not None:
        return err
    worst_k, err = _req_int(body, "worst_k", 16, 0, h5x._MAX_WORST_K)
    if err is not None:
        return err
    res, err = _h5x_call("compare", h5x.case_compare, sd, case, actuals,
                         atol=atol, rtol=rtol, worst_k=worst_k)
    if err is not None:
        return err
    return 200, {"ok": True, "stage": "done", "suite_dir": sd, **res,
                 "elapsed_ms": _ms(t0)}
