"""What a run that waits for a GPU keeps of its kernel between its submit and its result.

A run that answers pending (serve/run_pending.py) is two jobs. Its submit, on the kernel's write lane, prepares the
launch, sends the batch and lets the lane go. Its follow job, in the run's own serve thread, waits for KernelBox and
writes the result (serve/run_follow.py). Between the two the person may rebuild the kernel or change its plan or
launch, so the follow job reads none of those from the kernel. It reads this snapshot, which the submit took:

    work/.run-snapshots/<name>/<run_id>/
        follow.pkl         what the follow job polls the batch with: plain values, no class (:func:`seal_record`)
        state.pkl          what the submit hands the follow job (run/execute.py:_Sent), mode 0o600, which the
                           follow job reads only once its batch has come back, so a waiting run holds none of it
        <16 hex>.h5        a hard link to each h5 file the follow job reads (the plan's inputs.h5, each file an
                           expected array comes from), as it was at submit, named by its path's sha256
        returns/blob-*.bin each volume return the batch's results name, paged home by the follow job's helper when
                           the batch is back and the write lane or a capacity slot is busy (run_follow._page_aside):
                           KernelBox deletes a return after KBOX_RETURNS_TTL_S (300 s), which that wait may outlast,
                           and the finish, or the next serve's after a release's restart, reads them here

The store sits beside the kernels' directories, never in one: a kernel's directory is an include search directory,
held by its stat and its names (run/kernel_source.py, entries.py:_names_fingerprint), so a snapshot made or removed
there made the kernel's next launch_spec, plan_eval and source read preprocess and parse it again.

Nothing is copied whole. A file on another file system than the work directory, which cannot be linked, is kept
by the arrays the run read of it, which the submit holds anyway: its inputs stay in the pickle, and the follow job
gets its expected arrays as values (run_follow.py). An input the plan bound to a dataset of a linked file is not
pickled again: the pickle names the link and the dataset, and a read takes the bytes back from the link, once per
read, and checks them against their sha256.

``run_id`` is the id the run's result is filed under, drawn at submit. The pickle is read back only from a snapshot
directory of the work directory's own store, and only when its bytes have the sha256 its writer recorded, which
lives in the serve's memory and in the run's hand-over record, so a file planted in the person's work directory is
never unpickled. The snapshot goes once the result is written (its removal is the finish's last step, which a
restart reads, run_follow.follow), on a cancel or a failure, and at serve start for a snapshot that no hand-over
owns (:func:`sweep`). A reset or a delete of the person removes it with the work directory
(studio/cloud/docs/PERSON_DATA.md).
"""
from __future__ import annotations

import hashlib
import io
import os
import pickle
import re
import shutil
from typing import Iterable, Optional

from rsi_core.io import atomic_write_bytes

from .validate import _checked_dir

STORE = ".run-snapshots"
STATE = "state.pkl"
RECORD = "follow.pkl"
#: the shape of what a snapshot holds. A release's restart hands a waiting run over with its snapshot, and the next
#: release reads it: bump this whenever the classes the state pickles change (run/execute.py:_Sent, the prepared
#: launch, mcp_exec._Batch, bench_dither.Plan), the follow record's keys or what the submit records of an expected
#: array (run_follow._expected_kept), so that release refuses an older snapshot at its follow record, before the wait,
#: rather than fail to unpickle or misread it after (run_follow.follow)
SCHEMA = 7
_RUN_ID_RE = re.compile(r"^rn_[0-9a-f]{24}$")
_LINK_RE = re.compile(r"^[0-9a-f]{16}\.h5$")
#: the snapshot's directory of its batch's volume returns, each under its KernelBox name (kernelbox returns_store.py)
RETURNS = "returns"
_RETURN_RE = re.compile(r"^returns/(blob-[0-9a-f]{64}(-[0-9a-f]{8,16})?(-u[0-9a-f]{16})?\.bin)$")


def begin(workdir: str, name: str, run_id: str) -> str:
    """Make the empty snapshot directory of run ``run_id`` of kernel ``name`` -> its path. Raises OSError or
    ValueError when it cannot be made. The caller removes it (:func:`remove`) when it does not seal it."""
    if not _RUN_ID_RE.fullmatch(str(run_id)):
        raise ValueError(f"not a run id: {run_id!r}")
    if not _name_ok(name):
        raise ValueError(f"not a kernel name: {name!r}")
    at = workdir
    for comp, what in ((STORE, "the work directory"), (name, "the run snapshot store"),
                       (run_id, "the run snapshot store")):
        at, err = _checked_dir(at, comp, "run snapshot directory", what)
        if err is not None:
            raise OSError(err)
        os.chmod(at, 0o700)
    return at


def link(path: str, source: str) -> Optional[str]:
    """Keep ``source`` (an h5 file the follow job reads) in snapshot ``path`` by a hard link -> the link's name, or
    None when the file is gone, a symlink, or on another file system. A link shares the file and its mode, which the
    snapshot's 0o700 directories keep private; an evaluation replaces a plan's file whole, so the link keeps the
    bytes the run was submitted with."""
    if not source or os.path.islink(source) or not os.path.isfile(source):
        return None
    name = hashlib.sha256(os.path.realpath(source).encode()).hexdigest()[:16] + ".h5"
    if os.path.isfile(os.path.join(path, name)):
        return name
    try:
        os.link(source, os.path.join(path, name))
    except OSError:
        return None
    return name


def seal(path: str, state: dict, seeds: Iterable = ()) -> str:
    """Pickle ``state`` into snapshot ``path`` -> the pickle's sha256. ``seeds`` (``[(bytes, link name, dataset,
    elem)]``): input bytes ``state`` holds that were read from those datasets of a file linked here. The pickle names
    each one the link holds as it is instead of holding it, and holds any other."""
    buf = io.BytesIO()
    _Pickler(buf, _seeds_in(path, list(seeds))).dump(state)
    blob = buf.getvalue()
    atomic_write_bytes(os.path.join(path, STATE), blob, create_mode=0o600, fsync=False)
    return hashlib.sha256(blob).hexdigest()


def seal_record(path: str, record: dict) -> str:
    """Pickle ``record`` (plain values: what the follow job polls the batch with) into snapshot ``path`` -> its
    sha256."""
    blob = pickle.dumps(dict(record, schema=SCHEMA), protocol=pickle.HIGHEST_PROTOCOL)
    atomic_write_bytes(os.path.join(path, RECORD), blob, create_mode=0o600, fsync=False)
    return hashlib.sha256(blob).hexdigest()


class _PlainValues(pickle.Unpickler):
    """Reads plain values back, and refuses any class (a follow record holds none)."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"a run snapshot's follow record holds no {module}.{name}")


def read_record(workdir: str, path: str, sha256: Optional[str]) -> dict:
    """The follow record stored at snapshot ``path`` (:func:`seal_record`), which must have ``sha256`` and this
    release's :data:`SCHEMA`; raises as :func:`read` does."""
    path = _in_store(workdir, path)
    if path is None:
        raise ValueError("not a run snapshot of this work directory")
    with open(os.path.join(path, RECORD), "rb") as f:
        blob = f.read()
    if not isinstance(sha256, str) or hashlib.sha256(blob).hexdigest() != sha256:
        raise ValueError(f"the run snapshot {path} has not the follow record its submit wrote")
    try:
        record = _PlainValues(io.BytesIO(blob)).load()
    except pickle.UnpicklingError as e:
        raise ValueError(str(e)) from e
    if not isinstance(record, dict):
        raise ValueError(f"the run snapshot {path} has no follow record")
    if record.get("schema") != SCHEMA:
        raise ValueError(f"the run snapshot was written by a release that stores schema {record.get('schema')}, and "
                         f"this one reads schema {SCHEMA}")
    return record


class _Pickler(pickle.Pickler):
    """Pickles each seed of ``seeds`` (``{id(bytes): (link name, dataset, elem)}``) as a reference into its link."""

    def __init__(self, f, seeds: dict):
        super().__init__(f, protocol=pickle.HIGHEST_PROTOCOL)
        self.seeds = seeds

    def persistent_id(self, obj):
        if type(obj) is bytes and id(obj) in self.seeds:
            return ("h5seed", *self.seeds[id(obj)], hashlib.sha256(obj).hexdigest())
        return None


def _seeds_in(path: str, seeds: list) -> dict:
    """``{id(bytes): (link name, dataset, elem)}`` of the ``seeds`` whose bytes their link holds as they are: an input
    read from another copy (a pinned one, the judge's), or a file replaced before the link was made, stays in the
    pickle."""
    if not seeds:
        return {}
    import h5py
    import numpy as np
    from ..h5x import find_h5_dataset
    from ..launch.inputs import h5_seed_bytes
    out = {}
    for name in sorted({s[1] for s in seeds}):
        try:
            with h5py.File(os.path.join(path, name), "r") as f:
                for raw, ln, dataset, elem in seeds:
                    if ln != name:
                        continue
                    try:
                        got = h5_seed_bytes(np.asarray(find_h5_dataset(f, dataset)[()]).reshape(-1), elem)
                    except Exception:          # noqa: BLE001 - not in the file as it is: the pickle holds it
                        continue
                    if got == raw:
                        out[id(raw)] = (name, dataset, elem)
        except OSError:
            continue
    return out


class _Unpickler(pickle.Unpickler):
    """Reads the seeds :class:`_Pickler` left in the snapshot's links back, each checked against its sha256 and read
    once however many places of the state hold it."""

    def __init__(self, f, path: str):
        super().__init__(f)
        self.path, self.files, self.seen = path, {}, {}

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "h5seed" and isinstance(pid[1], str)
                and _LINK_RE.fullmatch(pid[1])):
            raise pickle.UnpicklingError(f"the run snapshot names an input it does not hold: {pid!r}")
        _kind, name, dataset, elem, sha = pid
        if pid not in self.seen:
            import numpy as np
            from ..h5x import find_h5_dataset
            from ..launch.inputs import h5_seed_bytes
            if name not in self.files:
                import h5py
                self.files[name] = h5py.File(os.path.join(self.path, name), "r")
            raw = h5_seed_bytes(np.asarray(find_h5_dataset(self.files[name], dataset)[()]).reshape(-1), elem)
            if raw is None or hashlib.sha256(raw).hexdigest() != sha:
                raise pickle.UnpicklingError(f"input {dataset!r} of the run snapshot is not the one the run was "
                                             "submitted with")
            self.seen[pid] = raw
        return self.seen[pid]


def read(workdir: str, path: str, sha256: str) -> dict:
    """The state stored at snapshot ``path``, which must be a snapshot directory of ``workdir``'s store and whose
    pickle must have ``sha256``; raises ValueError for any other place or bytes and OSError for a snapshot that is
    gone."""
    path = _in_store(workdir, path)
    if path is None:
        raise ValueError("not a run snapshot of this work directory")
    with open(os.path.join(path, STATE), "rb") as f:
        blob = f.read()
    if hashlib.sha256(blob).hexdigest() != sha256:
        raise ValueError(f"the run snapshot {path} is not the one its submit wrote")
    un = _Unpickler(io.BytesIO(blob), path)
    try:
        return un.load()
    except pickle.UnpicklingError as e:
        raise ValueError(str(e)) from e
    finally:
        for f in un.files.values():
            f.close()


def linked(path: str, name: Optional[str]) -> Optional[str]:
    """The path of link ``name`` of snapshot ``path``, or None when it holds no such link."""
    if not isinstance(name, str) or not _LINK_RE.fullmatch(name):
        return None
    at = os.path.join(path, name)
    return at if os.path.isfile(at) and not os.path.islink(at) else None


def return_file(path: str, blob) -> Optional[str]:
    """Where snapshot ``path`` keeps volume return ``blob`` (``returns/blob-<sha256>...bin``, as a result names it),
    or None for any other name."""
    m = _RETURN_RE.fullmatch(blob) if isinstance(blob, str) else None
    return os.path.join(path, RETURNS, m.group(1)) if m else None


def kept_returns(path: str) -> dict:
    """``{"returns/<name>": bytes}`` of each volume return snapshot ``path`` keeps whose bytes hash to the sha256 its
    name carries. One left out (a paging cut short, say) is paged from KernelBox by the finish, as a run that never
    split pages it."""
    out = {}
    where = os.path.join(path, RETURNS)
    for name in sorted(os.listdir(where)) if os.path.isdir(where) and not os.path.islink(where) else ():
        at = os.path.join(where, name)
        if not _RETURN_RE.fullmatch(f"{RETURNS}/{name}") or os.path.islink(at):
            continue
        with open(at, "rb") as f:
            blob = f.read()
        if hashlib.sha256(blob).hexdigest() == name[5:69]:
            out[f"{RETURNS}/{name}"] = blob
    return out


def _name_ok(name) -> bool:
    """Whether ``name`` is one kernel's directory name in the store: one path component, not hidden."""
    return isinstance(name, str) and bool(name) and name == os.path.basename(name) and not name.startswith(".")


def _in_store(workdir: Optional[str], path: Optional[str]) -> Optional[str]:
    """``path`` made absolute and normal when it is ``<workdir>/.run-snapshots/<name>/<run id>``, with ``name`` and
    the run id each one safe component and no symlink on the way, else None. The whole path is normalised first, so
    a ``..`` anywhere in it cannot lead out of the store."""
    if not workdir or not isinstance(path, str) or not path:
        return None
    store = os.path.join(os.path.abspath(workdir), STORE)
    norm = os.path.abspath(path)
    kernel, run_id = os.path.split(norm)
    root, name = os.path.split(kernel)
    if root != store or not _name_ok(name) or not _RUN_ID_RE.fullmatch(run_id):
        return None
    if any(os.path.islink(p) for p in (store, kernel, norm)):
        return None
    return norm


def remove(workdir: Optional[str], path: Optional[str]) -> None:
    """Remove snapshot directory ``path`` of ``workdir``'s store, and its kernel's directory in the store once that
    is empty; a path that is not one, or is gone, is left alone."""
    path = _in_store(workdir, path)
    if path is None:
        return
    shutil.rmtree(path, ignore_errors=True)
    try:
        os.rmdir(os.path.dirname(path))
    except OSError:
        pass                            # another run's snapshot is there, or it is gone


def drop(workdir: Optional[str], run_id: Optional[str]) -> None:
    """Remove run ``run_id``'s snapshot, under whichever kernel it is; none is left alone."""
    store = os.path.join(workdir, STORE) if workdir else None
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id) or not store or os.path.islink(store) \
            or not os.path.isdir(store):
        return
    for name in os.listdir(store):
        path = os.path.join(store, name, run_id)
        if os.path.isdir(path):
            remove(workdir, path)


def _kernel_dirs(workdir: Optional[str]) -> list:
    """The kernels' directories of ``workdir``'s store (no link): each holds its pending runs' snapshots."""
    store = os.path.join(workdir, STORE) if workdir else None
    if not store or os.path.islink(store) or not os.path.isdir(store):
        return []
    out = []
    for name in sorted(os.listdir(store)):
        kernel = os.path.join(store, name)
        if not os.path.islink(kernel) and os.path.isdir(kernel):
            out.append(kernel)
    return out


def sweep(workdir: Optional[str], keep: Iterable[str] = ()) -> list:
    """At serve start: remove every snapshot of ``workdir`` whose run id ``keep`` does not name (the runs a
    hand-over gave this serve) -> the snapshot directories removed."""
    keep = set(keep)
    gone = []
    for kernel in _kernel_dirs(workdir):
        for run_id in sorted(os.listdir(kernel)):
            path = os.path.join(kernel, run_id)
            if run_id not in keep:
                remove(workdir, path)
                gone.append(path)
        try:
            os.rmdir(kernel)                # one a snapshot that was never made left
        except OSError:
            pass
    return gone


def returns_dirs(workdir: Optional[str]) -> list:
    """The directory of volume returns (:data:`RETURNS`) of each snapshot of ``workdir``'s store that has one: what
    the pending runs' follow jobs kept, which the workspace's size counts (serve/usage.py, serve/space.py). The rest
    of a snapshot is two small pickles and hard links to the kernels' files, which count already."""
    out = []
    for kernel in _kernel_dirs(workdir):
        try:
            runs = sorted(os.listdir(kernel))
        except OSError:
            continue                        # its last run ended meanwhile
        for run_id in runs:
            where = os.path.join(kernel, run_id, RETURNS)
            if not os.path.islink(where) and os.path.isdir(where):
                out.append(where)
    return out
