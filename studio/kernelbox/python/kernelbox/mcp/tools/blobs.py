"""Blob staging: ``stage_blob`` uploads large inputs in chunks, ``fetch_blob``
pages staged files and volume returns home, ``promote_blob`` turns a return into
a staged blob, and the collector sweeps what expired.

Staged blobs are content-addressed (``staging/blob-<sha256>.bin``, the directory
one_off_eval and one_off_run read file seeds from), so an upload is idempotent. Each
client's blobs live in a directory of its own, ``staging/own-<tag>/``, and every
staging/ name a client sends resolves there, so no client reads, finds or learns of
another's (kernelbox/staging_owner.py). Clients still name a blob
``staging/blob-<sha256>.bin``.

Eviction. The whole store holds KBOX_STAGING_MAX_BYTES (2 GiB), and past it the sweep removes the
store's least recently used blobs, whichever client's, shared copies included, so one client's
staging can push out another's; a blob also goes KBOX_STAGING_TTL_S (7 days) after its last use
(:func:`_sweep_blob_stores`). An artifact (kernelbox/_artifact_seed.py: a manifest in an owner
directory and the shards it lists there) goes whole, manifest first, and has two more bounds: a
client's artifacts hold at most KBOX_STAGING_OWNER_MAX_BYTES (1 GiB, the personal retention size),
past which a publish removes that client's least recently used artifacts, never another client's
(:func:`_fit_owner_artifacts`), and one goes KBOX_STAGING_ARTIFACT_TTL_S (72 h) after its last
use, a run that binds it included (:func:`renew`). No eviction takes a blob a queued or running
job names (:func:`hold`), so while the blobs they hold fill the store, the sweep after an upload
takes the new blob too, and the upload is refused rather than answered as staged.

The MCP transport dies near 1.9 MiB a call, hence the chunks. A partial upload
lives on local disk under a stable name, never on the volume: a volume
reload from another request takes the mount away while it runs (a 25 MB upload
lost its partial mid-way), and a restarted server must resume it.

So every file operation here on the volume runs inside the task-store gate
(kernelbox/volume_gate.py), and only for its file work: a wait for a GPU
container's commit, a sweep's commit and a publish's commit run outside it
.
"""
import asyncio
import collections
import hashlib
import logging
import os
import re
import shutil
import stat
import time
from pathlib import Path

from rsi_core.io import atomic_open, atomic_path, atomic_write_text, is_temp_name
from rsi_core.run_cubin_schema import ARTIFACT_MANIFEST_MAX_BYTES

from kernelbox import _artifact_seed
from kernelbox import returns_store as _returns_store
from kernelbox.staging_owner import (OWN_DIR_RE, SHARE_DIR_RE, SHARED_BLOB_RE, owner_dir,
                                     share_dir)
from kernelbox.volume_gate import GATE, VolumeBusy

from kernelbox.mcp import auth
from kernelbox.mcp import ephemeral_stores
from kernelbox.mcp import limits
from kernelbox.mcp.tools import profile as profile_tools
from kernelbox.mcp.tools.artifacts import _short
from kernelbox.mcp.tools.registry import tool

log = logging.getLogger("kbox.mcp")


# + "-<euid>": this user's private dir (rsi_core.private_tmp); "-uid" keeps it apart from the
# pid-scoped names below, which the sweep removes
_PARTIAL_DIR_NAME = "kbox-staging-partials-uid"
#: the pid-scoped dirs older servers made, swept by age
_OLD_PARTIAL_DIR_RE = re.compile(r"^kbox-staging-partials-\d+$")
_STAGE_CHUNK_MAX_B64 = 1_700_000          # per call, under the ~1.9 MiB ceiling
_STAGE_BLOB_MAX_BYTES = 256 * 1024 * 1024  # = one_off_run._MAX_DECODED_BLOB_BYTES
_STAGE_PARTIAL_TTL_S = 900.0
#: Partial uploads one client may have begun at once (stage_blob at offset 0 past it is refused).
PARTIALS_PER_CLIENT = 4
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_STAGING_OFF = ("staging is not enabled on this server: it has no task-store "
                "volume, so stage_blob and fetch_blob are off "
                "(server_status().capabilities.stage_blob is false). Send "
                "input buffers inline in the run_cubin item, and take "
                "outputs back inline (outputs[].return = {mode: 'full'}, up "
                "to 16 MiB) instead.")


_FETCH_CHUNK_MAX_BYTES = 4 * 1024 * 1024    # = _MAX_ARTIFACT_READ_BYTES
# A returns/ name has a per-write nonce: two runs with identical bytes must not
# share (and delete_after) one file.
_BLOB_NAME_RE = re.compile(r"^blob-[0-9a-f]{64}(-[0-9a-f]{8,16})?\.bin$")
_GC_MIN_INTERVAL_S = 30.0


def _returns_dir(st) -> Path | None:
    if st.staging_dir is None:
        return None
    return st.staging_dir.parent / "returns"


def _gc_blob_stores(st, force: bool = False, evicted: list | None = None) -> dict:
    """Evict staged blobs past their TTL, then the least recently used down to
    the byte cap, every client's together and none a queued or running job
    names (:func:`hold`); returns/ past theirs; .ncu-reps a failed adopt orphaned;
    stale partials. Small and temporary by design, so captures never pile up
    on the shared volume. Rate-limited, and run after writes, not on a timer.
    ``evicted`` gets the path of each staged blob it removes, relative to staging/."""
    out = {"staging_evicted": 0, "returns_evicted": 0, "reports_evicted": 0,
           "bytes_freed": 0}
    if st.staging_dir is None:
        return out
    now = time.time()
    if not force and now - st.gc_last < _GC_MIN_INTERVAL_S:
        return out
    st.gc_last = now
    try:
        with GATE.inside():
            _sweep_blob_stores(st, now, out, evicted)
    except VolumeBusy as exc:           # the sweep waits for the next write; the write stands
        log.warning("blob store gc skipped: %s", exc)
        return out
    if (out["staging_evicted"] or out["returns_evicted"]
            or out["reports_evicted"]) \
            and st.staging_post_write_hook is not None:
        try:
            st.staging_post_write_hook()
        except Exception as exc:  # noqa: BLE001
            log.warning("blob store gc: volume commit failed: %s", exc)
    return out


def _server_dirs(staging_dir: Path):
    """The directories the server made in the staging store: each client's own, and each shared
    copy's."""
    for e in os.scandir(staging_dir):
        if e.is_dir(follow_symlinks=False) and (
                OWN_DIR_RE.fullmatch(e.name) or SHARE_DIR_RE.fullmatch(e.name)):
            yield e


def _staged_files(staging_dir: Path):
    """Every file of the staging store: those at its top (older blobs, temps, an operator's
    files), and those in the server's directories, one level down."""
    for e in os.scandir(staging_dir):
        if e.is_file():
            yield e
    for d in _server_dirs(staging_dir):
        yield from (f for f in os.scandir(d.path) if f.is_file(follow_symlinks=False))


def _remove_empty_dirs(staging_dir: Path, now: float) -> None:
    """Remove the server's directories left empty, once idle past the partial TTL, so neither a
    client key seen once nor an expired shared copy leaves a directory every sweep scans. The age
    keeps a directory a publish has just made."""
    for d in _server_dirs(staging_dir):
        try:
            if now - d.stat().st_mtime > _STAGE_PARTIAL_TTL_S:
                os.rmdir(d.path)                # refuses when not empty
        except OSError:
            pass


def _sweep_blob_stores(st, now: float, out: dict, evicted: list | None) -> None:
    try:
        entries = []
        partial_bytes = 0
        # A .part- on the volume is an older server's: just swept.
        if st.staging_partial_dir is not None:
            _gc_stale_partials(st.staging_partial_dir)
        for e in _staged_files(st.staging_dir):
            fst = e.stat()
            if e.name.startswith(".part-") or e.name.startswith(".publish-") \
                    or is_temp_name(e.name):
                if now - fst.st_mtime > _STAGE_PARTIAL_TTL_S:
                    os.unlink(e.path)
                else:
                    partial_bytes += fst.st_size   # counts toward the cap
                continue
            if not _BLOB_NAME_RE.fullmatch(e.name):
                continue                      # not ours (modal volume put)
            entries.append((fst.st_mtime, fst.st_size, e.path))
        total = sum(sz for _m, sz, _p in entries) + partial_bytes
        sizes = {path: sz for _m, sz, path in entries}
        units = _units(entries)
        named = _shard_counts(units)
        held = _held(st)
        # The store's least recently used first, whichever client's, so one client's staging can
        # push out another's; an artifact whole; never what a queued or running job names, which
        # keeps the store over its cap, if it must, until those jobs end.
        for last, paths, artifact in units:
            ttl = st.settings.staging_artifact_ttl_s if artifact else st.settings.staging_ttl_s
            if now - last <= ttl and total <= st.settings.staging_max_bytes:
                continue
            if any(_rel(st, p) in held for p in paths):
                continue
            for path in _take(paths, artifact, named):
                total -= sizes[path]
                out["staging_evicted"] += 1
                if evicted is not None:
                    evicted.append(_rel(st, path))
                out["bytes_freed"] += sizes[path]
        _remove_empty_dirs(st.staging_dir, now)
        rdir = _returns_dir(st)
        if rdir is not None and rdir.is_dir():
            for e in os.scandir(rdir):
                if not (_returns_store.NAME_RE.fullmatch(e.name)
                        or _returns_store.PART_RE.fullmatch(e.name)
                        or is_temp_name(e.name)):
                    continue  # only files published by our returns writer, or its temps
                try:
                    fst = e.stat(follow_symlinks=False)
                    if e.is_file(follow_symlinks=False) \
                            and now - fst.st_mtime > st.settings.returns_ttl_s:
                        os.unlink(e.path)
                        out["returns_evicted"] += 1
                        out["bytes_freed"] += fst.st_size
                except OSError:
                    pass
        # Only names this server would have read, and the temp a stager killed before its
        # rename left; the TTL is far past the adopt poll's.
        ndir = Path(st.ncu_report_dir)
        if ndir.is_dir():
            for e in os.scandir(ndir):
                stem, _dot, ext = e.name.rpartition(".")
                if not is_temp_name(e.name) and (
                        not profile_tools._NCU_REPORT_ID_RE.fullmatch(stem)
                        or f".{ext}" not in (".ncu-rep", ".ncu-repz")):
                    continue
                try:
                    fst = e.stat()
                    if e.is_file() and now - fst.st_mtime > st.settings.ncu_report_ttl_s:
                        os.unlink(e.path)
                        out["reports_evicted"] += 1
                        out["bytes_freed"] += fst.st_size
                except OSError:
                    pass
    except OSError as exc:
        log.warning("blob store gc: %s", exc)


def _rel(st, path: str) -> str:
    """A staged file's path relative to staging/, the form eviction reports: owners share names."""
    return os.path.relpath(path, st.staging_dir)


def _artifacts_in(files: list) -> list:
    """The artifacts among the staged blobs ``files`` ((mtime, size, path) each), each as the paths
    of its blobs, the manifest first. An artifact is a blob of an owner directory that reads as an
    artifact's manifest (kernelbox/_artifact_seed.py) and the shards it lists there, so a blob is
    an artifact's exactly when a manifest in its own directory names it."""
    present = {path for _m, _s, path in files}
    found = []
    for _mtime, size, path in files:
        folder = os.path.dirname(path)
        if size <= ARTIFACT_MANIFEST_MAX_BYTES and OWN_DIR_RE.fullmatch(os.path.basename(folder)):
            # a manifest lists each shard once (rsi_core.run_cubin_schema.parse_artifact_manifest)
            shards = [os.path.join(folder, n) for n in _artifact_seed.shard_names(path)]
            if shards:
                found.append([path] + [s for s in shards if s in present])
    return found


def _units(files: list) -> list:
    """The staged blobs ``files`` ((mtime, size, path) each) as eviction takes them, least recently
    used first: (last use, the paths, whether an artifact). An artifact goes whole, and its last
    use is its newest blob's; every other blob goes alone."""
    mtimes = {path: mtime for mtime, _s, path in files}
    artifacts = _artifacts_in(files)
    members = {path for paths in artifacts for path in paths}
    units = [(max(mtimes[p] for p in paths), paths, True) for paths in artifacts]
    units += [(mtime, [path], False) for mtime, _s, path in files if path not in members]
    return sorted(units)


def _shard_counts(units: list) -> collections.Counter:
    """How many artifact manifests in ``units`` name each shard."""
    return collections.Counter(p for _last, paths, artifact in units if artifact for p in paths[1:])


def _take(paths: list, artifact: bool, named: collections.Counter) -> list:
    """Remove one unit's blobs -> the paths removed. An artifact's manifest goes first, so no
    manifest ever names a shard already gone, then each of its shards that no other manifest left
    names (``named``, which this keeps). A manifest that will not go keeps its shards."""
    removed = []
    for i, path in enumerate(paths):
        if artifact and i:
            named[path] -= 1
            if named[path] > 0:
                continue
        try:
            os.unlink(path)
        except FileNotFoundError:
            continue
        except OSError:
            if i == 0:
                break
            continue
        removed.append(path)
    return removed


def _fit_owner_artifacts(st, keep: Path) -> list:
    """Bring the artifacts in the client's own directory, which ``keep`` was just put in, within
    the per-client cap (KBOX_STAGING_OWNER_MAX_BYTES, 1 GiB): its least recently used artifacts go
    first, each whole, never the one ``keep`` belongs to, never another client's, and never one a
    queued or running job names (:func:`hold`), which keeps them over the cap, if it must, until
    those jobs end and the client's next upload. The client's other staged blobs are neither
    counted nor removed here: the store-wide LRU alone bounds them, as on every client. Runs inside
    the task-store gate. -> the paths removed, relative to staging/."""
    files = []
    try:
        for e in os.scandir(keep.parent):
            if e.is_file(follow_symlinks=False) and _BLOB_NAME_RE.fullmatch(e.name):
                fst = e.stat(follow_symlinks=False)
                files.append((fst.st_mtime, fst.st_size, e.path))
    except OSError:
        return []
    sizes = {path: size for _m, size, path in files}
    units = [u for u in _units(files) if u[2]]
    named = _shard_counts(units)
    owned = sum(sizes[p] for p in {p for _last, paths, _a in units for p in paths})
    held = _held(st)
    removed = []
    for _last, paths, _artifact in units:
        if owned <= st.settings.staging_owner_max_bytes:
            break
        if str(keep) in paths or any(_rel(st, p) in held for p in paths):
            continue
        for path in _take(paths, True, named):
            owned -= sizes[path]
            removed.append(_rel(st, path))
    return removed


class _Hold:
    """One job's :func:`hold`: the staged paths its payloads name, and the artifact manifests among
    them."""
    __slots__ = ("paths", "manifests")

    def __init__(self, paths: list, manifests: list):
        self.paths, self.manifests = paths, manifests


def hold(st, payloads) -> "_Hold | None":
    """Keep every staged blob the validated, scoped ``payloads`` name from every eviction here,
    the per-client artifact cap, the store-wide LRU and both TTLs alike, until :func:`release`
    -> the hold, None when they name none. Each GPU job holds what it names from its dispatch,
    or from its start for a CompileIQ campaign, to its end, so no queued or running job loses a
    blob it reads: an artifact's manifest and every shard it lists included. The holds live in
    this process, which on Modal is the one router container that runs every eviction."""
    paths, manifests = ephemeral_stores.staged_paths(payloads)
    if not paths:
        return None
    held = _Hold(paths, manifests)
    with st.staging_holds_lock:
        st.staging_holds.add(held)
    return held


def release(st, held: "_Hold | None") -> None:
    """End a :func:`hold`."""
    if held is not None:
        with st.staging_holds_lock:
            st.staging_holds.discard(held)


def _held(st) -> set:
    """What the queued and running jobs hold (:func:`hold`), as paths relative to staging/, with
    the shards of each artifact manifest among them, read from the store here, inside the
    task-store gate, where the mount is whole."""
    with st.staging_holds_lock:
        holds = list(st.staging_holds)
    mount = str(st.staging_dir.parent)
    names = set()
    for held in holds:
        names.update(held.paths)
        for manifest in held.manifests:
            names.update(_artifact_seed.manifest_shards(manifest, mount))
    return {os.path.normpath(n[len("staging/"):]) for n in names if n.startswith("staging/")}


async def renew(st, held: "_Hold | None") -> None:
    """A run's use of the artifacts it binds (its :func:`hold`): the age of each one's manifest
    and shards starts again, as a stage_blob_status hit starts one blob's, so an artifact's TTL
    runs from its last run. A staged file a run names otherwise keeps its age."""
    if held is None or not held.manifests or st.staging_dir is None:
        return
    await asyncio.to_thread(_touch_artifacts, st, held.manifests)


def _touch_artifacts(st, manifests: list) -> None:
    mount = str(st.staging_dir.parent)
    try:
        with GATE.inside():
            for manifest in manifests:
                for path in [manifest] + _artifact_seed.manifest_shards(manifest, mount):
                    try:
                        os.utime(os.path.join(mount, path), None)
                    except OSError:
                        pass
    except VolumeBusy as exc:          # the run goes on; its artifact keeps its older age
        log.warning("artifact renewal skipped: %s", exc)


def result_refs_complete(st, removed: int) -> None:
    """After the result resolver deleted ``removed`` files: they need a commit
    even when the rate-limited sweep (which commits its own) finds nothing."""
    gc = _gc_blob_stores(st)
    if removed and not (gc["staging_evicted"] or gc["returns_evicted"]
                        or gc["reports_evicted"]) \
            and st.staging_post_write_hook is not None:
        st.staging_post_write_hook()


def init_staging_store(st, path: str | os.PathLike | None,
                        post_write_hook=None, partial_dir=None,
                        store_key: str | None = None) -> None:
    """``store_key`` names the store when the path is only a mount point
    (the Modal Volume mounts at different paths in the router and in a GPU
    container); left out, the store is this host's directory."""
    if not path:
        st.staging_dir = None
        st.staging_partial_dir = None
        st.staging_partial_private = False
        st.staging_post_write_hook = None
        st.staging_store_key = None
        st.staging_share_secret = None
        st.staging_shares_committed = set()
        return
    root = Path(path).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    st.staging_dir = root
    st.staging_post_write_hook = post_write_hook
    st.staging_store_key = store_key
    st.staging_shares_committed = set()
    # The secret share_blob's names are keyed by (staging_owner.share_dir), read at start, and
    # again by a share only inside the task-store gate (_share): a read while a Modal reload has
    # the mount away finds no file and makes another secret, and every share made after it would
    # move to a new path.
    st.staging_share_secret = _read_or_create_store_file(root)
    for _ in range(10):
        # another process won the race to make the file and has not written its id yet
        if st.staging_share_secret or not _store_file(root).is_file():
            break
        time.sleep(0.05)
        st.staging_share_secret = _read_or_create_store_file(root)
    if partial_dir:
        pd = Path(partial_dir).expanduser().resolve()
        pd.mkdir(parents=True, exist_ok=True)
    else:
        # This user's private directory, never a fixed name in the shared temp dir: stage_blob
        # appends to .part-<sha> there, which would follow a symlink another user planted
        #. A directory of that name that is not private refuses.
        from rsi_core.private_tmp import private_tmp_dir
        pd = Path(private_tmp_dir(_PARTIAL_DIR_NAME))
    st.staging_partial_dir = pd
    st.staging_partial_private = not partial_dir


def _own_dir(st) -> Path:
    """This request's own directory in the staging store (staging_owner.owner_dir)."""
    return st.staging_dir / owner_dir(auth._client_key())


def _own_blob(st, sha: str) -> Path:
    return _own_dir(st) / _staged_name(sha)


def _partial_path(st, sha: str) -> Path:
    """This request's partial upload of ``sha``: per owner, so no client resumes, extends or
    sees the size of another's."""
    assert st.staging_partial_dir is not None
    if st.staging_partial_private:
        # checked on every use: a temp cleaner may remove it, and another user may then make the
        # same name; gone, it is made again, private, and not ours, it refuses
        from rsi_core.private_tmp import private_tmp_dir, still_private
        if not still_private(str(st.staging_partial_dir)):
            private_tmp_dir(_PARTIAL_DIR_NAME, base=str(st.staging_partial_dir.parent))
    return st.staging_partial_dir / f".part-{owner_dir(auth._client_key())}-{sha}"


#: A partial of this client's own that has been idle this long goes first when the client needs room
#: for an upload or a chunk (s). An upload that stopped mid-way (its operation was cancelled, or
#: KernelBox restarted under it) leaves its partial behind, and this lets the same client's next
#: uploads in within KernelScope's wait for room (kbox_blobs.py _PARTIALS_WAIT_S, 120 s), long before
#: the sweep's _STAGE_PARTIAL_TTL_S. A live upload sends its next chunk within seconds.
_OWN_PARTIAL_IDLE_S = 60.0


def _check_partial_room(st, part: Path, *, new: bool, adding: int) -> None:
    """Refuse a chunk when the partial uploads would pass the staging store's byte limit
    (KBOX_STAGING_MAX_BYTES), all clients together, or, for an upload just begun (``new``), when
    this client has PARTIALS_PER_CLIENT others begun. Partials live on local disk, outside the
    store's LRU, so these limits and the idle sweep are their only bounds. Another partial idle
    past _STAGE_PARTIAL_TTL_S counts for nobody, since the sweep after this chunk drops it; this
    upload's own partial always counts, since this chunk keeps it. Before refusing, this client's
    own other partials idle _OWN_PARTIAL_IDLE_S go, oldest first, as many as make room, but only
    when together they do. The caller holds staging_lock. KernelScope waits and sends again on
    either refusal's first words (its kbox_blobs.py _PARTIALS_FULL_RE), so they stay as they are."""
    mine = part.name[:part.name.rindex("-") + 1]          # ".part-<owner>-"
    now = time.time()
    held = others_mine = 0
    idle_mine = []                                         # (last write, path, bytes)
    for e in os.scandir(st.staging_partial_dir):
        if not e.name.startswith(".part-") or not e.is_file(follow_symlinks=False):
            continue
        fst = e.stat(follow_symlinks=False)
        if fst.st_mtime < now - _STAGE_PARTIAL_TTL_S and e.name != part.name:
            continue
        held += fst.st_size
        if e.name.startswith(mine) and e.name != part.name:
            others_mine += 1
            if fst.st_mtime < now - _OWN_PARTIAL_IDLE_S:
                idle_mine.append((fst.st_mtime, e.path, fst.st_size))
    cap = st.settings.staging_max_bytes

    def short_of_room(count, total):
        return (new and count >= PARTIALS_PER_CLIENT) or bool(cap and total + adding > cap)

    # The fewest of this client's idle partials, oldest first, that make room, and none when all of
    # them would not: a chunk refused anyway leaves the client's other uploads their progress.
    going, count, total = [], others_mine, held
    for _at, path, size in sorted(idle_mine):
        if not short_of_room(count, total):
            break
        going.append((path, size))
        count, total = count - 1, total - size
    if not short_of_room(count, total):
        for path, size in going:
            try:
                os.unlink(path)
            except OSError:
                continue
            others_mine, held = others_mine - 1, held - size
    if new and others_mine >= PARTIALS_PER_CLIENT:
        raise RuntimeError(
            f"this client has {others_mine} partial uploads begun, the most it may; finish one, or "
            f"start this again once one has been idle {_OWN_PARTIAL_IDLE_S:g} s, when it goes first")
    if cap and held + adding > cap:
        raise RuntimeError(
            f"partial uploads on this KernelBox hold {held} bytes and this chunk would pass the "
            f"staging limit ({cap} bytes, KBOX_STAGING_MAX_BYTES); send it again once others "
            f"finish, or after {_STAGE_PARTIAL_TTL_S / 60:g} min when idle ones are dropped")


_STORE_FILE = ".kbox-store-id"
#: an empty id file older than this was left by a start that died between making it and writing it
_STORE_FILE_STALE_S = 10.0


def _store_file(root: Path) -> Path:
    return root.parent / f"{_STORE_FILE}.{root.name}"   # per staging dir: siblings differ


def _read_or_create_store_file(root: Path) -> str | None:
    """A random id kept beside the staging directory: it travels with the
    directory, so a bind-mounted store keeps it when its container is recreated. It is the secret
    share_blob's names are keyed by, so only its owner may read it (0o600), and a file an older
    server made readable by others is made private when read. An empty file
    is another start's that has not written its id yet, unless it is older than
    _STORE_FILE_STALE_S: then its maker died, and the id is written here, or every later start
    would find it empty and share_blob's names would be random for good."""
    import uuid
    path = _store_file(root)
    try:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            _owner_only(path)
            return text
    except OSError:
        pass
    try:
        # O_EXCL, so of two racing starts one writes it: rsi_core.io's writer that never replaces
        # a file hard-links it into place, which no other write to the task-store volume relies on
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        try:
            _owner_only(path)
            text = path.read_text(encoding="utf-8").strip()
            if text or time.time() - path.stat().st_mtime < _STORE_FILE_STALE_S:
                return text or None
            atomic_write_text(path, uuid.uuid4().hex + "\n", mode=0o600)
            return path.read_text(encoding="utf-8").strip() or None
        except OSError:
            return None
    except OSError:
        return None
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(uuid.uuid4().hex + "\n")
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _owner_only(path: Path) -> None:
    """Take every other user's access to the store's id file, which an older server made 0o644."""
    try:
        if path.stat().st_mode & 0o077:
            path.chmod(0o600)
    except OSError:
        pass


def store_id(st) -> str | None:
    """An opaque id, equal on two servers exactly when they share a staging
    store; a hash, so it carries no path or host name. None when staging is off."""
    if st.staging_dir is None:
        return None
    key = getattr(st, "staging_store_key", None)
    if not key:
        token = _read_or_create_store_file(st.staging_dir)
        if token:
            key = f"file:{token}"
        else:
            import socket
            key = f"dir:{socket.gethostname()}:{st.staging_dir}"
    return "sb-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _staged_name(sha256: str) -> str:
    return f"blob-{sha256}.bin"


def _staged_relpath(sha256: str) -> str:
    return f"staging/{_staged_name(sha256)}"


def _check_sha(sha256) -> str:
    if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256.lower()):
        raise ValueError("sha256 must be 64 hex characters (the SHA-256 "
                         f"digest of the whole blob), got {_short(sha256)}")
    return sha256.lower()


def _gc_stale_partials(root: Path) -> None:
    """Remove partial uploads nobody resumed within the TTL, in ``root`` and in
    the pid-scoped dirs older servers made."""
    now = time.time()
    olds = []
    try:
        for e in os.scandir(root.parent):
            if e.is_dir() and _OLD_PARTIAL_DIR_RE.fullmatch(e.name) \
                    and Path(e.path) != root:
                olds.append(Path(e.path))
    except OSError:
        pass
    for d in [root] + olds:
        try:
            # Before the sweep: an unlink inside bumps the dir's mtime.
            d_mtime = d.stat().st_mtime
            for e in os.scandir(d):
                if e.name.startswith(".part-") and e.is_file() and \
                        now - e.stat().st_mtime > _STAGE_PARTIAL_TTL_S:
                    try:
                        os.unlink(e.path)
                    except OSError:
                        pass
        except OSError:
            continue
        try:
            if d is not root and now - d_mtime > _STAGE_PARTIAL_TTL_S:
                d.rmdir()
        except OSError:
            pass


@tool(name="stage_blob_status", structured_output=True, off_loop=True)
def stage_blob_status_tool(st, sha256: str) -> dict[str, object]:
    """Check whether a blob with this sha256 is staged on the task-store
    volume, and how much of a partial upload arrived (resume stage_blob at
    offset partial_bytes). Returns {enabled, staged, path?, bytes?,
    partial_bytes, chunk_max_b64, max_bytes}; enabled=false means this
    server has no staging. A hit refreshes the blob's age in the cache. Name
    a staged blob in run_cubin outputs[].seed {'file': path, 'sha256': sha}.
    See kbox_help('stage_blob')."""
    ephemeral_stores.check(st, "stage_blob_status")
    if st.staging_dir is None:
        return {"enabled": False, "staged": False, "partial_bytes": 0,
                "chunk_max_b64": _STAGE_CHUNK_MAX_B64,
                "max_bytes": _STAGE_BLOB_MAX_BYTES}
    sha = _check_sha(sha256)
    final = _own_blob(st, sha)
    part = _partial_path(st, sha)
    out: dict[str, object] = {"enabled": True, "staged": False,
                              "partial_bytes": 0,
                              "chunk_max_b64": _STAGE_CHUNK_MAX_B64,
                              "max_bytes": _STAGE_BLOB_MAX_BYTES}
    try:                                # the partial first: an upload that publishes and drops it
        partial = part.stat().st_size   # meanwhile has its final file in place by the next look
    except FileNotFoundError:
        partial = 0
    with GATE.inside():
        if final.is_file():
            out["staged"] = True
            out["path"] = _staged_relpath(sha)
            out["bytes"] = final.stat().st_size
            try:
                os.utime(final, None)           # a hit refreshes the LRU clock
            except OSError:
                pass
        else:
            out["partial_bytes"] = partial
    return out


@tool(name="stage_blob", structured_output=True, off_loop=True)
def stage_blob_tool(st, sha256: str, total_bytes: int, offset: int,
                    data_b64: str) -> dict[str, object]:
    """Upload one chunk of a blob to the task-store volume (content-addressed:
    the final name is staging/blob-<sha256>.bin). A blob is at most 256 MiB;
    each data_b64 chunk at most 1,700,000 base64 chars. Chunks go in order at
    byte 'offset'; the LAST chunk (offset + chunk bytes == total_bytes)
    verifies the sha256 and publishes the file. Returns {staged, path?,
    received_bytes, total_bytes, committed?}. Idempotent: an already staged
    sha returns staged=True without writing. To resume, stage_blob_status
    gives the next offset. See kbox_help('stage_blob').

    stage_blob(sha256, total_bytes, offset, data_b64) — upload one
    chunk of a blob to the task-store volume. Content-addressed:
    the file is published as staging/blob-<sha256>.bin once the
    last chunk lands and the sha256 verifies; a sha already staged
    returns staged=True without writing. Chunks go in order at
    byte 'offset' (<= ~1.7M base64 chars each; the MCP transport
    dies near 1.9 MiB per call). stage_blob_status(sha256) says
    whether it is there already and how much of a partial upload
    arrived (resume at that offset).

    Use it from run_cubin outputs[].seed = {'file': path,
    'sha256': sha} (exact seed bytes; shorter than the buffer is
    zero-padded) or inputs[] {'distribution': 'file', 'path': ...}.
    The other bytes-free seed form is a recipe: outputs[].seed =
    {'pattern': 'randn'|'randbytes'(u8 only)|'lis'|'linspace'|
    'constant'|'zero',
    'elem': 'bf16'|'f32'|..., 'seed': int, 'salt': int,
    'value'?, 'sha256'?} expanded on the worker by
    kerneltools.seed_patterns (the host can expand the same module;
    a sha256 mismatch refuses the run). Every result that reached
    the seed stage (every ok result) carries a 'seeds' echo: one
    {source: inline|zeros|pattern|file|none, sha256?} per output;
    an ok result without it = an older worker.

    The way BACK past the ceiling: outputs[].return = {'mode':
    'volume', ...} writes the readback to returns/blob-<sha>.bin
    and the result carries {encoding: 'volume', file, sha256,
    returned_bytes}. With no return.max_bytes the blob is the whole
    buffer, up to 256 MiB (a flat buffer past that is refused
    before the launch); max_bytes takes a prefix, and a prefix is
    flagged truncated: true with full_sha256 = the whole buffer's
    digest (sha256 names the blob). return.offset moves the window: the
    blob is then the slice from that byte (return_offset, return_end).
    fetch_blob(path, offset, max_bytes,
    delete_after, wait_s) pages it home (<= 4 MiB raw per call,
    zlib+b64; loop until eof; delete_after=True frees the returns/
    blob on the last chunk; a returns/ fetch waits up to wait_s
    (default 20, max 60) for the GPU container's commit to land).
    'expected' accepts the same file/pattern
    forms. A run reads staged files only (staging/...), never a
    returns/ path: promote_blob {file: 'returns/blob-...'} copies a
    returns/ blob to staging/blob-<sha256>.bin on the server (no
    download, sha256 verified, the returns/ file and its expiry
    untouched) and gives that path. It counts like one stage_blob
    upload: the storage budget, the 256 MiB cap, and the staging
    store's LRU. Store policy (capabilities.blob_store_policy):
    staging/ is an LRU by bytes (KBOX_STAGING_MAX_BYTES, 2 GiB, every
    client's blobs and shared copies together: past it the store's
    least recently used go first, whichever client's, so another
    client's staging can remove yours) plus a TTL (KBOX_STAGING_TTL_S,
    7 d; stage_blob_status refreshes a blob's age). No eviction takes
    a blob a queued or running job names (a run, batch, profile or
    CompileIQ campaign): the store stays over its cap until those jobs
    end. returns/ expires after KBOX_RETURNS_TTL_S (5 min), a partial
    upload after 15 min idle; a client may have 4 begun at once, and all
    partials together hold at most KBOX_STAGING_MAX_BYTES. Nothing in
    these stores is permanent — re-stage on a miss.
    An artifact (KernelScope's put_artifact) is a weight staged once
    as shards of up to 256 MiB plus a manifest listing them; its
    handle is the manifest's sha256. outputs[].seed = {'artifact':
    handle, 'elem'?} binds it on the worker: each shard is checked
    against its sha256 and the buffer is zero-padded past them. It is
    this client's alone, as every staged blob is, and goes whole,
    manifest first: past this client's artifacts' cap
    (KBOX_STAGING_OWNER_MAX_BYTES, 1 GiB, its least recently used
    artifact first), past KBOX_STAGING_ARTIFACT_TTL_S (72 h) after
    its last use (a run that binds it, or a stage_blob_status hit),
    or under the store-wide LRU above.
    A staged blob is this client's own (its token, and its X-Kbox-Client
    sub-client): another client's staging/blob-<sha>.bin is never found.
    share_blob(sha256) copies one of yours to a staging/share-.../ path
    that anyone you give it to can run on or fetch; sharing again renews
    the same copy, and only that renews it.
    capabilities.blob_store_policy.store_id names the staging store
    (an opaque id, null when staging is off): a staged ref resolves
    only on a server whose store_id equals the one it was staged
    through. Modal and a local box have different ids.
    """
    ephemeral_stores.check(st, "stage_blob")
    import base64
    if st.staging_dir is None:
        raise RuntimeError(_STAGING_OFF)
    if offset == 0:
        # One transfer is one storage request (a 256 MiB blob is 224 chunks).
        limits._check_storage_rate_limit(st)
    sha = _check_sha(sha256)
    if isinstance(total_bytes, bool) or not isinstance(total_bytes, int) \
            or total_bytes <= 0 or total_bytes > _STAGE_BLOB_MAX_BYTES:
        raise ValueError(f"total_bytes must be an int from 1 to "
                         f"{_STAGE_BLOB_MAX_BYTES} "
                         f"({_STAGE_BLOB_MAX_BYTES / (1 << 20):g} MiB, the "
                         f"whole blob's size), got {_short(total_bytes)}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be an int >= 0 (the byte position of "
                         f"this chunk in the blob), got {_short(offset)}")
    if not isinstance(data_b64, str) or not data_b64:
        raise ValueError("data_b64 must be a non-empty base64 string "
                         "holding this chunk's bytes")
    if len(data_b64) > _STAGE_CHUNK_MAX_B64:
        raise ValueError(f"data_b64 is {len(data_b64)} base64 chars; the "
                         f"limit is {_STAGE_CHUNK_MAX_B64} per stage_blob call "
                         "(the MCP transport fails near 1.9 MiB). Split the "
                         "blob into smaller chunks; stage_blob_status gives "
                         "the limit as chunk_max_b64.")
    try:
        chunk = base64.b64decode(data_b64, validate=True)
    except Exception as exc:
        raise ValueError(f"data_b64: invalid base64 ({exc}); send standard "
                         "base64 (A-Z a-z 0-9 + /, '=' padding), without "
                         "line breaks") from exc
    if not chunk:
        raise ValueError("data_b64 decodes to 0 bytes; every chunk must "
                         "carry at least one byte")
    if offset + len(chunk) > total_bytes:
        raise ValueError(f"chunk runs past total_bytes ({offset}+"
                         f"{len(chunk)} > {total_bytes}); the last chunk must "
                         "end exactly at total_bytes, the whole blob's size")
    # Every look at the volume is made outside staging_lock, since it may wait in the gate, and
    # another upload's next chunk must not wait behind it: the first and the last chunk look
    # before they take the lock, one between only when it would refuse.
    if offset == 0 or offset + len(chunk) >= total_bytes:
        if (hit := _published(st, sha, total_bytes)) is not None:
            return hit
    try:
        return _stage_chunk(st, sha, total_bytes, offset, chunk)
    except _NotNextChunk as refused:
        if (hit := _published(st, sha, total_bytes)) is not None:
            return hit
        have = refused.have
        raise ValueError(f"chunk offset {offset} does not continue the "
                         f"partial upload ({have} bytes received); "
                         + (f"send the chunk that starts at offset {have} "
                            "(stage_blob_status gives it as "
                            "partial_bytes), or restart at offset 0"
                            if have else
                            "nothing of this blob has arrived yet, so "
                            "start at offset 0")) from None


def _evicted_at_once(what: str, then: str) -> RuntimeError:
    """The refusal of a write the sweep after it took at once, so no reply vouches for a blob gone:
    while queued or running jobs hold blobs that fill the store (:func:`hold`), the sweep takes
    every other one, the newest too."""
    return RuntimeError(f"the staging store is over its limit with blobs that queued or running "
                        f"jobs hold and uploads in flight, so {what} was evicted at once; {then} "
                        "once they finish")


class _NotNextChunk(Exception):
    """A chunk that does not continue the partial upload, refused once ``staging_lock`` is out."""

    def __init__(self, have: int):
        self.have = have


def _published(st, sha: str, total_bytes: int) -> dict | None:
    """The staged reply when this caller's blob is on the volume already (another request of
    its may have finished the same upload), else None."""
    final = _own_blob(st, sha)
    with GATE.inside():
        if final.is_file():
            return {"staged": True, "path": _staged_relpath(sha),
                    "received_bytes": final.stat().st_size, "total_bytes": total_bytes}
    return None


def _stage_chunk(st, sha: str, total_bytes: int, offset: int, chunk: bytes) -> dict:
    """Append ``chunk`` to the partial upload, and publish the blob when it is whole. The partial
    is on local disk; only the looks at the volume and the publish are inside the task-store gate,
    which a reload would otherwise take the temp file away from."""
    final = _own_blob(st, sha)
    part = _partial_path(st, sha)
    with st.staging_lock:
        have = part.stat().st_size if part.is_file() else 0
        if offset == 0 and have:
            part.unlink()
            have = 0
        if have == total_bytes and offset == have - len(chunk):
            # A failed publish kept the whole blob: the resent last chunk publishes again.
            pass
        elif offset != have:
            raise _NotNextChunk(have)
        else:
            _check_partial_room(st, part, new=offset == 0, adding=len(chunk))
            with open(part, "ab") as fh:
                fh.write(chunk)
            have += len(chunk)
        if have < total_bytes:
            _gc_stale_partials(st.staging_partial_dir)
            return {"staged": False, "received_bytes": have,
                    "total_bytes": total_bytes}
        h = hashlib.sha256()
        with open(part, "rb") as fh:
            for piece in iter(lambda: fh.read(1 << 20), b""):
                h.update(piece)
        got = h.hexdigest()
        if got != sha:
            part.unlink()
            raise ValueError(f"assembled blob has sha256 {got[:16]}…, not "
                             f"{sha[:16]}… — upload discarded; check that "
                             "sha256 is the digest of the whole blob and "
                             "that each chunk went once, in order, then "
                             "restart at offset 0")
        # Copy then rename, so readers never see a partial blob; the local
        # partial goes only once the final file is confirmed.
        last_exc = None
        for attempt in (1, 2):
            try:
                with GATE.inside():
                    final.parent.mkdir(exist_ok=True)
                    with atomic_path(final, fsync=False) as tmp:
                        shutil.copyfile(part, tmp)
                last_exc = None
                break
            except OSError as exc:          # FileNotFoundError included
                last_exc = exc
                log.warning("stage_blob: publish failed (attempt %d): %s",
                            attempt, exc)
        with GATE.inside():
            on_volume = final.is_file()
            evicted = _fit_owner_artifacts(st, final) if on_volume else []
        if last_exc is not None or not on_volume:
            raise RuntimeError(
                f"staged blob {sha[:16]}… could not be published to the "
                f"volume ({last_exc}); the verified upload is kept on local "
                "disk — resend the last chunk to publish it again"
            ) from last_exc
        try:
            part.unlink()
        except OSError:
            pass
    _gc_blob_stores(st, evicted=evicted)
    if _rel(st, str(final)) in evicted:
        raise _evicted_at_once(f"staged blob {sha[:16]}…",
                               "nothing is staged: stage it again from offset 0")
    # only what the sweep took of this client's own: the store-wide counts told of others' blobs
    mine = owner_dir(auth._client_key()) + os.sep
    return {"staged": True, "path": _staged_relpath(sha),
            "received_bytes": total_bytes, "total_bytes": total_bytes,
            **_commit_staging(st, "stage_blob", final),
            "gc": {"own_evicted": sum(p.startswith(mine) for p in evicted)}}


_FETCH_RETURN_WAIT_MAX_S = 60.0


def _bad_blob_path(path) -> str:
    return ("path must be 'staging/blob-<sha256>.bin' or "
            f"'returns/blob-<sha256>.bin', got {_short(path)}; copy the path "
            "exactly as stage_blob or a run_cubin volume return gave it")


def _resolve_blob_path(st, path) -> Path:
    """Refuses anything but staging/ or returns/ blob names before touching the filesystem."""
    if st.staging_dir is None:
        raise RuntimeError(_STAGING_OFF)
    m = SHARED_BLOB_RE.fullmatch(path) if isinstance(path, str) else None
    if m:                       # a shared copy: its random directory is its capability
        return st.staging_dir / m.group(1) / m.group(2)
    if not isinstance(path, str) or path.count("/") != 1:
        raise ValueError(_bad_blob_path(path))
    sub, name = path.split("/")
    if sub not in ("staging", "returns") or not (
            _returns_store.NAME_RE if sub == "returns" else _BLOB_NAME_RE).fullmatch(name):
        raise ValueError(_bad_blob_path(path))
    # a staged name is the caller's own blob; a returns/ name's nonce is its capability
    root = _own_dir(st) if sub == "staging" else _returns_dir(st)
    return root / name


async def _await_blob(st, target: Path, path: str, wait_s: float, *,
                      retry: str) -> None:
    """Wait up to ``wait_s`` for ``target``, reloading the volume between looks:
    a GPU container's commit can land after its result (a first fetch missed
    by under a second). Each look is inside the task-store gate, and each reload
    outside it."""
    if path.startswith("returns/") and _returns_store.given_up(target.name):
        raise ValueError(f"{path}: given up to make room in the returns store, because its "
                         "session held the most of it; run again and fetch the result sooner")
    deadline = time.monotonic() + wait_s
    seen = await GATE.to_thread(target.is_file)
    while not seen:
        if st.staging_reload_hook is not None:
            try:
                await asyncio.to_thread(st.staging_reload_hook)
            except VolumeBusy:
                raise                       # the refusal keeps its name
            except Exception as exc:  # noqa: BLE001
                log.warning("blob store: volume reload failed: %s", exc)
        seen = await GATE.to_thread(target.is_file)
        if seen or time.monotonic() >= deadline:
            break
        await asyncio.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    if not seen:
        raise _missing(st, path, wait_s, retry)


def _missing(st, path: str, wait_s: float, retry: str) -> ValueError:
    if path.startswith("staging/share-"):
        return ValueError(f"{path}: not on the task-store volume (a shared copy that aged out "
                          "of the staging cache); ask whoever gave you the path to share it "
                          "again with share_blob")
    if not path.startswith("returns/"):
        return ValueError(f"{path}: not on the task-store volume (evicted "
                          "from the staging cache, or never staged); "
                          "upload it again with stage_blob")
    return ValueError(f"{path}: not on the task-store volume (expired: "
                      "returns/ blobs live "
                      f"{st.settings.returns_ttl_s:.0f} s; never written; "
                      "already removed by a fetch_blob delete_after=True "
                      "read; or not committed within "
                      f"{wait_s:.0f} s — a volume "
                      "return is visible once the GPU container's runtime "
                      f"commits; {retry})")


@tool(name="fetch_blob", structured_output=True,
      settings_defaults={"wait_s": "fetch_return_wait_s"})
async def fetch_blob_tool(st, path: str, offset: int = 0,
                          max_bytes: int = _FETCH_CHUNK_MAX_BYTES,
                          delete_after: bool = False,
                          wait_s: float = None
                          ) -> dict[str, object]:
    """Page a blob home from the task-store volume: a run_cubin
    return.mode='volume' output (returns/blob-<sha>.bin) or a staged blob.
    Returns {path, data_b64 (zlib+b64), encoding, offset, chunk_bytes,
    total_bytes, eof}, plus sha256 on the eof page; max_bytes is up to 4 MiB
    raw per call (default and cap), loop on offset until eof. The blob is
    the output's returned_bytes: an output entry with truncated=true is a
    prefix of its nbytes (raise its return.max_bytes to get all of it), or,
    when it has return_offset, the slice from that byte (blob byte k is
    buffer byte return_offset + k).
    delete_after=True removes a returns/ blob once its last chunk is read.
    wait_s (returns/ only, seconds, 0 to 60; default
    KBOX_FETCH_RETURN_WAIT_S, 20 unless set) waits for a blob the GPU container has not committed yet. See kbox_help('stage_blob')."""
    ephemeral_stores.check(st, "fetch_blob")
    # Every page is charged: else a known path reads forever from offset 1.
    limits._check_storage_rate_limit(st)
    target = _resolve_blob_path(st, path)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be an int >= 0 (a byte position in "
                         f"the blob), got {_short(offset)}")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) \
            or max_bytes <= 0:
        raise ValueError("max_bytes must be an int >= 1 (bytes per page; "
                         f"above 4 MiB it is lowered to 4 MiB), got "
                         f"{_short(max_bytes)}")
    max_bytes = min(max_bytes, _FETCH_CHUNK_MAX_BYTES)
    if wait_s is None:
        wait_s = st.settings.fetch_return_wait_s
    try:
        wait_s = min(max(float(wait_s), 0.0), _FETCH_RETURN_WAIT_MAX_S)
    except (TypeError, ValueError):
        raise ValueError("wait_s must be a number of seconds (0 to 60), "
                         f"got {_short(wait_s)}") from None
    if not path.startswith("returns/"):
        wait_s = 0.0
    retry = "retry with a longer wait_s, up to 60"
    await _await_blob(st, target, path, wait_s, retry=retry)
    try:
        out = await GATE.to_thread(_fetch_page, target, path, offset, max_bytes, delete_after)
    except FileNotFoundError:
        # another fetch read the last page with delete_after=True after this one saw the file
        raise _missing(st, path, wait_s, retry) from None
    if out["eof"]:
        await asyncio.to_thread(_gc_blob_stores, st)
    return out


def _fetch_page(target: Path, path: str, offset: int, max_bytes: int,
                delete_after: bool) -> dict[str, object]:
    with open(target, "rb") as fh:    # the size from the open file: a delete then cannot cut it
        total = os.fstat(fh.fileno()).st_size
        if offset > total:
            raise ValueError(f"offset {offset} is past the end of {path} "
                             f"({total} bytes); page from offset 0 and stop at "
                             "eof")
        fh.seek(offset)
        chunk = fh.read(max_bytes)
    eof = offset + len(chunk) >= total
    import base64
    import zlib
    out: dict[str, object] = {
        "path": path, "offset": offset, "chunk_bytes": len(chunk),
        "total_bytes": total, "eof": eof, "encoding": "zlib+b64",
        "data_b64": base64.b64encode(zlib.compress(chunk, 6)).decode()}
    if eof:
        out["sha256"] = target.name[5:69]
        if delete_after and path.startswith("returns/"):
            try:
                os.unlink(target)
                out["deleted"] = True
            except OSError:
                out["deleted"] = False
    return out


def _commit_staging(st, what: str, final: Path) -> dict:
    """{committed: True}, {committed: False, commit_error} after two failed attempts or a busy
    gate (its task_store_busy name kept), or {committed: None} when the store needs no commit.
    A committed ``final`` is looked at once more, so a reply never vouches for a missing file."""
    if st.staging_post_write_hook is None:
        return {"committed": None}
    for attempt in (1, 2):
        try:
            st.staging_post_write_hook()
        except Exception as exc:  # noqa: BLE001 — report, never hide
            log.warning("%s: volume commit failed (attempt %d): %s",
                        what, attempt, exc)
            why = str(exc) if isinstance(exc, VolumeBusy) else f"{type(exc).__name__}: {exc}"
            if isinstance(exc, VolumeBusy):
                break                       # it waited its bound already
            if attempt == 1:
                time.sleep(1.0)
            continue
        try:
            with GATE.inside():
                if not final.is_file():
                    return {"committed": False, "commit_error":
                            f"{final.name} is gone after its commit; stage it again"}
        except (VolumeBusy, OSError):
            pass                            # committed; the look could not be made
        return {"committed": True}
    return {"committed": False, "commit_error": why}


class _Damaged(ValueError):
    """A blob whose bytes do not hash to the sha256 its name says."""


def _copy_verified(src: Path, final: Path, sha: str, remedy: str) -> int:
    """Copy through a temp name, renamed into place only when the bytes hash to ``sha``; else
    :class:`_Damaged`, its words ending in ``remedy``."""
    h = hashlib.sha256()
    n = 0
    with open(src, "rb") as fin, atomic_open(final, fsync=False) as fout:
        for piece in iter(lambda: fin.read(1 << 20), b""):
            h.update(piece)
            fout.write(piece)
            n += len(piece)
        got = h.hexdigest()
        if got != sha:
            raise _Damaged(
                f"{src.name}: its bytes hash to sha256 {got[:16]}…, not the "
                f"{sha[:16]}… its name says (changed or damaged on the "
                f"volume); {remedy}")
    return n


def _copy_into(src: Path, final: Path, sha: str, remedy: str) -> int:
    """:func:`_copy_verified` into a server directory, made first. Once more when the sweep
    removed that directory, empty and idle, between the make and the copy."""
    for attempt in (1, 2):
        final.parent.mkdir(exist_ok=True)
        try:
            return _copy_verified(src, final, sha, remedy)
        except FileNotFoundError:
            if attempt == 2 or not src.is_file():
                raise
    raise AssertionError("unreachable")


def _file_size(path: Path) -> int | None:
    """The size of regular file ``path``, or None when there is none."""
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_size if stat.S_ISREG(info.st_mode) else None


@tool(name="share_blob", structured_output=True)
async def share_blob_tool(st, sha256: str) -> dict[str, object]:
    """Copy a blob this client staged to a path anyone it is given to can run on or fetch: how one client hands a staged blob to another. The name is unguessable but stable, an HMAC of the store's secret, this client's key and the sha256, so sharing again gives the same path and it cannot be revoked while you keep sharing it. Returns {file: 'staging/share-<nonce>/blob-<sha256>.bin', sha256, bytes, committed}. See kbox_help('stage_blob')."""
    ephemeral_stores.check(st, "share_blob")
    if st.staging_dir is None:
        raise RuntimeError(_STAGING_OFF)
    limits._check_storage_rate_limit(st)        # one copy, like promote_blob
    sha = _check_sha(sha256)
    return await asyncio.to_thread(_share, st, sha)


def _touch(path: Path) -> bool:
    """Refresh ``path`` on the LRU clock; False when it could not be (gone, or utime refused), so a
    shared copy that keeps its old age is made again rather than renewed in name only."""
    try:
        os.utime(path, None)
    except OSError:
        return False
    return True


def _share(st, sha: str) -> dict[str, object]:
    """The copy inside the task-store gate; the sweep and the commits after it, outside, as in
    :func:`_promote`, because a commit asked for from inside the gate refuses (VolumeGate._run). A
    blob this client shared before has the same directory (staging_owner.share_dir): a whole copy
    is renewed, not made again, so sharing on every export costs no space. A copy of another size
    than its source is made again, because copies are not fsynced and a crash may leave one torn,
    and so is an empty one (stage_blob never stages an empty blob) and one gone before its renewal.
    A renewed copy commits only until this process has committed it once: KernelScope shares every
    blob again on each export, and a commit per blob could wait past the gate's bound."""
    not_staged = ValueError(
        f"staging/blob-{sha}.bin is not staged by this client (evicted from the staging cache, "
        "or never staged); stage it with stage_blob, then share it")
    damaged = None
    with GATE.inside():
        if not st.staging_share_secret:
            # start could not read it (a racing start's empty file, an unwritable parent); inside
            # the gate the mount is there, so read it again before the name falls back to random
            st.staging_share_secret = _read_or_create_store_file(st.staging_dir)
        shared = share_dir(st.staging_share_secret, auth._client_key(), sha)
        source = _own_blob(st, sha)
        final = st.staging_dir / shared / source.name
        size = _file_size(source)
        if size is None:
            raise not_staged
        _touch(source)      # on a copy too, or the forced sweep after it may take the source first
        copied = size == 0 or _file_size(final) != size or not _touch(final)
        if copied:
            try:
                nbytes = _copy_into(source, final, sha,
                                    "nothing was shared, and this client's damaged blob was removed: "
                                    "stage it again with stage_blob, then share it")
            except FileNotFoundError:           # the sweep took the source after the look
                raise not_staged from None
            except _Damaged as exc:             # an empty source fails its hash here too
                # dropped, or stage_blob would find it staged and never upload it again
                try:
                    source.unlink()
                except OSError:
                    pass
                damaged = exc
        else:
            nbytes = size
    if damaged is not None:
        _commit_staging(st, "share_blob", source)   # the removal; its look finds it gone
        raise damaged
    if copied:
        evicted = []
        _gc_blob_stores(st, force=True, evicted=evicted)
        if _rel(st, str(final)) in evicted:
            raise _evicted_at_once(f"the {nbytes} byte shared copy", "call share_blob again")
    if not copied and str(final) in st.staging_shares_committed:
        commit = {"committed": True}
    else:
        # a renewal commits until one commit lands, which heals an earlier commit that failed
        commit = _commit_staging(st, "share_blob", final)
        if commit["committed"] is True:
            if len(st.staging_shares_committed) >= 4096:
                st.staging_shares_committed.clear()
            st.staging_shares_committed.add(str(final))
    return {"file": f"staging/{shared}/{source.name}", "sha256": sha, "bytes": nbytes, **commit}


@tool(name="promote_blob", structured_output=True)
async def promote_blob_tool(st, file: str) -> dict[str, object]:
    """Copy a run's returns/ blob to staging/ on the server (no download), so a later run can name it as expected, a seed or an input. Returns {file: 'staging/blob-<sha256>.bin', sha256, bytes, committed}. See kbox_help('stage_blob')."""
    ephemeral_stores.check(st, "promote_blob")
    if st.staging_dir is None:
        raise RuntimeError(_STAGING_OFF)
    limits._check_storage_rate_limit(st)        # one transfer, like stage_blob
    if not isinstance(file, str) or not file.startswith("returns/"):
        raise ValueError(
            "file must be 'returns/blob-<sha256>-<nonce>.bin' exactly as a "
            f"run_cubin volume or head return gave it, got {_short(file)}; "
            "a staging/ path is already readable by a run")
    try:
        source = _resolve_blob_path(st, file)
    except ValueError:
        raise ValueError(
            "file must be 'returns/blob-<sha256>-<nonce>.bin' exactly as a "
            f"run_cubin volume or head return gave it, got {_short(file)}"
        ) from None
    retry = "call promote_blob again in a few seconds"
    await _await_blob(st, source, file, st.settings.fetch_return_wait_s, retry=retry)
    try:
        return await asyncio.to_thread(_promote, st, source, file)
    except FileNotFoundError:
        # a fetch_blob delete_after=True read removed it after this call saw it
        raise _missing(st, file, st.settings.fetch_return_wait_s, retry) from None


def _promote(st, source: Path, file: str) -> dict[str, object]:
    """The copy inside the task-store gate; the sweep and the commit after it, outside."""
    with GATE.inside():
        if source.is_symlink():
            # A link would publish bytes from outside returns/.
            raise ValueError(f"{file} is a symlink, not a blob a run returned; "
                             "promote_blob copies returns/ files only")
        sha = source.name[5:69]
        size = source.stat().st_size
        cap = min(_STAGE_BLOB_MAX_BYTES, st.settings.staging_max_bytes)
        if size > cap:
            raise ValueError(
                f"{file} is {size} bytes; a staged blob is at most {cap} bytes "
                f"(the {_STAGE_BLOB_MAX_BYTES} byte blob cap, and this server's "
                f"staging store holds {st.settings.staging_max_bytes} bytes in "
                "all). Take a prefix with the run's return.max_bytes, or split "
                "the buffer")
        final = _own_blob(st, sha)
        copied = not final.is_file()
        if copied:
            nbytes = _copy_into(source, final, sha,
                                "nothing was staged. Run again to get a fresh return")
        else:
            try:
                os.utime(final, None)           # a hit refreshes the LRU clock
            except OSError:
                pass
            nbytes = final.stat().st_size
    if copied:
        # Forced: the cooldown let back-to-back promotions overfill the store.
        # The sweep names what it evicted, so no look after it, which a busy gate would fail.
        evicted = []
        _gc_blob_stores(st, force=True, evicted=evicted)
        if _rel(st, str(final)) in evicted:
            raise _evicted_at_once(f"the {nbytes} byte copy of {file}",
                                   "nothing was staged: call promote_blob again")
    # A hit commits too: it heals an earlier commit that failed.
    return {"file": _staged_relpath(sha), "sha256": sha, "bytes": nbytes,
            **_commit_staging(st, "promote_blob", final)}
