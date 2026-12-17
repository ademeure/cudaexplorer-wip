"""Per-architecture shard cache for the prediction-conditioned floors.

``pred_floors.pkl`` and ``pred_floors_joint_v8.pkl`` (~12.8M entries each)
dominate Scheduler construction, yet a Scheduler reads only keys carrying its
own arch, so this module caches content-addressed per-arch slices under
$SASS_SCHED_CACHE (default ~/.cache/sass_sched/floor_shards), named by a
blake2b of the physical artifact. The cache is disposable. Sharding fails
closed: an artifact with a table of unknown key shape is served whole.
Slices-only bundles (DATA.md) load the arch's pinned slice directly, trusted
by a holding bundle stamp or hashed once against its pin; an unlisted arch
refuses by name. A full bundle that keeps the pinned slices under slim/
builds a missing shard from the arch's slice rather than the whole file, but
only when the full file is the pinned artifact the slice was cut from
(``_slice_of_pinned_full``); otherwise the whole file loads as before.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import artifact_io
from contextlib import contextmanager
from contextvars import ContextVar, copy_context


_DIAGNOSTIC = ContextVar("sass_scheduler_diagnostic", default=None)
_ACTIVITY = ContextVar("sass_scheduler_activity", default=None)


@contextmanager
def diagnostic_scope(callback=None, *, activity=None):
    """Route warnings and observe writes; omitted callbacks inherit the scope."""
    token = _DIAGNOSTIC.set(callback) if callback is not None else None
    observed = _ACTIVITY.set(activity) if activity is not None else None
    try:
        yield
    finally:
        if observed is not None:
            _ACTIVITY.reset(observed)
        if token is not None:
            _DIAGNOSTIC.reset(token)


def _note_activity():
    notify = _ACTIVITY.get()
    if notify is not None:
        notify()


def diagnostic_write(message):
    """Write original standalone bytes or deliver one warning without its newline."""
    if message:
        _note_activity()
    callback = _DIAGNOSTIC.get()
    if callback is None:
        sys.stderr.write(message)
    else:
        callback(message[:-1] if message.endswith("\n") else message)



__all__ = ["load_sharded", "shard_for_arch", "slim_arches", "cache_dir", "SHARD_VERSION",
           "floor_stamp", "floors_present", "slices_only", "verify_slice",
           "SLICES_SHARD_VERSION", "unslice", "same_shard"]

# Bump when the shard layout or the slicing predicate changes. A full bundle
# builds its shards from the pinned slices only while this equals
# SLICES_SHARD_VERSION, so a bump turns that off until the slices are re-cut
# and re-pinned (bundle_pins.py --write-slim) and SLICES_SHARD_VERSION follows.
SHARD_VERSION = 1
#: The SHARD_VERSION the slices pinned in bundle_pins.json were cut at.
SLICES_SHARD_VERSION = 1

# Below this size slicing is not worth it (test bundles are kilobytes), and the
# plain path behaves exactly as before this module existed.
SHARD_MIN_BYTES = 16 << 20

# tier tables keyed (key_tuple, our_prediction), arch at key[0][0] (mine_pred_floors.py)
TIERS_NESTED = frozenset(("predq", "pred11q"))

# Tier tables keyed by the context tuple itself -- arch is ``key[0]``.
TIERS_FLAT = frozenset(("cellq", "cell11q", "midq", "coarseq",
                        "winmidq", "wincoarseq"))

# Non-table members carried through verbatim.
PASSTHROUGH = frozenset(("eps", "policy_eps", "min_n", "_meta"))

#: (path, stat key of the file read, arch) -> (shard, (the file read, its size, its digest)) for a
#: whole artifact's shard, (shard,) for a trusted slice. The stamp is made at each return
#: (artifact_io.stamp_of), because its paths are written relative to the roots this process has then.
_MEM: dict[tuple, tuple] = {}
_MEM_ARCH_LRU: list[str] = []  # least-recently-used arch first
_MEM_LOCK = threading.Lock()  # guards the LRU list + eviction sweep
_WARNED: set[str] = set()


def _mem_arch_cap() -> int:
    """SASS_SCHED_MEM_ARCHES: how many arches' shards stay memoized (0 =
    unbounded, the default); multi-arch servers cap it (1-2.5 GB per arch)."""
    try:
        return int(os.environ.get("SASS_SCHED_MEM_ARCHES", "0") or 0)
    except ValueError:
        return 0


def _mem_remember(arch: str) -> None:
    """Mark ``arch`` most recently used and evict whole arches past the cap.
    Only the memo reference drops; a Scheduler keeps its own tables."""
    # locked: serve.py handlers interleave membership tests and removes
    with _MEM_LOCK:
        if arch in _MEM_ARCH_LRU:
            _MEM_ARCH_LRU.remove(arch)
        _MEM_ARCH_LRU.append(arch)
        cap = _mem_arch_cap()
        if cap <= 0:
            return
        while len(_MEM_ARCH_LRU) > cap:
            victim = _MEM_ARCH_LRU.pop(0)
            dropped = [k for k in _MEM if k[-1] == victim]
            for k in dropped:
                _MEM.pop(k, None)
            if dropped:
                _note(f"evicted {victim} floor shards from memory "
                      f"(LRU, SASS_SCHED_MEM_ARCHES={cap})")


def quiet() -> bool:
    """``SASS_SCHED_QUIET`` set: no operator lines at all."""
    return os.environ.get("SASS_SCHED_QUIET", "") not in ("", "0")


def operator_stream():
    """Where an operator line goes: sys.stderr, unless it names its own
    ``operator_stream`` (KernelBox's recording router, so operator lines stay
    out of agent logs). Read per write."""
    err = sys.stderr
    return getattr(err, "operator_stream", None) or err


def operator_line(message: str) -> None:
    """One ``sass_sched: ...`` operator line (fast-load marker, timing,
    progress). Warnings an agent must read are plain stderr prints instead."""
    if not quiet():
        target = operator_stream()
        if target is sys.stderr:
            _note_activity()
        print(f"sass_sched: {message}", file=target, flush=True)


_quiet = quiet
_note = operator_line
def cache_dir() -> Path:
    """Where shards live.  ``SASS_SCHED_CACHE`` overrides."""
    override = os.environ.get("SASS_SCHED_CACHE")
    if override:
        return Path(os.path.expanduser(override))
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(base) / "sass_sched" / "floor_shards"


def _arch_of(tier: str, key: Any) -> Any:
    return key[0][0] if tier in TIERS_NESTED else key[0]


def shard_for_arch(obj: dict, arch: str) -> Optional[dict]:
    """The ``arch`` slice of a pred-floors mapping, or None for an unknown shape."""
    if not isinstance(obj, dict):
        return None
    out: dict[str, Any] = {}
    for name, value in obj.items():
        if name in PASSTHROUGH or not isinstance(value, dict):
            out[name] = value
            continue
        if name not in TIERS_NESTED and name not in TIERS_FLAT:
            return None        # unknown table: refuse to slice it away
        out[name] = {k: v for k, v in value.items()
                     if _arch_of(name, k) == arch}
    return out


class _Heartbeat:
    """Report progress during a slow load (a silent minute looks hung); armed
    only on the cache-miss path."""

    def __init__(self, label: str, first: float = 10.0, every: float = 15.0):
        self.label, self.first, self.every = label, first, every
        self.t0 = time.time()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def __enter__(self):
        if not _quiet():
            context = copy_context()
            self._thread = threading.Thread(
                target=context.run, args=(self._run,), daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:
        wait = self.first
        while not self._stop.wait(wait):
            _note(f"... still {self.label} "
                  f"({time.time() - self.t0:.0f}s elapsed)")
            wait = self.every

    def __exit__(self, *_exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return False


def _prune_stale(directory: Path, prefix: str, keep: str, arch: str) -> None:
    """Drop earlier generations of the same logical artifact/arch."""
    try:
        entries = list(directory.iterdir())
    except OSError:
        return
    for entry in entries:
        name = entry.name
        stem = name[:-4] if name.endswith(".zst") else name
        if (name.startswith(f"{prefix}.") and stem.endswith(f".{arch}.pkl")
                and name != keep):
            try:
                entry.unlink()
            except OSError:
                pass


def slim_arches(obj: Any) -> Optional[list]:
    """The arches a slim pred-floors artifact carries, or None for a full one."""
    meta = obj.get("_meta") if isinstance(obj, dict) else None
    arches = meta.get("slim_arches") if isinstance(meta, dict) else None
    return list(arches) if arches else None


def _same_floors(stamp, expect) -> bool:
    """Whether ``stamp``, the floor_stamp of the bytes a load read, names the
    bytes of ``expect``, the stamp the Tables were built against: the same
    size and the same digest. The two paths are left out, because rooted_path
    writes them relative to the roots of the moment, and SASS_SCHED_DATA may
    name the bundle when the Tables are built and not when they first load
    their floors. A stamp without a digest (a file that could not be read, or
    one that changed while it was hashed) matches nothing."""
    return (len(stamp) == 4 and len(expect) == 4 and stamp[3] is not None
            and tuple(stamp[2:]) == tuple(expect[2:]))


def load_sharded(path: str, arch: str, expect=None) -> Any:
    """Load the ``arch`` slice of a pred-floors artifact. A slim artifact
    refuses other arches (missing entries would read as "no floor"); in a
    slices-only bundle the arch's pinned slice is loaded instead. ``expect``:
    a ``floor_stamp`` whose bytes the bytes read must be (_same_floors), else
    ArtifactError; the stamp compared is that of those very bytes, so a file
    changed and changed back meanwhile is still seen."""
    # refuse an unlisted arch before the slow load
    listing = _listing(path)
    listed = _listed_arches(listing)
    if listed is not None and arch not in listed:
        _refuse_slim(path, arch, listed, listing)
    src = _trusted_slice(path, arch)
    obj, stamp = (_load_slice(src[0], src[1], src[2], arch, path) if src
                  else _load_sharded(path, arch))
    if expect is not None and not _same_floors(stamp, expect):
        raise artifact_io.ArtifactError(
            f"prediction floors changed after table construction: {path}")
    have = slim_arches(obj)
    if have is not None and arch not in have:
        _refuse_slim(path, arch, have, listing)
    return obj


def _listing(path: str) -> Optional[dict]:
    """The SLIM.json beside ``path`` (a dict), or None."""
    import json
    listing = os.path.join(os.path.dirname(os.path.abspath(path)), "SLIM.json")
    # never open an absent listing: the compat gate's audit hook binds every
    # opened bundle path
    if not os.path.lexists(listing):
        return None
    try:
        with open(listing) as f:
            got = json.load(f)
    except (OSError, ValueError):
        return None
    return got if isinstance(got, dict) else None


def _listed_arches(listing: Optional[dict]) -> Optional[list]:
    try:
        return list(listing.get("arches") or []) or None
    except (AttributeError, TypeError):
        return None


def _fleet_order(arches) -> list:
    """``arches`` in fleet order (rsi_core.arches), else as sorted."""
    try:
        from rsi_core.arches import ALL_ARCHS
    except ImportError:
        return sorted(arches)
    rank = {a: i for i, a in enumerate(ALL_ARCHS)}
    return sorted(arches, key=lambda a: (rank.get(a, len(rank)), a))


def _refuse_slim(path: str, arch: str, have, listing: Optional[dict] = None) -> None:
    listing = listing or {}
    package = listing.get("package")
    if isinstance(package, str) and package:
        # worded as KernelBox's and the studio's package refusals
        raise artifact_io.ArtifactError(
            f"{arch} is not in the {package} package (its scheduler bundle ships "
            f"{', '.join(_fleet_order(have))}); deploy the full package for every arch")
    raise artifact_io.ArtifactError(
        f"{path} is a slim scheduler bundle for {', '.join(have)}; {arch} "
        "needs its own scheduler tables. Check your target and scheduler directory. See docs/assembler.md.")


# -- slices-only bundles ------------------------------------------------------

def _bundle_pins():
    import bundle_pins          # tools/stall, beside this module
    return bundle_pins


_HASHED: dict[tuple, str] = {}     # (stat key, algo) -> hex digest


def _file_digest(path, algo: str, key) -> str:
    """The ``sha256`` or ``md5`` of the bundle file whose stat key is ``key``
    (the one the caller verified), memoized in process by that key. The bytes
    are read from one descriptor whose fstat must be ``key``, so a path that
    names another file while it is hashed raises instead of vouching for it."""
    got = _HASHED.get((key, algo))
    if got:
        return got
    digest = hashlib.new(algo)
    with open(path, "rb") as f:
        if artifact_io._stat_key(os.fstat(f.fileno())) != key:
            raise artifact_io.ArtifactError(f"{path} is not the file that was verified")
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
        if artifact_io._stat_key(os.fstat(f.fileno())) != key:
            raise artifact_io.ArtifactError(f"{path} changed while it was hashed")
    _HASHED[(key, algo)] = digest.hexdigest()
    return _HASHED[(key, algo)]


def _slices_bundle(path) -> Optional[tuple]:
    """(bundle_pins, pins, bundle dir, big name) when ``path`` names a sliced
    artifact (or its same_as alias) of a slices-only bundle, else None."""
    path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    listing = _listing(path)
    if not listing or listing.get("layout") != "slices":
        return None
    bp = _bundle_pins()
    name = os.path.basename(path)
    name = name[:-4] if name.endswith(".zst") else name
    pins = bp.load()
    if name not in pins.get("artifacts", {}):
        return None
    big = bp.slim_covers(pins, name)
    return None if big is None else (bp, pins, os.path.dirname(path), big)


def slices_only(path) -> bool:
    """Is ``path`` a pinned floor artifact of a slices-only bundle?"""
    return _slices_bundle(path) is not None


def floors_present(path) -> bool:
    """Presence of a floor artifact: the file (raw or .zst) or its slices."""
    return artifact_io.exists(path) or slices_only(path)


def _trusted_slice(path, arch: str) -> Optional[tuple]:
    """(slice path, pinned sha256, stat key when trusted) when ``path``'s bundle
    is slices-only and lists ``arch``, else None. The slice is hashed once per
    process and stat key; bundle_pins' holding stamp is not trusted for it,
    because it binds only size and mtime. A missing or wrong slice, or slices
    cut from another full artifact, raises. The decode checks the stat key, so
    a swapped file is never the one decoded."""
    found = _slices_bundle(path)
    if found is None:
        return None
    bp, pins, ddir, big = found
    if arch not in (_listed_arches(_listing(os.path.join(ddir, big))) or ()):
        return None                  # load_sharded refuses it by name
    return _pinned_slice(bp, pins, ddir, big, arch,
                         f"tools/stall/bundle_pins.py --check --data-dir {ddir}")


def _pinned_slice(bp, pins, ddir: str, big: str, arch: str, fix) -> tuple:
    """(slice path, pinned sha256, stat key) of ``big``'s pinned ``arch`` slice
    under ``ddir``/slim, hashed once per process and stat key. No pin, pins
    that are not of the pinned full artifact, or a missing or wrong slice
    raises, naming ``fix`` for a slices-only bundle (None for a full one)."""
    want = ((pins["slim"].get(big) or {}).get("arches") or {}).get(arch, {}).get("sha256")
    sp = bp.slice_path(ddir, big, arch)
    if not want:
        raise artifact_io.ArtifactError(
            f"{ddir} lists {arch} but bundle_pins.json pins no {big} slice for it: {fix}")
    stale = bp.slim_stale(pins, big)
    if stale:
        raise artifact_io.ArtifactError(f"{ddir}: {stale}")
    try:
        key = artifact_io._stat_key(os.stat(sp))
    except OSError:
        raise artifact_io.ArtifactError(f"{sp} is missing" + (
            f" from the slices-only bundle: {fix}" if fix else "")) from None
    if _file_digest(sp, "sha256", key) != want:
        raise artifact_io.ArtifactError(f"{sp} is not its pinned slice (sha256)" + (
            f": {fix}" if fix else ""))
    if artifact_io._stat_key(os.stat(sp)) != key:
        raise artifact_io.ArtifactError(f"{sp} changed while it was verified" + (
            f": {fix}" if fix else ""))
    return sp, want, key


def _shard_name(prefix: str, full_digest: str, arch: str) -> str:
    # stored compressed: ~4x smaller for ~0.1 s, and the disk runs near full
    return f"{prefix}.v{SHARD_VERSION}-{full_digest[:24]}.{arch}.pkl.zst"


def shard_name(path, arch: str) -> Optional[str]:
    """The name of the shard ``load_sharded(path, arch)`` reads or writes in ``cache_dir()``, from
    the digest of the file's bytes now; None when there is no file to name or it changed while it
    was hashed. A file below SHARD_MIN_BYTES, or one the loader serves whole, has a name but no
    shard."""
    try:
        physical = artifact_io.resolve(path)
        _ident, full_digest = artifact_io.content_digest_keyed(physical)
    except (OSError, artifact_io.ArtifactError):
        return None
    return _shard_name(physical.name, full_digest, arch)


def floor_stamp(path, arch: str):
    """Content identity of what ``load_sharded(path, arch)`` reads: the pinned
    slice sha256, else artifact_io.rooted_stamp. Its paths are written relative
    to their root, so the fast-load key that holds it (sass_sched.api.input_stamp)
    is the same for another root's copy of the same bytes. A Tables' check of
    its floors at their first load compares the bytes alone (_same_floors)."""
    got = _trusted_slice(path, arch)
    if got is None:
        from rsi_core import arches

        canon = arches.canonical_arch(arch, alias=True)
        if canon and canon != arch:
            got = _trusted_slice(path, canon)
    if got is None:
        return artifact_io.rooted_stamp(path)
    return _slice_stamp(path, got[0], got[1], got[2])


def _slice_stamp(path, slice_path: str, sha: str, ident) -> tuple:
    return (artifact_io.rooted_path(path),
            artifact_io.rooted_path(os.path.realpath(slice_path)), ident[2], "sha256:" + sha)


def slice_guard_paths(path, arch: str) -> list[str]:
    """Paths whose stat/symlink identity backs ``floor_stamp(path, arch)``."""
    from rsi_core import arches

    abs_path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    canon = arches.canonical_arch(arch, alias=True) or arch
    ddir = os.path.dirname(abs_path)
    out = [abs_path, os.path.join(ddir, "SLIM.json")]
    found = _slices_bundle(abs_path)
    if found is not None:
        bp, _pins, s_ddir, big = found
        out.append(str(bp.PINS))
        for a in dict.fromkeys((arch, canon)):
            out.append(str(bp.slice_path(s_ddir, big, a)))
    try:
        resolved = str(artifact_io.resolve(abs_path))
    except (OSError, artifact_io.ArtifactError):
        zst = f"{abs_path}.zst"
        resolved = zst if os.path.lexists(zst) else None
    if resolved:
        out.append(resolved)
    return list(dict.fromkeys(out))


def _load_slice(slice_path: str, sha: str, ident, arch: str, label) -> tuple:
    """(a trusted slice, its floor_stamp), memoized by stat key; refused when
    the decoded file is not the trusted one."""
    memo = (os.path.realpath(slice_path), ident, arch)
    hit = _MEM.get(memo)
    if hit is not None:
        _mem_remember(arch)
        return hit[0], _slice_stamp(label, slice_path, sha, ident)
    started = time.time()
    obj = _decode_slice(slice_path, ident, arch)
    if os.environ.get("SASS_SCHED_SHARD_VERIFY", "") not in ("", "0"):
        if artifact_io.exists(label):
            verify_slice(label, obj, arch)
        else:
            _note(f"shard verify: no full {os.path.basename(str(label))} beside the "
                  f"slices-only bundle; {arch} slice taken by its pin")
    took = time.time() - started
    if took > 3.0:
        _note(f"loaded the {arch} floor slice in {took:.1f}s")
    _MEM[memo] = (obj,)
    _mem_remember(arch)
    return obj, _slice_stamp(label, slice_path, sha, ident)


def _decode_slice(slice_path: str, ident, arch: str) -> dict:
    """The verified slice's object, refused when the file decoded is not the
    one verified (``ident``, its stat key, which the read itself reports) or
    carries another arch."""
    seen = []
    obj = artifact_io.load_pickle(slice_path, seen=seen)
    if seen != [ident]:
        raise artifact_io.ArtifactError(
            f"{slice_path} changed between its verification and its load")
    if slim_arches(obj) != [arch]:
        raise artifact_io.ArtifactError(
            f"{slice_path} carries {slim_arches(obj)}, not the {arch} slice")
    return obj


#: What bundle_pins.write_slim appends to a slice's ``_meta``, in this order.
#: The rest of it, and every other member, is ``shard_for_arch`` of the full artifact.
SLICE_META = ("slim_arches", "slim_of")


def unslice(obj: dict, arch: str, big: str, md5: str) -> Optional[str]:
    """Put back the ``_meta`` of ``obj``, ``big``'s ``arch`` slice (changed in
    place), as the full artifact's: the keys write_slim appended go. -> None,
    else why that cannot be done exactly. A slim key the full ``_meta`` already
    held cannot always be seen here, so write_slim refuses to cut a slice this
    does not turn back into the full artifact's shard (``same_shard``)."""
    meta = obj.get("_meta")
    if not isinstance(meta, dict) or tuple(meta)[-2:] != SLICE_META:
        return "its _meta does not end with the keys --write-slim appends"
    if meta["slim_arches"] != [arch] or meta["slim_of"] != {"name": big, "md5": md5}:
        return "its _meta does not name this arch and the pinned full artifact"
    rest = {k: meta[k] for k in tuple(meta)[:-2]}
    if not rest:
        # write_slim cuts a full _meta that is missing, None or {} to the same slice
        return "the full artifact's _meta was empty, which a slice cannot restore"
    obj["_meta"] = rest              # its place in the key order is the full file's
    return None


def same_shard(a, b) -> bool:
    """Whether ``a`` and ``b`` are the same shard: equal, with the same key
    order and the same ``_meta`` type and key order."""
    ma, mb = a.get("_meta"), b.get("_meta")
    return (a == b and list(a) == list(b) and type(ma) is type(mb)
            and (not isinstance(ma, dict) or list(ma) == list(mb)))


def _slice_of_pinned_full(path, physical: Path, ident, arch: str) -> Optional[tuple]:
    """(shard, slice path) on a full bundle's shard-cache miss: the arch's
    pinned slice with its ``_meta`` put back as the full artifact's, so it
    equals ``shard_for_arch`` of the whole file. None, and the whole file
    loads, unless SHARD_VERSION is the slices', there is no SLIM.json,
    bundle_pins pins a slice of this artifact (or its same_as name) for
    ``arch``, the slice is present and its pin (hashed: a full bundle's stamp
    records no slice), the pins agree, and the file at ``path`` is the pinned
    full artifact the slice was cut from. The last is proved every time by
    the md5 of the file ``ident`` names, never by a stamp, which binds only
    size and mtime, because ``slim_stale`` only checks the pins against each
    other."""
    if SHARD_VERSION != SLICES_SHARD_VERSION:
        return None                  # the pinned slices are another version's shards
    bp = _bundle_pins()
    name = physical.name
    ddir = os.path.dirname(os.path.abspath(os.fspath(physical)))
    if os.path.lexists(os.path.join(ddir, bp.SLIM_FILE)):
        return None                  # slim and slices-only bundles load as before
    try:
        pins = bp.load()
        big = bp.slim_covers(pins, name) if name in pins.get("artifacts", {}) else None
        want = bp.resolve(pins, name) if big else None
        pinned = big and ((pins["slim"][big].get("arches") or {}).get(arch) or {}).get("sha256")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if not pinned or not os.path.isfile(bp.slice_path(ddir, big, arch)):
        return None                  # no slice of it for this arch: the usual full bundle
    try:
        if physical.stat().st_size != want["bytes"]:
            raise artifact_io.ArtifactError(f"{physical} is not the pinned {big} (size)")
        sp, _sha, key = _pinned_slice(bp, pins, ddir, big, arch, None)
        if _file_digest(physical, "md5", ident) != want["md5"]:
            raise artifact_io.ArtifactError(
                f"{physical} is not the pinned {big} its slices were cut from (md5)")
        if artifact_io._stat_key(physical.stat()) != ident:
            raise artifact_io.ArtifactError(f"{physical} changed while it was verified")
        obj = _decode_slice(sp, key, arch)
        if artifact_io._stat_key(physical.stat()) != ident:
            raise artifact_io.ArtifactError(f"{physical} changed while its slice was read")
    except (artifact_io.ArtifactError, OSError, KeyError, TypeError, ValueError) as exc:
        _note(f"{exc!s}; loading {name} whole")
        return None
    why = unslice(obj, arch, big, want["md5"])
    if why:
        _note(f"{os.path.basename(sp)}: {why}; loading {name} whole")
        return None
    return obj, sp


def verify_slice(full_path, slice_obj: dict, arch: str) -> bool:
    """Assert ``slice_obj`` equals the full artifact's ``arch`` shard (``_meta``
    aside)."""
    shard = shard_for_arch(artifact_io.load_pickle(full_path), arch)
    assert shard is not None, f"{full_path}: not a shape floor_shards can slice"
    assert set(slice_obj) - {"_meta"} == set(shard) - {"_meta"}, (
        f"{full_path} [{arch}]: tables differ "
        f"({sorted(set(slice_obj) ^ set(shard))})")
    for name, value in shard.items():
        if name != "_meta":
            assert slice_obj[name] == value, (
                f"{full_path}: {name} slice mismatch for {arch} "
                f"({len(slice_obj[name]) if isinstance(slice_obj[name], dict) else '-'} vs "
                f"{len(value) if isinstance(value, dict) else '-'})")
    _note(f"slice verify OK for {os.path.basename(str(full_path))} [{arch}]")
    return True


class _Changed(Exception):
    """The file changed between its digest and its read."""


def _load_sharded(path: str, arch: str) -> tuple:
    """``load_sharded`` without the slim check, as (object, its floor_stamp);
    the whole artifact whenever sharding is off, unsupported or the cache
    unwritable. The stamp, the memo key and the shard's name all come from
    the digest of the file the bytes were read from: when the read reports
    another file than the digest's, the load starts again once from the new
    file's digest, then refuses."""
    try:
        return _load_sharded_once(path, arch)
    except _Changed:
        pass
    try:
        return _load_sharded_once(path, arch)
    except _Changed:
        raise artifact_io.ArtifactError(
            f"prediction floors changed while loading: {path}") from None


def _load_sharded_once(path: str, arch: str) -> tuple:
    physical = artifact_io.resolve(path)
    try:
        # the full stat key: a rewrite keeping size and mtime is another floor
        now = artifact_io._stat_key(physical.stat())
    except OSError:
        now = None
    hit = _MEM.get((os.fspath(physical), now, arch))
    if hit is not None:
        _mem_remember(arch)
        return hit[0], artifact_io.stamp_of(path, *hit[1])

    try:
        ident, full_digest = artifact_io.content_digest_keyed(physical)
    except OSError:
        # no file (the read says so in its own words), or one that changed while it was
        # hashed: no stamp names these bytes, so an ``expect`` refuses them
        return artifact_io.load_pickle(path), (str(path), "unnamed")
    # floor_stamp's for a whole artifact (artifact_io.rooted_stamp), from these very bytes
    read = (physical, ident[2], full_digest)
    stamp = artifact_io.stamp_of(path, *read)
    memo = (os.fspath(physical), ident, arch)

    def keep(obj):
        _MEM[memo] = (obj, read)
        _mem_remember(arch)
        return obj, stamp

    def whole():
        try:
            if artifact_io._stat_key(physical.stat()) != ident:
                raise _Changed()         # before the slow read: start again from the new file
        except OSError:
            pass                         # the read says what is missing
        seen = []
        obj = artifact_io.load_pickle(path, seen=seen)
        if seen != [ident]:
            raise _Changed()
        return obj

    if os.environ.get("SASS_SCHED_NO_SHARD", "") not in ("", "0"):
        return whole(), stamp
    verify = os.environ.get("SASS_SCHED_SHARD_VERIFY", "") not in ("", "0")

    if ident[2] < SHARD_MIN_BYTES and not verify:
        return whole(), stamp
    directory = cache_dir()
    prefix = physical.name
    name = _shard_name(prefix, full_digest, arch)
    shard_path = directory / name

    if shard_path.is_file() and not verify:
        started = time.time()
        try:
            obj = artifact_io.load_pickle(shard_path)
        except (artifact_io.ArtifactError, OSError) as exc:
            _note(f"floor shard {name} unusable ({exc}); rebuilding")
        else:
            took = time.time() - started
            if took > 3.0:
                _note(f"loaded {arch} floors from cache in {took:.1f}s")
            return keep(obj)

    # -- miss: the slow path, paid once per artifact generation ---------
    _note(f"building the {arch} floor-shard cache from {prefix} "
          f"(one-time per artifact; expect tens of seconds, longer on a "
          f"busy box) ...")
    started = time.time()
    full = None
    with _Heartbeat(f"reading {prefix}"):
        # the arch's pinned slice when the full file is the one it was cut from
        # (~30 MB against ~750 MB); it feeds the cache as a whole-file build does
        sliced = _slice_of_pinned_full(path, physical, ident, arch)
        if sliced is None:
            full = whole()
    shard = sliced[0] if sliced else shard_for_arch(full, arch)
    if shard is None:
        if prefix not in _WARNED:
            _WARNED.add(prefix)
            _note(f"{prefix} carries an unrecognized floor table; serving it "
                  f"whole (no shard cache). Teach floor_shards.py the new "
                  f"tier to get the fast path back.")
        return keep(full)

    if verify:
        if full is None:
            # the slice must be the whole file's shard, _meta and key order too
            full = whole()
            expect = shard_for_arch(full, arch)
            assert same_shard(shard, expect), (
                f"{os.path.basename(sliced[1])} is not the {arch} shard of {prefix} "
                f"(differs in {sorted(k for k in expect if shard.get(k) != expect[k])})")
        _verify_shard(full, shard, arch, prefix)

    try:
        directory.mkdir(parents=True, exist_ok=True)
        artifact_io.dump_pickle_atomic(shard, shard_path)
        _prune_stale(directory, prefix, name, arch)
    except OSError as exc:
        _note(f"could not write the floor-shard cache ({exc}); every process "
              f"will {'build it from the slice again' if sliced else 'pay the full load'}")

    kept = sum(len(v) for v in shard.values() if isinstance(v, dict))
    if sliced is not None:
        _note(f"{arch} floor shard of {prefix} ready in {time.time() - started:.1f}s "
              f"from its pinned slice {os.path.basename(sliced[1])} ({kept:,} entries)")
    else:
        total = sum(len(v) for v in full.values() if isinstance(v, dict))
        _note(f"{arch} floor shard ready in {time.time() - started:.1f}s "
              f"({kept:,} of {total:,} entries; the rest belong to other "
              f"architectures)")
    return keep(shard)


def _verify_shard(full: dict, shard: dict, arch: str, label: str) -> None:
    """SASS_SCHED_SHARD_VERIFY=1: prove the slice agrees with the full table on
    every key carrying ``arch`` and holds nothing else."""
    for name, value in full.items():
        if name in PASSTHROUGH or not isinstance(value, dict):
            assert shard[name] == value, f"{label}: {name} passthrough differs"
            continue
        expect = {k: v for k, v in value.items() if _arch_of(name, k) == arch}
        assert shard[name] == expect, (
            f"{label}: {name} shard mismatch for {arch} "
            f"({len(shard[name])} vs {len(expect)})")
    _note(f"shard verify OK for {label} [{arch}]")
