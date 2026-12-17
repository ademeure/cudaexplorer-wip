"""The default verifier's identity, which an nvidia_mimicry verified record is bound to (verdict.py). Coarse
and fail-closed: the verifier's trees and binaries by content, the scheduler bundle as bundle_pins.json
pins it, every environment knob the deciding code reads (env_tuple), the interpreter, and the
third-party packages by their site directories' RECORDs (_installed); any part failing gives no
identity. A record is written only while every input is older than this process (_stale_process). An
image may bake the digests (identity_bake); a same-size rewrite that restores the old mtime then reads as
the baked bytes. The trees are walked once per process under a file watch (identity_watch.py), which each
later identity drains instead of walking them again, and a backstop walk at least every BACKSTOP_S
seconds of use checks the watch."""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import threading
import time

from rsi_core import identity as _rsi_identity
from rsi_core import treewalk as _treewalk
from rsi_core.idwalk import Unusable as _Unusable
from rsi_core.io import atomic_write_json, atomic_write_text

# nvdisasm reads an environment nobody here can list, so every variable under these prefixes counts
CHILD_PREFIXES = ("CUDA_", "NVDISASM")
# what the Rust binaries read, pinned against their sources
# (test_the_binary_knobs_are_what_the_rust_reads)
BINARY_ENV = frozenset((
    "CORPUS_BUILD_DIR", "CUDA_EDIT_CACHE_DIR", "CUDA_EDIT_LINEMAP_PROBE_MIN", "NVDISASM",
    "NVDISASM_MEM_CAP", "NVFS_DIR", "NVFS_REAL_NVDISASM", "NVFS_SO", "REGEN_CANON_CACHE",
    "REGEN_CANON_CACHE_VERIFY", "REGEN_CANON_NO_CACHE", "SASS_ASM_STATS", "SASS_ASM_TRACE",
    "SASS_REPAIR_DEBUG", "SCHEMA_DECODE_FIELD_ANCHOR", "SM_MODEL_CONFIGS",
    "SYNTH_ORACLE_IDLE_EXIT_S"))
# what the Rust sources read that is no verdict input: build time, tests, benches, fuzzers, a thread
# count
BINARY_ENV_EXEMPT = frozenset((
    "CARGO_CFG_TARGET_ARCH", "CARGO_CFG_TARGET_POINTER_WIDTH", "CC", "FUZZ_ITERS", "FUZZ_OUT",
    # cudaparsers/ffi/build.rs: where cargo puts the crate and the build script's output
    "CARGO_MANIFEST_DIR", "OUT_DIR",
    "FUZZ_TRACE", "BULKBENCH_ARCH", "NVBULK_TRACE", "CORPUS_INDEX_TEST_MEMBERS",
    "REGEN_TEST_REQUIRE_ALL", "CORPUS_INDEX_THREADS", "HOME", "PATH", "XDG_CACHE_HOME",
    # the fuzz targets' schema and the sass template test's binary (the engine epoch)
    "SASS_FUZZ_SCHEMA", "SASS_TEMPLATE_TEST_BIN"))
# knobs naming a tree, bundle or binary that is hashed by content as resolved: their spelling is not an
# input
LOCATORS = frozenset((
    "SASS_ISA_ROOT", "NVSP_DIR", "KBOX_SASS_ASSEMBLER_DIR", "SASS_ISA_TOOLS", "SASS_ISA_STALL",
    "SASS_SCHED_DATA", "SASS_RW_SYNTH_DIR", "SASS_SCHED_SMMODEL_DATA", "CUDA_EDIT", "NVDISASM",
    "NVFS_REAL_NVDISASM", "NVFS_SO", "NVFS_DIR", "SASS_SERVE_BIN", "SASS_BIN",
    "KERNELBOX_DIR", "RSI_CORE_DIR", "SYNTH_SASS_BIN", "SYNTH_ROOT", "NVDISASM_WARM",
    # where `make sass-pinned` copies the engine from; the copy is checked by sha256 and the binary
    # hashed as resolved
    "SASS_PINNED_FROM",
    # the native walk libraries and the Rust scheduler's, which enter by content (binaries_spelled)
    "SASS_NATIVE_WALK_LIB", "VB_NATIVE_LIB", "SASSRW_NATIVE_LIB", "SASS_SCHED_RS_NATIVE_LIB"))
# knobs that only change how fast the deciding code reaches the same bytes (the repair
# speedups, proven byte-identical by their harness), or how many nvdisasm runs go at once and how much
# memory a run may take: a run past its bound fails, and a failed check records nothing verified. A knob
# that can change any output never goes here. A person's serve sets the last two after the solver imports
# (serve/personal_backend.py), so naming them refused every verdict there.
SPEED_ONLY = frozenset(("SASS_REPAIR_REUSE", "SASS_REPAIR_RESUME_WALK", "SASS_REPAIR_MEMO",
                        "NVDISASM_SLOTS", "RSI_MEMORY_MAX",
                        # which directory holds the admission lock files a run waits on: a person's
                        # serve points it at its own after the solver imports (toolbox.confine_workspace)
                        "NVDISASM_SLOT_DIR",
                        # whether the identity's trees are watched or walked every call: the same identity
                        "KBOX_IDENTITY_WATCH",
                        # whether rsi_core.identity walks and hashes the trees in libidwalk or in Python,
                        # and which libidwalk: the same entries and digests (core/tests/test_idwalk_native.py)
                        "RSI_IDWALK_NATIVE",  # LEGACY
                        "RSI_IDWALK_LIB"))
# knobs code outside the trees reads to change what the verifier's modules load
# (regflow_edge.load_rw_tiers)
OUTSIDE_READS = frozenset(("SASS_RW_LEARNED", "SASS_RW_SYNTH"))
# a schema knob: by content, with every sidecar file beside it
FILE_KNOBS = frozenset(("SASS_ISA_SCHEMA",))
# names that only locate binaries, files, trees, caches or sockets, which enter by content
RESOLUTION_ONLY = frozenset((
    "PATH", "HOME", "XDG_CACHE_HOME", "TMPDIR", "NVFS_CACHE_HOME", "PWD",
    "OLDPWD", "USER", "LOGNAME", "SHELL", "XDG_RUNTIME_DIR",
    # every verifier module must come from the hashed trees (loaded_from_roots), so module paths need not
    # agree
    "PYTHONPATH", "VIRTUAL_ENV", "LD_LIBRARY_PATH", "LD_PRELOAD",
    # an image's baked digests: a cache, each entry bound to its file's size and mtime
    "KBOX_IDENTITY_BAKED",
    # sass_sched's file-digest memo location (artifact_io), each entry bound to its file's stat key
    "SASS_SCHED_DIGEST_DIR",
    # rsi_core.identity's file-digest memo location, each entry bound to its file's full stat
    "RSI_IDENTITY_DIR",
    # the nvdisasm listing store's location, each entry keyed by the binary's own identity and the bytes
    "NVDISASM_CACHE_DB"))
# process knobs no module reads by name that still change the result: the scheduler needs a fixed hash
# seed
PROCESS_KNOBS = frozenset(("PYTHONHASHSEED",))
# LD_LIBRARY_PATH and LD_PRELOAD enter by the libraries the binaries map (_libs_digest). Transport,
# session and store names are never part of a verification, and a serve and a shell differ in them.
ENV_TRANSPORT_PREFIXES = ("KBOX_MCP_", "CLAUDE_", "KSCOPE_", "XDG_")
ENV_TRANSPORT = frozenset((
    "KBOX_VERDICT_STORE",
    # Modal assigns the environment at deploy time and a new task ID at each cold start.
    # rsi_core.deploy_guard uses these markers for deployment. rsi_core.fswatch uses
    # them to choose a full walk over inotify. Both paths hash the same verifier inputs.
    "MODAL_ENVIRONMENT", "MODAL_IS_REMOTE", "MODAL_TASK_ID",
    # plumbing product code sets in process (nvdisasm's priority, the oracle cache dir, a worker's
    # stdout), and SYNTH_ARCH, which a schema load sets from the hashed schema (a disagreeing token makes
    # the oracle refuse)
    "NVDISASM_PRIORITY", "SASS_ASSEMBLE_ORACLE_CACHE", "KBOX_WORKER_STDOUT",
    "SYNTH_ARCH",
    # pytest's per-phase marker
    "PYTEST_CURRENT_TEST",
    # rsi_core.live_optin: whether a test may reach a real KernelBox boundary
    "KG_LIVE",
    # rsi_core.sched_presets: the global scheduling preset only chooses which preset an edit runs; a
    # verified record is written for an nvidia_mimicry fill alone and names it (its posture), so the
    # choice is no input of the verdict, and a serve and a shell may hold different ones
    "KG_SCHED_DEFAULT",
    # sassedit/rust_refill.py: which scheduler proposes a refill's words. The verdict judges the words it is given
    # with the same verifiers either way, so the choice is no input of it
    "KBOX_SCHED_RUST"))
# in-process re-walk period: 0 re-walks every call, so an edit is seen by the next lookup
REWALK_S = 0.0
# how old the last walk that agreed with the file watch may be before an identity starts another
# (_watch_due); at twice this an identity walks first itself
BACKSTOP_S = 120.0

_LOCK = threading.RLock()
# the open shared_walk's served identities (_Served); None outside one
_SHARED: "contextvars.ContextVar[_Served | None]" = contextvars.ContextVar(
    "kbox_identity_shared_walk", default=None)
# inside walked_fresh(): a non-capture identity() walks even where a shared_walk block holds an answer
_FRESH: "contextvars.ContextVar[bool]" = contextvars.ContextVar("kbox_identity_walked_fresh",
                                                                default=False)


class _Served:
    """One shared_walk's answers: by identity()'s key, the guard they were walked under, the identity,
    and that identity's own bundle keys (``ids``), and every identity the block returned (``seen``). A
    context copied inside the block (a thread started there) holds this object past the block's end, so
    ``open`` turns False then and it serves nothing more."""
    __slots__ = ("open", "ids", "seen")

    def __init__(self):
        self.open, self.ids, self.seen = True, {}, []


def _served_guard():
    """What identity()'s key leaves out that a served answer must still match, besides its own bundle
    files (each shared_walk answer keeps the bundle keys it was computed under, _stated): where every
    tree and binary resolves now (the locators, such as SASS_ISA_ROOT, NVDISASM and CUDA_EDIT), the
    binaries' stat keys, and the library search variables. A few stats, where an answer walks every
    tree, so a switched locator or binary walks again. It is not a walk: a change made and undone
    inside a block (a symlinked schema or preload switched and restored, a bundle map added and
    removed) is not seen, which shared_walk's contract allows."""
    return (tuple(roots_spelled()), tuple(sorted(_bin_keys().items())),
            os.environ.get("LD_PRELOAD"), os.environ.get("LD_LIBRARY_PATH"))


def _stated(v):
    """Bundle keys ``v`` (bundle()'s pairs of a file and the stat key it was read under) with each
    file's stat key now, so equal tuples say none of those files moved; None stays None (a stub bundle
    notes none)."""
    return None if v is None else tuple((f, tuple(stat_key(f) or ())) for f, _k in v)


def _memo(name: str) -> dict:
    from kerneltools.sassedit import session as _session
    return _session.DEFAULT.identity_memo.setdefault(name, {})


def _sched():
    from kerneltools.sassedit import sched
    return sched


def stat_key(path):
    """``[dev, ino, size, mtime_ns, ctime_ns]`` of a path, or None; notes the newest ctime seen."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return _stat_key_of(st)


def _stat_key_of(st, newest: dict | None = None) -> list:
    """stat_key's list for a stat result already taken; notes its ctime as the newest seen when it is
    (in ``newest``, the "newest" memo a caller fetched once for many files)."""
    m = _memo("newest") if newest is None else newest
    if st.st_ctime_ns > m.get("ns", 0):
        m["ns"] = st.st_ctime_ns
    return list(_treewalk.stat_sig(st))


def started_ns() -> int:
    """When this process started, rounded down to the kernel's clock tick (a change in that tick reads as
    after, fail closed). A fork child counts from its importer's start."""
    return _IMPORTER_START_NS  # read once: two reads of the clocks jitter


_IMPORTED_NS = time.time_ns()


def _proc_start_ns() -> int:
    """/proc's start placed on the wall clock through CLOCK_BOOTTIME: only the 10 ms tick rounds (btime's
    whole second would let a symlink switched just before the serve started read as made after it)."""
    try:
        with open("/proc/self/stat") as f:
            ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        hz = os.sysconf("SC_CLK_TCK")
        wall, boot = time.time_ns(), time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        return wall - (boot - ticks * 10**9 // hz)
    except (OSError, ValueError, IndexError, AttributeError):
        return _IMPORTED_NS


# the start of the process that imported this module (a fork child keeps it)
_IMPORTER_START_NS = min(_IMPORTED_NS, _proc_start_ns())


def _cache_root() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "cudaexplorer")


# what this process's identity paid: files hashed and env scans parsed here, and those the bake answered
_BAKE_COUNTERS = ("hashed", "parsed", "baked_digests", "baked_reads")
BAKED_ENV = "KBOX_IDENTITY_BAKED"
BAKED_FORMAT = "kbox-identity-baked@1"


def _count(what: str) -> None:
    m = _memo("bakestats")
    m[what] = m.get(what, 0) + 1


def _settled(key, now: int | None = None) -> bool:
    """Whether a digest of the bytes under ``key`` (stat_key's list) may be memoized under it: the file
    has not changed within rsi_core.identity.RACY_NS of now (or of ``now``, a time taken before the
    read), so no later write in the same clock tick can leave the same stat over other bytes
    (tools-core-F11)."""
    return _treewalk.is_settled(key, now, check_mtime=True, racy_ns=_rsi_identity.RACY_NS)


def _hash_file(path: str, algo: str, fn=None) -> str:
    _count("hashed")
    if fn is not None:
        return fn(path)
    if algo == "sha256":
        return _rsi_identity.digest(path)
    with open(path, "rb") as f:
        return hashlib.file_digest(f, algo).hexdigest()


def _fresh_digest(path: str, real: str, key, algo: str, fn=None, newest: dict | None = None) -> tuple:
    """``(digest, memoizable)`` of the file whose stat key is ``key``: the bake's, else hashed now.
    Memoizable when the file still has ``key`` after the read (its ctime moves with any write, so the
    bytes read are the ones ``key`` describes) and is settled; a bake vouches for an image's files.
    ``newest``: where the second stat's ctime is noted (content_sha's)."""
    got = _baked_digest(real, key, algo)
    if got:
        return got, True
    got = _hash_file(path, algo) if fn is None else _hash_file(path, algo, fn)
    try:
        again = _stat_key_of(os.stat(path), newest)
    except OSError:
        again = None
    return got, again == list(key) and _settled(key)


def _fresh_digests(files: list) -> list:
    """``[(sha256, memoizable)]``: _fresh_digest of each ``(path, key)`` in order, with the files no
    bake answers hashed at once (rsi_core.identity.stat_digests, natively and in parallel), as a
    tree's cold walk hashes hundreds. Settled is judged against a time taken before the reads.
    Raises what the first file's hash that fails raises, as _fresh_digest of each in turn would."""
    got = [_baked_digest(os.path.realpath(p), key, "sha256") if read_bake() else None
           for p, key in files]
    todo = [i for i, d in enumerate(got) if not d]
    for _ in todo:
        _count("hashed")
    began = time.time_ns()
    for i, (_sig, sha) in zip(todo, _rsi_identity.stat_digests([files[i][0] for i in todo])):
        try:
            again = _stat_key_of(os.stat(files[i][0]))
        except OSError:
            again = None
        got[i] = (sha, again == list(files[i][1]) and _settled(files[i][1], began))
    return [d if isinstance(d, tuple) else (d, True) for d in got]


def read_bake() -> dict | None:
    path = os.environ.get(BAKED_ENV) or ""
    m = _memo("baked")
    if m.get("path") != path:
        m.clear()
        m["path"], m["v"], m["state"] = path, None, "unset" if not path else "unreadable"
        if path:
            try:
                with open(path, "rb") as f:
                    head, _nl, body = f.read().partition(b"\n")
                h = json.loads(head)
                if not isinstance(h, dict) or h.get("format") != BAKED_FORMAT:
                    m["state"] = "another format"
                elif h.get("seal") != hashlib.sha256(body).hexdigest():
                    m["state"] = "seal broken"
                else:
                    v = json.loads(body)
                    if isinstance(v, dict) and isinstance(v.get("files"), dict) \
                            and isinstance(v.get("reads"), dict):
                        m["v"], m["state"] = v, "loaded"
            except (OSError, ValueError):
                pass
    return m["v"]


def _baked_digest(real: str, key, algo: str):
    b = read_bake()
    e = b["files"].get(real) if b else None
    if isinstance(e, list) and len(e) == 3 and key is not None \
            and e[0] == key[2] and e[1] == key[3] and isinstance(e[2], dict):
        d = e[2].get(algo)
        if isinstance(d, str) and d:
            _count("baked_digests")
            return d
    return None


def bake_status() -> dict:
    """``{"baked", "path", "hashed", "parsed", "baked_digests", "baked_reads", "bundle_stamp"}``: whether
    $KBOX_IDENTITY_BAKED was read, and what this process hashed and parsed versus what the bake
    answered; ``bundle_stamp`` is how the last bundle check got its digests."""
    m, n = _memo("baked"), _memo("bakestats")
    return {"baked": m.get("state", "not read"), "path": m.get("path") or None,
            **{k: n.get(k, 0) for k in _BAKE_COUNTERS},
            "bundle_stamp": _memo("stamp").get("state", "not read")}


def content_sha(path: str, algo: str = "sha256", fn=None, newest: dict | None = None) -> str:
    """The ``algo`` digest of a file's bytes, memoized in process and on disk under its stat key (ctime
    included: utime cannot fake it), and only once the file is settled (_settled). ``fn``: a digest of
    another kind (a zstd file's stream). The disk memo is kept beside rsi_core.identity's. ``newest``:
    where the file's ctime is noted (_stat_key_of; the "newest" memo when None)."""
    try:
        key = _stat_key_of(os.stat(path), newest)
    except OSError:
        key = None
    if key is None or not os.path.isfile(path):
        raise FileNotFoundError(path)
    mk = (os.path.realpath(path), tuple(key), algo)
    got = _memo("digests").get(mk)
    if got:
        return got
    # "settled": entries written before the racy guard are never read again
    k = hashlib.sha256(repr(("settled",) + mk).encode()).hexdigest()
    memo = os.path.join(_cache_root(), "content_sha", k[:2], k + ".txt")
    want = 64 if fn is not None else hashlib.new(algo).digest_size * 2
    try:
        with open(memo) as f:
            got = f.read().strip()
    except OSError:
        got = ""
    keep = True
    if len(got) == want:
        _rsi_identity.mark_used(memo)          # what a sweep of the directory keeps
    else:
        got, keep = _fresh_digest(path, mk[0], key, algo, fn, newest)
        if keep and len(got) == want:
            try:
                atomic_write_text(memo, got, fsync=False, mkdir=True)
                # rsi_core.identity's retention rule: an entry no lookup used for 30 days goes
                _rsi_identity.sweep(os.path.dirname(os.path.dirname(memo)))
            except OSError:
                pass  # a read-only cache: the process memo holds it
    if keep:
        _memo("digests")[mk] = got
    return got


def roots() -> list:
    """``[(name, realpath)]`` of every tree the verifier reads; raises when one does not resolve."""
    return [(n, r) for n, r, _s in roots_spelled()]


def _module_roots() -> list:
    from rsi_core import paths as _p
    from kerneltools.sassedit import tools as _t
    stall = _p.stall_dir()
    tools = _p.tools_dir()  # SASS_ISA_TOOLS, else the walk
    isa = str(_t.locate_nv_root(require_freeform=False))  # SASS_ISA_ROOT: schemas, timing
    # this package's dir, from this file rather than kerneltools.__file__, which is None when a sibling
    # kerneltools/ directory shadows the package as a namespace package
    kbox = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return [("tools", tools), ("stall", stall), ("timing", os.path.join(isa, "timing")),
            ("schemas", os.path.join(isa, "schemas")),
            ("core", os.path.dirname(os.path.abspath(_p.__file__))), ("kerneltools", kbox)]


def roots_spelled() -> list:
    sched = _sched()
    stall = sched.stall_dir()
    if not stall:
        raise RuntimeError("no solver checkout")
    out = _module_roots()
    out.append(("rw_synth", sched._sass_sched().rw_schemas_root()))
    from sass_sched import measured as _measured
    try:
        out.append(("measured", _measured.smmodel_data_dir()))
    except FileNotFoundError:
        out.append(("measured", None))  # scheduling runs without it: "absent"
    res = []
    for name, p in out:
        if p is None:
            res.append((name, None, None))
            continue
        r = os.path.realpath(p)
        if not os.path.isdir(r):
            raise RuntimeError("the verifier's %s tree %s is missing" % (name, p))
        res.append((name, r, os.path.abspath(p)))
    return res


def _manifest_path(root: str) -> str:
    # "settled": manifests written before the racy guard are never read again
    k = hashlib.sha256(("settled\0" + root).encode()).hexdigest()[:24]
    return os.path.join(_cache_root(), "identity_manifest", k + ".json")


def skip_dir(name: str) -> bool:
    """A directory of the trees the identity leaves out (rsi_core.identity.walk_skip_dir)."""
    return _rsi_identity.walk_skip_dir(name)


def skip_file(name: str, real_dir: str) -> bool:
    """A file of the trees the identity leaves out, in the directory whose realpath is ``real_dir``
    (rsi_core.identity.walk_skip_file with rsi_core's knob registry, _registry_path). The walk, the
    file watch and the workflow pool's tool-chain digest all leave out what this names."""
    return _rsi_identity.walk_skip_file(name, real_dir, _registry_path())


def _registry_path() -> str:
    """The realpath of rsi_core's knob registry, env.tsv."""
    m = _memo("env")
    if "path" not in m:
        from rsi_core import paths as _p
        m["path"] = os.path.join(os.path.dirname(os.path.realpath(_p.__file__)), "env.tsv")
    return m["path"]


def _walk(root: str, newest: dict | None = None):
    """``(rel, path, stat key)`` of every file but those skip_file and skip_dir leave out, the key None
    for one that is not a regular file (a dangling link, a socket), ``(rel + "/", None, "link:" +
    target)`` of each directory symlink (walked through once) and ``(rel + "/=", None, "same:" + rel)``
    of a directory walked already: rsi_core.identity.walk_tree. One stat per file, and the newest
    ctime it saw is noted as stat_key notes one (in ``newest``, the "newest" memo by default): without
    the file watch, the walk and the re-walk after it stat every file of the verifier's trees, twice
    per identity."""
    newest = _memo("newest") if newest is None else newest
    entries, newest_ns = _rsi_identity.walk_tree(root, _registry_path())
    if newest_ns > newest.get("ns", 0):
        newest["ns"] = newest_ns
    for rel, sig, mark in entries:
        if mark is not None:
            yield rel, None, mark
        else:
            yield rel, os.path.join(root, rel), None if sig is None else list(sig)


def _root_key(root: str):
    real = os.path.realpath(root)
    st = os.stat(real)
    return (real, st.st_dev, st.st_ino)


def _chain(path: str) -> tuple:
    """``(path, dev, ino, link text or None)`` of the spelled path and of every directory above it, by
    lstat (rsi_core.treewalk.ancestor_chain): a directory on the way replaced by another of the same
    name shows in its inode, and a symlink on the way in its text."""
    return _treewalk.ancestor_chain(path)


def _late_ctime(path: str, start: int) -> bool:
    """A symlink on the root's spelled path made after ``start``. A directory's own ctime moves with its
    entries (and __pycache__), so it is not read; a directory renamed into place shows in the inodes."""
    return any(link is not None and os.lstat(p).st_ctime_ns > start for p, _d, _i, link in _chain(path))


def _snap_roots(rts) -> dict:
    walked = {}  # one walk per tree: two names may resolve to one (schemas and rw_synth)
    vouched = _watch() or {}
    out = {}
    for n, r, sp in rts:
        if r:
            chain, key = _chain(sp), _root_key(r)  # before the walk, so a tree swapped during it shows
            if r not in walked:
                if r in vouched:
                    walked[r] = dict(vouched[r][1])  # what the walk the watch vouches for read
                else:
                    walked[r] = {rel: k for rel, _p, k in _walk(r)}
            out[n] = (chain, key, walked[r])
    return out


def _snap_binaries() -> dict:
    out = {}
    for role, p in binaries_spelled():
        out[role] = None if p is None else (_chain(p), tuple(stat_key(p) or ()))
    return out


def _bins_moved(old: dict) -> str | None:
    """Which binary changed since ``old`` (_snap_binaries at the first solver call) and how, or None: a
    role that came or went, a path that reaches another file or a written one (its stat key moved), or
    one that reaches the same file by another route (an engine started before the move may run what the
    old route named). The reason names the role and the stat fields, never the path, so a refusal on a
    deployed serve says what moved."""
    now = _snap_binaries()
    for role in sorted(set(now) | set(old)):
        if role not in old or role not in now:
            return "the binaries looked for changed (%s)" % role
        was, cur = old[role], now[role]
        if was is None or cur is None:
            if was is None and cur is None:
                continue
            return "%s %s" % (role, "appeared" if was is None else "is gone")
        if not cur[1]:
            return "%s cannot be read" % role
        if cur[1] == was[1]:
            if cur[0] != was[0]:
                return "%s is reached by another route" % role
            continue
        if tuple(cur[1][:2]) != tuple(was[1][:2]):
            return "%s now reaches another file" % role
        fields = [n for n, a, b in zip(("size", "mtime", "ctime"), was[1][2:], cur[1][2:]) if a != b]
        return "%s changed its %s" % (role, " and ".join(fields))
    return None


def _outside_at(k: str, v: str) -> tuple:
    """``(path, (st_dev, st_ino) or None)`` of the file the OUTSIDE_READS knob ``k`` names as ``v``: the
    path as spelled (``~`` expanded), which the kernel resolves at each use as the loader's open does (a
    relative path against the cwd of then, a ``..`` after a symlink through its target), and the inode
    it reached when kerneltools.sassedit imported (note_early) or when this process first saw that
    value, however many symlinks lead to it."""
    m = _memo("outside")
    got = m.get((k, v))
    if got is None:
        p = os.path.expanduser(v)
        try:
            st = os.stat(p)
            got = (p, (st.st_dev, st.st_ino))
        except OSError:
            got = (p, None)
        m[(k, v)] = got
    return got


def _unresolved(e: BaseException) -> str:
    """What an import-time snapshot keeps when the trees did not resolve: why, which the refusal says
    (a resolved snapshot is a dict). A missing or stale libidwalk says its fix there, and that only a
    new process takes the snapshot again."""
    why = "%s: %s" % (type(e).__name__, e)
    if isinstance(e, _Unusable):
        why += "; run `make idwalk-native` and then restart this process, which took this snapshot once"
    return why


def note_early() -> None:
    """At ``import kerneltools.sassedit``: the KernelBox and rsi_core trees by stat key, root inode and
    path chain, kept across forget()."""
    from kerneltools.sassedit import session as _session
    memo = _session.DEFAULT.identity_memo
    if "early" in memo:
        return
    memo["early"] = None
    for k in sorted(OUTSIDE_READS):
        if os.environ.get(k):
            _outside_at(k, os.environ[k])
    import sys
    before = [getattr(m, "__file__", None) for m in list(sys.modules.values())]
    try:
        import rsi_core
        kbox = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        core = os.path.dirname(os.path.abspath(rsi_core.__file__))
        rts = [("kerneltools", kbox), ("core", core)]
        try:
            rts = _module_roots()  # the solver's trees too, by path
        except (Exception, SystemExit):
            # the solver's roots do not resolve now: keep where every module loaded so far came from
            #
            memo["early_before"] = tuple(sorted({os.path.realpath(f) for f in before
                                                 if isinstance(f, str) and f}))
        rts = [(n, os.path.realpath(p), os.path.abspath(p)) for n, p in rts if p and os.path.isdir(p)]
        memo["early"] = _snap_roots(rts)
        # a solver module loaded before this snapshot may come from a tree swapped since: no record
        solver = tuple(r.rstrip("/") + "/" for n, r, _s in rts if n in ("tools", "stall", "timing"))
        memo["early_late"] = bool(solver) and any(
            f and os.path.realpath(f).startswith(solver) for f in before)
    except (Exception, SystemExit) as e:
        memo["early"] = _unresolved(e)


def rebase_for_tests() -> None:
    """Tests only: take the import snapshot now (another test file may have imported the solver first)."""
    from kerneltools.sassedit import session as _session
    with _LOCK:
        _watch_close()
        _session.DEFAULT.identity_memo.clear()
        rts = [(n, os.path.realpath(p), os.path.abspath(p)) for n, p in _module_roots()
               if p and os.path.isdir(p)]
        _session.DEFAULT.identity_memo.update(early=_snap_roots(rts), early_late=False)
    note_import_env()   # the first look stays taken, so a later test's patch cannot become the baseline


def tree_digest(root: str) -> str:
    """Every file under ``root`` by content, but the docs, tests and caches _walk leaves out, and every
    directory symlink's target. Bytecode is left out too: Python writes it lazily, which would move the
    identity inside a run (stale .pyc: _stale_pyc).
    While the file watch vouches for the tree, it is the digest of the walk the watch was armed before."""
    vouched = _watch() or {}
    if root in vouched:
        digest, _raw, newest_ns = vouched[root]
        newest = _memo("newest")
        if newest_ns > newest.get("ns", 0):
            newest["ns"] = newest_ns  # the walk's newest ctime, which _stale_process reads
        return digest
    trees = _memo("trees")
    man = trees.get(root)
    if man is None:
        try:
            with open(_manifest_path(root)) as f:
                man = json.load(f)
            if not isinstance(man, dict):
                man = {}
            _rsi_identity.mark_used(_manifest_path(root))
        except (OSError, ValueError):
            man = {}
    new, changed, raw, todo = {}, False, {}, []
    for rel, p, key in _walk(root):
        raw[rel] = key
        if p is None:  # a directory symlink: its target
            new[rel] = [None, key]
            continue
        if key is None:
            new[rel] = [None, "unreadable"]
            continue
        old = man.get(rel)
        if isinstance(old, list) and len(old) == 2 and old[0] == key:
            new[rel] = old
        else:
            new[rel] = None         # hashed below, with the walk's other new files
            todo.append((rel, p, key))
    for (rel, _p, key), (sha, keep) in zip(todo, _fresh_digests([(p, key) for _rel, p, key in todo])):
        # a file too fresh to vouch for its bytes is hashed again on the next walk, and is never
        # written down (a third field marks it)
        new[rel] = [key, sha] if keep else [key, sha, "unsettled"]
        changed = True
    if changed or set(new) != set(man):
        try:
            atomic_write_json(_manifest_path(root),
                              {rel: v for rel, v in new.items() if len(v) == 2},
                              fsync=False, mkdir=True)
            _rsi_identity.sweep(os.path.dirname(_manifest_path(root)))
        except OSError:
            pass
    trees[root] = new
    _memo("ever").setdefault(root, set()).update(new)
    h = hashlib.sha256()
    for rel in sorted(new):
        v = new[rel][1]
        if v.startswith("link:"):
            v = "link"  # its target enters by what it holds
        h.update(("%s\0%s\n" % (rel, v)).encode())
    digest = h.hexdigest()[:32]
    wm = _memo("watch")
    if wm.get("state") is not None and not wm.get("off") and wm.get("pid") == os.getpid() \
            and root in wm["roots"]:
        # walked under an armed watch: what _watch_vouch vouches for once no event arrived since the arm
        newest_ns = max((k[4] for k in raw.values() if isinstance(k, list)), default=0)
        wm.setdefault("pending", {})[root] = (digest, raw, newest_ns)
    return digest


def env_registry() -> tuple:
    """``(every knob of core/rsi_core/env.tsv, its curated rows)``, read once per process."""
    m = _memo("env")
    if "names" not in m:
        names, curated, gen = [], [], False
        with open(_registry_path()) as f:
            for line in f:
                if line.startswith("# ---- generated"):
                    gen = True
                if line.strip() and not line.startswith("#"):
                    n = line.split("\t", 1)[0].strip()
                    names.append(n)
                    if not gen:
                        curated.append(n)
        m["names"], m["curated"] = frozenset(names), frozenset(curated)
    return m["names"], m["curated"]


def _file_reads(path: str) -> frozenset:
    """The env names one module file reads (rsi_core.env.literal_reads), memoized by stat key and
    content."""
    key = stat_key(path)
    mk = (path, tuple(key or ()))
    memo = _memo("reads")
    got = memo.get(mk)
    if got is not None:
        return got
    sha = content_sha(path)
    parser = _parser_digest()
    disk = os.path.join(_cache_root(), "env_reads", parser[:12], sha[:2], sha + ".json")
    try:
        with open(disk) as f:
            got = frozenset(json.load(f))
        _rsi_identity.mark_used(disk)          # what a sweep of env_reads keeps
    except (OSError, ValueError, TypeError):
        got = None
    if got is None:
        b = read_bake()
        names = b["reads"].get(sha) if b and b.get("parser") == parser else None
        if isinstance(names, list) and all(isinstance(n, str) for n in names):
            got = frozenset(names)
            _count("baked_reads")
    if got is None:
        from rsi_core import env as _env
        _count("parsed")
        with open(path, encoding="utf-8", errors="replace") as f:
            got = frozenset(n for n, _line in _env.literal_reads(f.read()))
        try:
            atomic_write_json(disk, sorted(got), fsync=False, mkdir=True)
            # rsi_core.identity's retention rule, as content_sha's memo keeps it
            _rsi_identity.sweep(os.path.join(_cache_root(), "env_reads"))
        except OSError:
            pass
    memo[mk] = got
    _memo("reads_by_sha")[sha] = sorted(got)  # what a bake writes
    return got


def _parser_digest() -> str:
    """What an env scan depends on besides the bytes: the scanner (rsi_core/env.py) and the Python
    version."""
    m = _memo("parser")
    if "v" not in m:
        from rsi_core import env as _env
        m["v"] = hashlib.sha256(("%s\0%d.%d" % (
            content_sha(os.path.abspath(_env.__file__)),
            *__import__("sys").version_info[:2])).encode()).hexdigest()[:24]
    return m["v"]


def places() -> list:
    m = _memo("places")
    if "v" not in m:
        m["v"] = None  # roots() comes back through env_tuple
        m["v"] = [(n, os.path.realpath(r)) for n, r in roots() if r] + \
            [("bundle", os.path.realpath(str(_sched()._sched_data_dir())))]
    return m["v"] or []


def _decision_prefixes() -> tuple:
    """The code that decides a verdict: every sass-isa tool, the timing law, rsi_core and
    kerneltools.sassedit. Not the rest of KernelBox: its runner and transport read knobs a shell and a
    serve set differently and no verdict depends on."""
    out = []
    for n, r in places():
        if n in ("tools", "stall", "timing", "core"):  # every sass-isa tool; rsi_core
            out.append(r.rstrip("/") + "/")  # (ctrl, sass_text) on the verify path
        elif n == "kerneltools":
            out.append(os.path.join(r, "sassedit") + "/")
    return tuple(out)


def loaded_reads() -> frozenset:
    """The env names the LOADED modules of the deciding code read."""
    import sys
    rts = _decision_prefixes()
    under = _memo("modfiles").setdefault(rts, {})
    out = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        hit = under.get(f)
        if hit is None:
            hit = under[f] = os.path.realpath(f).startswith(rts)
        if hit:
            try:
                out |= _file_reads(f)
            except OSError:
                pass  # gone: _stale_process refuses a record
    return frozenset(out)


def undeclared_reads() -> frozenset:
    """Knobs a loaded module reads that env.tsv does not declare: a record needs none."""
    return loaded_reads() - env_registry()[0]


def _env_value(k: str, v: str):
    """A knob's value as the identity holds it: its literal, tagged; a FILE_KNOBS knob also by its file's
    content and every sidecar beside it; an OUTSIDE_READS knob that names a file by that file's content
    alone, wherever it is and whatever its name, since the trees' walk may never read it (outside the
    trees, in a skipped directory, or under a name skip_file leaves out)."""
    if k in OUTSIDE_READS and v:
        p = _outside_at(k, v)[0]
        if os.path.isfile(p):
            return ("file", content_sha(p))
    if k in FILE_KNOBS and v:
        for cand in (v, os.path.expanduser(v)):
            if os.path.isfile(cand):
                return ("file", os.path.basename(cand), _dir_digest(os.path.dirname(
                    os.path.realpath(cand))))
    return ("str", v)


def _dir_digest(d: str) -> str:
    h = hashlib.sha256()
    for n in sorted(os.listdir(d)):
        p = os.path.join(d, n)
        if os.path.isfile(p):
            h.update(("%s\0%s\n" % (n, content_sha(p))).encode())
    return h.hexdigest()[:32]


def env_tuple() -> tuple:
    """``(name, value)`` of every set knob the verifier reads, sorted."""
    keep = _relevant()
    return tuple(sorted((k, _env_value(k, v)) for k, v in os.environ.items() if keep(k)))


def verifier_reads() -> frozenset:
    """The env names every module of the deciding code reads, loaded or not, so every process with the
    same trees agrees (the loaded closure differed between a record's writer and its reader)."""
    pre = _decision_prefixes()
    rts = [(n, r) for n, r in places() if n in ("tools", "stall", "timing", "core", "kerneltools")]
    m = _memo("static_reads")
    # the very manifests the key was built from (tree_digest replaces a tree's on every walk, and the
    # file watch keeps it): the same key, without sorting every file's stat key again
    objs = (pre, tuple(rts)) + tuple(_memo("trees").get(r) for _n, r in rts)
    held = m.get("objs")
    if "v" in m and held is not None and len(held) == len(objs) and held[:2] == objs[:2] \
            and all(a is b for a, b in zip(held[2:], objs[2:])):
        return m["v"]
    key = (pre,) + tuple((n, r, tuple(sorted((rel, tuple(v[0] or ()))
                                             for rel, v in (_memo("trees").get(r) or {}).items())))
                         if _memo("trees").get(r) else (n, r, None) for n, r in rts)
    if m.get("key") == key and "v" in m:
        m["objs"] = objs
        return m["v"]
    out = set()
    for _n, r in rts:
        for rel, p, k in _walk(r):
            if p is None or k is None or not p.endswith(".py"):
                continue
            if not (os.path.realpath(p)).startswith(pre) and not p.startswith(pre):
                continue  # outside the deciding code
            try:
                out |= _file_reads(p)
            except (OSError, ValueError):
                pass
    m["key"], m["v"], m["objs"] = key, frozenset(out), objs
    return m["v"]


def _relevant():
    names = verifier_reads() | BINARY_ENV | OUTSIDE_READS | PROCESS_KNOBS | FILE_KNOBS
    return lambda k: ((k in names or k.startswith(CHILD_PREFIXES))
                      and k not in RESOLUTION_ONLY and k not in LOCATORS
                      and k not in ENV_TRANSPORT and k not in SPEED_ONLY
                      and not k.startswith(ENV_TRANSPORT_PREFIXES))


def binaries() -> list:
    """``[(role, realpath or None)]`` (:func:`binaries_spelled`)."""
    return [(role, os.path.realpath(p) if p else None) for role, p in binaries_spelled()]


def binaries_spelled() -> list:
    """``[(role, realpath or None)]``: nvdisasm, cuda-edit and the `sass serve` decoder (each must
    resolve), and the `sass` oracle (the decoder's binary, None when that is not a file), the fork
    server, the native walk libraries and the Rust scheduler's library (each None when none
    resolves)."""
    from kerneltools.sassedit import edit_cli as _e
    from kerneltools.sassedit import tools as _t
    nv = _e.nvdisasm_bin()
    if not nv:
        raise RuntimeError("nvdisasm is not resolvable")
    try:
        ce = _t.locate_cuda_edit()
    except BaseException as e:  # it raises SystemExit when absent
        raise RuntimeError("cuda-edit is not resolvable: %s" % e) from None
    _sched()._sass_sched()
    _sched().tools_on_path()
    from rsi_core import paths
    # the binary the decoder client runs (sass_client.SASS_BIN), which rsi_core.paths.sass_bin()
    # names for the decoder and the oracle alike (one finder: two finders once read differently on
    # a live release)
    try:
        decoder = paths.sass_bin()
    except OSError as e:  # rsi_core.paths.Unresolved: the engine's environment names disagree
        raise RuntimeError("the sass engine is not resolvable: %s" % e) from None
    oracle = decoder
    if not os.path.isfile(oracle):
        oracle = None
    # the verifier's word calls: the one door's nvdisasm and fork server (rsi_core.nvdisasm)
    out = [("nvdisasm", nv), ("cuda-edit", ce), ("decoder", decoder), ("oracle", oracle),
           ("oracle-nvdisasm", _oracle_nvdisasm(oracle))]
    fs = _forkserver_dir(oracle)
    for role in ("nvfs.so", "nvdisasm_warm"):
        p = os.path.join(fs, role) if fs else None
        out.append((role, p if p and os.path.isfile(p) else None))
    out += [(role, str(p) if p.is_file() else None) for role, p in native_walk_libraries()]
    res = []
    for role, p in out:
        if p is None:
            res.append((role, None))
            continue
        r = os.path.realpath(str(p))
        if not os.path.isfile(r):
            raise RuntimeError("%s (%s) is not a file" % (role, p))
        res.append((role, os.path.abspath(str(p))))
    return res


def native_walk_libraries() -> list:
    """``[(role, Path)]``: the library each native walk of the stall verifiers loads, which compute
    their verdicts by default (native_lib.DEFAULT), and the Rust scheduler's, which the scheduler
    runs unless SASS_SCHED_RS=0 and which is listed whatever that switch says
    (sass_sched.native_libs), each whether or not a file is there yet."""
    if not _sched().stall_on_path():
        return []                   # no solver checkout: no walk to load a library
    return _sched()._sass_sched().native_libs()


def _oracle_nvdisasm(oracle=None):
    """The nvdisasm the verifier's word calls run (rsi_core.nvdisasm.path, the resolver every call
    uses), else None."""
    from rsi_core import nvdisasm as nvd
    try:
        return nvd.path()
    except nvd.Unavailable:
        return None


def _forkserver_dir(oracle=None):
    """The fork-server dir the door's word calls use ($NVDISASM_WARM, never the cwd), else None."""
    from rsi_core import nvdisasm as nvd
    return nvd.forkserver_dir()


def bundle() -> str:
    """The scheduler bundle's pins digest when SASS_SCHED_DATA is exactly what bundle_pins.json pins,
    with each file a Scheduler selects and any bundle-local pipes*.json by content; raises otherwise.
    Digests are memoized by stat key, or read from the bundle's ``--check --stamp`` stamp while every
    file keeps its stamped size and mtime (an image stamps, so a fresh container hashes nothing)."""
    ss = _sched()._sass_sched()  # the solver's sass_sched, or a refusal
    bundle_pins = ss.bundle_pins
    ddir = str(_sched()._sched_data_dir())
    pins = bundle_pins.load()
    # the stamp too: it is read, so a changed one is a changed input
    files = [bundle_pins.PINS,
             os.path.join(ddir, bundle_pins.STAMP_FILE)] + [
        os.path.join(ddir, rel) for rel in bundle_pins.checked_paths(pins, ddir)]
    key = tuple((f, tuple(stat_key(f) or ())) for f in files)
    _memo("bundlekeys")["v"] = key  # re-stated after the walk (_moved_since_walk)
    got = _memo("bundle").get(key)
    stamps = _memo("stamps")  # key -> bake_status()'s bundle_stamp
    if got is None:
        digests = bundle_pins.read_stamp(pins, ddir)
        ok = digests is not None
        stamps[key] = "used" if ok else ("rejected" if os.path.lexists(files[1]) else "none")
        if not ok:
            # bundle_pins' own check, digests memoized by stat key (the pred floors are ~770 MB each)
            saved = bundle_pins.md5_of, bundle_pins.sha256_of, bundle_pins.logical_sha256_of
            bundle_pins.md5_of = lambda p: content_sha(p, "md5")
            bundle_pins.sha256_of = lambda p: content_sha(p, "sha256")
            bundle_pins.logical_sha256_of = lambda p: content_sha(p, "logical-sha256", saved[2])
            try:
                ok, digests = bundle_pins.verify(pins, ddir, emit=lambda *a, **kw: None)
            finally:
                bundle_pins.md5_of, bundle_pins.sha256_of, bundle_pins.logical_sha256_of = saved
        got = (bool(ok), bundle_pins.pins_digest(pins)[:24], dict(digests or {}))
        _memo("bundle")[key] = got
    # this bundle's state, on a memo hit too
    _memo("stamp")["state"] = stamps.get(key, "not read")
    if not got[0]:
        raise RuntimeError("the scheduler bundle at %s is not what bundle_pins.json pins" % ddir)
    # a compared file by its path in the bundle and its digest by a fixed preference, so every passing
    # layout (hardlinked or copied twins, stamped or not) gives the same identity
    real = os.path.realpath(ddir)
    classes = _digest_classes(got[2])

    def digest(p):
        rel = os.path.relpath(os.path.join(os.path.realpath(os.path.dirname(p)),
                                           os.path.basename(p)), real)
        have = classes.get(rel) or {}
        for algo in ("logical-sha256", "md5", "sha256"):
            if isinstance(have.get(algo), str):
                return "%s:%s" % (algo, have[algo])
        return "sha256:" + content_sha(p)
    # every file a Scheduler selects, by content: an env override may pick one the pins do not name, and
    # a bundle-local pipes*.json is read too
    b = ss.ArtifactBundle(ddir)
    chosen = []
    for name in ("tables", "learned_rw", "floors_full", "floors", "floors_strict",
                 "floors_calib", "ctx_floors", "pred_floors", "bra_rules", "yield_tables",
                 "pred_floors_joint"):
        p = getattr(b, name)
        if p is None:
            chosen.append((name, "none"))
            continue
        try:
            phys = str(ss.resolve_artifact(p))
        except Exception:
            phys = None
        # both files resolve_artifact may read, the absent one too: one appearing changes what it reads
        _memo("bundlekeys")["v"] += tuple((a, tuple(stat_key(a) or ())) for a in ss.artifact_aliases(p))
        chosen.append((name, digest(phys) if phys and os.path.isfile(phys) else "absent"))
    if ss.slices_only(b.pred_floors):
        # a slices-only bundle: the listing and every per-arch slice enter by content
        slim = os.path.join(ddir, "slim")
        listing = os.path.join(ddir, bundle_pins.SLIM_FILE)
        names = sorted(os.listdir(slim))
        _memo("bundlekeys")["v"] += tuple(
            (p, tuple(stat_key(p) or ())) for p in
            [listing] + [os.path.join(slim, n) for n in names])
        chosen.append(("slices", digest(listing), [(n, digest(os.path.join(slim, n))) for n in names]))
    pipes = [n for n in sorted(os.listdir(ddir)) if n.startswith("pipes") and n.endswith(".json")]
    _memo("bundlekeys")["pipes"] = (ddir, tuple(pipes))  # one added after: re-listed
    _memo("bundlekeys")["v"] += tuple((os.path.join(ddir, n),
                                       tuple(stat_key(os.path.join(ddir, n)) or ()))
                                      for n in pipes)
    chosen += [(n, digest(os.path.join(ddir, n))) for n in pipes]
    return got[1] + ";" + hashlib.sha256(json.dumps(chosen).encode()).hexdigest()[:24]


def _digest_classes(digests: dict) -> dict:
    """``{path in the bundle: its class}`` for each file of ``digests`` that holds a dict of digests, so a
    file checked by its joined pin and its versioned twin checked by sha256 against it hold the same
    digests. A pass goes over the files in order, and for each over every file in order: when the other
    file's digest of a kind equals one of this file's (``other.get(kind) == value``), this file takes
    all of the other's digests, and the other's replaces this file's own where the two differ in a kind.
    bundle() gives str digests only. A pass after which every class holds the very same digest objects
    under the same kinds would repeat exactly, as long as comparing two digests gives the same answer each
    time, so the merging ends there, or after one pass per file as it always has. The check is by
    identity, not ``==``, because a value equal to the one it replaced may still compare differently."""
    rels = [r for r, d in digests.items() if isinstance(d, dict)]
    classes = [dict(digests[r]) for r in rels]
    for _ in range(len(classes)):
        before = [dict(c) for c in classes]
        for a in range(len(classes)):
            for b in range(len(classes)):
                if any(classes[b].get(k) == v for k, v in classes[a].items()):
                    classes[a].update(classes[b])
        if all(len(c) == len(o) and all(c[k] is v for k, v in o.items()) for c, o in zip(classes, before)):
            break
    return dict(zip(rels, classes))


def loaded_from_roots(rts) -> None:
    """Every module the verifier imports by a name its trees define comes from those trees (a stale
    PYTHONPATH would run unhashed code); raises otherwise."""
    import sys
    names = {}
    for _n, r in rts:
        if not r or _n not in ("tools", "stall", "timing"):
            continue  # module dirs (rsi_core, kernelbox: below)
        real = os.path.realpath(r)
        for e in os.listdir(r):
            stem = e[:-3] if e.endswith(".py") else e
            if e.endswith(".py") or os.path.isfile(os.path.join(r, e, "__init__.py")):
                names.setdefault(stem, set()).add(real)
    names.setdefault("rsi_core", set()).update(os.path.dirname(r) for n, r in rts if n == "core")
    names.setdefault("kerneltools", set()).update(os.path.dirname(r) for n, r in rts if n == "kerneltools")
    dir_real = {}  # one realpath per module directory: a file that is not a link resolves as its dir does
    for mod, m in list(sys.modules.items()):
        top = mod.split(".", 1)[0]
        f = getattr(m, "__file__", None)
        if not names.get(top) or not f:
            continue
        real = _file_realpath(f, dir_real)
        if not any(real == d or real.startswith(d.rstrip("/") + "/") for d in names[top]):
            raise RuntimeError("%s is loaded from %s, outside the verifier's trees" % (mod, real))


def _file_realpath(f: str, dir_real: dict) -> str:
    """``os.path.realpath(f)``: the realpath of f's directory (memoized in ``dir_real`` for one pass) joined
    with its name, which is what realpath appends for a component that is not a link."""
    d, name = os.path.split(f)
    if not os.path.isabs(d) or not name or name in (".", "..") or os.path.islink(f):
        return os.path.realpath(f)
    real_d = dir_real.get(d)
    if real_d is None:
        real_d = dir_real[d] = os.path.realpath(d)
    return os.path.join(real_d, name)


def _bin_keys() -> dict:
    out = {}
    for role, p in binaries_spelled():
        r = os.path.realpath(p) if p else None
        out[role] = (r, tuple(stat_key(r) or ())) if r else None
    return out


def _ldd(path):
    """Inspect a verifier-owned binary in an isolated child of our trusted interpreter.

    A worker's compiler sandbox cannot read the verifier's own binaries. This fixed metadata probe
    runs outside that inner tool sandbox, as our interpreter does; it never runs posted kernel code
    or changes the roots of any compiler or ordinary tool. The outer session jail still applies.
    """
    import subprocess
    import sys
    return subprocess.run(
        [sys.executable, "-I", "-S", "-c",
         "import os, sys; os.execvp('ldd', ['ldd', sys.argv[1]])", path],
        capture_output=True, text=True, timeout=30)


def _dynamic_elf(path) -> bool:
    """Whether an ELF has a dynamic segment; an unreadable or malformed ELF raises."""
    with open(path, "rb") as stream:
        if stream.read(4) != b"\x7fELF":
            return False
        from elftools.elf.elffile import ELFFile
        stream.seek(0)
        return any(segment["p_type"] == "PT_DYNAMIC" for segment in ELFFile(stream).iter_segments())


def _libs_digest(bins) -> str:
    """The shared libraries the binaries map under this environment (ldd), and every LD_PRELOAD file, by
    content; memoized under the binaries' stat keys and the two variables."""
    pre = (os.environ.get("LD_PRELOAD") or "").replace(":", " ").split()
    key = (tuple((r, p, tuple(stat_key(p) or ())) for r, p in bins if p),
           os.environ.get("LD_LIBRARY_PATH"),
           tuple((p, tuple(stat_key(p) or ())) for p in pre))
    m = _memo("libs")
    k0 = m.get("key")
    if k0 and k0[:3] == key and all(tuple(stat_key(p) or ()) == st for p, st in k0[3]):
        return m["v"]  # same binaries, env and library files
    libs = set()
    for _r, p in bins:
        if not p or not _dynamic_elf(p):
            continue  # static or not ELF, such as a Mac's binaries and its remote CUDA shims: no library
        r = _ldd(p)
        out = r.stdout
        if "not a dynamic executable" in (r.stdout + r.stderr):
            if not _dynamic_elf(p):
                continue  # static (or not ELF): maps no library
            raise RuntimeError("ldd %s could not inspect a dynamic ELF: its libraries are unknown" % p)
        if r.returncode != 0 or not out.strip() or "=> not found" in out:
            raise RuntimeError("ldd %s failed (rc %s): the libraries it maps are unknown"
                               % (p, r.returncode))
        for line in out.splitlines():
            parts = line.split()
            path = parts[2] if "=>" in parts and len(parts) > 2 else (parts[0] if parts else "")
            if path.startswith("/") and os.path.isfile(path):
                libs.add(os.path.realpath(path))
    for p in pre:
        libs.add(os.path.realpath(p) if os.path.isfile(p) else "missing:" + p)
    h = hashlib.sha256()
    for p in sorted(libs):
        h.update(("%s\0%s\n" % (os.path.basename(p),
                                  content_sha(p) if not p.startswith("missing:") else p)).encode())
    m["key"], m["v"] = key + (tuple((p, tuple(stat_key(p) or ())) for p in sorted(libs)),), \
        h.hexdigest()[:24]
    return m["v"]


def _interpreter() -> str:
    """The interpreter that runs the verifier: its version and its binary's bytes (a venv's link
    resolved), counted by its bytes. On a box that gives serves no view of their own, every
    venv runs one shared interpreter, and a person's chmod to the same mode, utime to the same times
    or hard link moves its ctime without changing a byte; noted as an input's newer ctime, that would
    make every older verifier process stale until it restarts (_stale_process). So after this
    process's first look, a moved stat is hashed again, and only other bytes raise the ctime it
    notes, as a schema's moved identity is handled. The identity keeps the first look's
    bytes, the ones the process runs. The ctime is noted again on every call, because each walk
    starts the newest ctime afresh (identity()), so other bytes keep the process stale for good. A
    venv link that comes to name another interpreter's bytes counts as other bytes too, whatever that
    file's own ctime, also when it moved before this first look, which can come long after the start
   : the bytes the process runs are then /proc/self/exe's. A stat is remembered only once
    settled (_settled), as content_sha remembers a digest, so a write that keeps the stat inside its
    clock tick is hashed again."""
    import sys
    exe = os.path.realpath(sys.executable)
    try:
        st = os.stat(exe)
    except OSError:
        raise FileNotFoundError(exe) from None
    key = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    m = _memo("interpreter")
    if not m:                                   # this process's first look
        sha = content_sha(exe, newest={})       # its ctime is judged here, not noted as any input's
        same, ran = _running_file(st)
        ran = ran or sha                        # the bytes this process runs
        try:                                    # replaced between the stat and the hash
            again = os.stat(exe)
            moved = [again.st_dev, again.st_ino, again.st_size, again.st_mtime_ns,
                     again.st_ctime_ns] != key
        except OSError:
            moved = True
        if ran != sha or moved:                 # the path names other bytes: not the ones this runs
            noted = time.time_ns()
        elif same is None or st.st_mtime_ns > started_ns():
            noted = st.st_ctime_ns              # unproven, or written since the start: as any input's
        else:
            # the path names the running bytes, written before the start: a ctime after the start is
            # a chmod, utime or link
            noted = min(st.st_ctime_ns, started_ns())
        m.update(exe=exe, key=None, sha=ran, noted=noted)
    elif exe != m["exe"]:                       # the link names another file now; read, not noted
        if _hash_file(exe, "sha256") != m["sha"]:   # another interpreter's bytes: not the ones this runs
            m["noted"] = max(m["noted"], time.time_ns())
        m.update(exe=exe, key=None)
    elif key != m["key"] and _hash_file(exe, "sha256") != m["sha"]:
        m["noted"] = max(m["noted"], st.st_ctime_ns)     # other bytes: a change after the start
    m["key"] = key if _settled(key) else None
    newest = _memo("newest")
    if m["noted"] > newest.get("ns", 0):
        newest["ns"] = m["noted"]
    return hashlib.sha256(("%s\0%s" % (sys.version, m["sha"])).encode()).hexdigest()[:24]


def _running_file(st) -> tuple:
    """``(same, sha)`` for the interpreter this process runs (/proc/self/exe, which opens the inode it
    was started from even after a rename over it), given ``st``, its path's stat: ``(True, None)``
    when the path is that file, with no read; ``(False, sha256)`` when the path names another file;
    ``(None, None)`` with no /proc, where nothing proves which bytes run. A venv's link resolves to the
    running file itself, so the bytes are read only when that link moved before the first look, or
    where a launcher pointed sys.executable at a copy (serve/person_view.py), whose bytes then match.
    An unreadable running file gives a sha no file's digest equals, so the process counts as stale
    rather than vouch for the path's bytes."""
    try:
        run = os.stat("/proc/self/exe")
    except OSError:
        return None, None
    if (run.st_dev, run.st_ino) == (st.st_dev, st.st_ino):
        return True, None
    try:
        return False, _hash_file("/proc/self/exe", "sha256")
    except OSError:                             # bytes it cannot vouch for: never the path's
        return False, "unreadable:/proc/self/exe"


def site_dirs() -> list:
    """Every site directory on sys.path (site-packages or dist-packages), resolved and sorted: where the
    third-party packages the verifier imports (numpy, zstandard, ...) are installed. site.py sets them
    at start, so every process of one interpreter and venv names the same ones."""
    import sys
    out = set()
    for p in sys.path:
        if os.path.basename(os.path.normpath(p or ".")) in ("site-packages", "dist-packages") \
                and os.path.isdir(p):
            out.add(os.path.realpath(p))
    return sorted(out)


def _installed() -> str:
    """Every distribution in the site directories by its RECORD, which lists each file it installed
    with the file's sha256; an egg, or a distribution without a RECORD, by its name only, so a file
    edited by hand there is not seen. Memoized under the RECORDs' stat keys, which also note their
    ctimes for _stale_process, so an install or a reinstall after start makes the process stale. The
    site directory's own stat is not read, because its ctime moves with any new entry, such as a
    top-level module's __pycache__. A distribution this process saw that is gone from a site
    directory still on the path is named in _memo("site_ever") instead."""
    rows, now, dirs = [], set(), site_dirs()
    for d in dirs:
        for name, kind, rec in _treewalk.iter_site_dists(d):
            if kind == "dist":
                rows.append((name, rec, tuple(stat_key(rec) or ())))
            else:
                rows.append((name, None, ()))
            now.add(os.path.join(d, name))
        rows.append((d, None, ()))
    ever = _memo("site_ever")
    ever.setdefault("v", set()).update(now)
    ever["gone"] = sorted(p for p in ever["v"] - now if os.path.dirname(p) in dirs)
    key = tuple(rows)
    m = _memo("installed")
    if m.get("key") != key:
        h = hashlib.sha256()
        for name, rec, rkey in rows:
            what = content_sha(rec) if rec and rkey else ("no RECORD" if rec else "egg")
            h.update(("%s\0%s\n" % (name, what)).encode())
        m["key"], m["v"] = key, h.hexdigest()[:24]
    return m["v"]


def _compute() -> dict:
    _memo("bundlekeys").clear()  # bundle() sets it; a stub bundle has none
    _memo("binkeys")["v"] = _bin_keys()  # before they are hashed: a rename after shows
    bins = binaries()
    rts = roots()
    loaded_from_roots(rts)
    digests = {}  # one walk per tree: two names may resolve to one (schemas and rw_synth)
    for _name, r in rts:
        if r and r not in digests:
            digests[r] = tree_digest(r)
    trees = {name: (digests[r] if r else "absent") for name, r in rts}
    _memo("computed")["trees"] = trees  # the digests in hand, which _stale_process's skip compares
    bund = bundle()
    _memo("places")["v"] = [(n, os.path.realpath(r)) for n, r in rts if r] + \
        [("bundle", os.path.realpath(str(_sched()._sched_data_dir())))]
    env = env_tuple()  # last: every module above is loaded
    return {"trees": trees, "bundle": bund,
            "env": hashlib.sha256(json.dumps(env).encode()).hexdigest()[:24],
            "binaries": {role: (content_sha(p) if p else "absent") for role, p in bins},
            "libs": _libs_digest(bins), "python": _interpreter(), "site": _installed()}


def _unmoved() -> tuple | None:
    """What identity() reads besides its key, the trees and the bundle's files, cheap to take again: where
    the trees resolve, each binary's path and stat key, the library search variables, the installed
    packages, the libraries and the interpreter (each memoized under its files' stat keys), this process
    (a forked child computes its own), and every loaded module by its name and its ``__file__`` string
    (_loaded), so a module loaded or reloaded from another path computes. That string is not the realpath
    loaded_from_roots judges: a module imported through a link outside the trees, the link then moved
    off a tree, keeps its string, so served reads do not see that until the backstop is due (at most
    120 s after the last walk that agreed with the watch). Equal tuples say none of them moved; None,
    when a part cannot be read, equals none."""
    try:
        keys = _bin_keys()
        bins = [(role, k[0] if k else None) for role, k in keys.items()]  # binaries(), resolved once
        return (tuple(roots_spelled()), keys, os.environ.get("LD_PRELOAD"),
                os.environ.get("LD_LIBRARY_PATH"), _installed(), _libs_digest(bins), _interpreter(),
                os.getpid(), _loaded())
    except Exception:  # noqa: BLE001 - unknown: no answer is served on it
        return None


def _sealed() -> bool:
    """This process runs from a deployed image, whose code, tables and tools stay as they are while it runs
    (KBOX_IDENTITY_WATCH=sealed, which only an image sets). The file watch cannot vouch there, because
    the container's file system is not one it knows, and looking at every file again on every call took
    about 80% of a SASS patch on Modal."""
    return os.environ.get("KBOX_IDENTITY_WATCH", "").strip().lower() == "sealed"


def _sealed_key() -> tuple:
    """What can still change in a sealed process: its environment. Every module it loads is the image's."""
    return env_tuple(), str(_sched()._sched_data_dir())


def identity(arch: str | None = None, *, capture: bool = False) -> dict | None:
    """The verifier identity (_identity), computed once per process in a sealed image."""
    if not _sealed():
        return _identity(arch, capture=capture)
    held = _memo("sealed")
    if held.get("identity_key") == _sealed_key():
        ident = held["identity"]
        if capture:
            # a capture vouches for a record, so it asks what _identity's capture asks, whichever call held
            # the identity first (a lookup holds it without asking)
            try:
                with _LOCK:
                    why = _capture_refusal(ident, held["identity_key"])
            except _Unusable:
                raise
            except (Exception, SystemExit) as e:
                why = "no identity: %s: %s" % (type(e).__name__, e)
            _refused(why)
            if why is not None:
                return None
        shared = _SHARED.get()
        if shared is not None and shared.open:
            shared.seen.append(ident)
        return ident
    got = _identity(arch, capture=capture)
    if got is not None:
        held.update(identity=got, identity_key=_sealed_key())
    return got


def _identity(arch: str | None = None, *, capture: bool = False) -> dict | None:
    """The verifier identity, or None when any part fails; ``arch`` and ``capture`` are accepted and
    ignored. Two failures raise rather than read as no identity: a libidwalk that is missing or stale
    raises rsi_core.idwalk.Unusable, naming `make idwalk-native`, and a difference between the
    native and Python walks under RSI_IDWALK_NATIVE=shadow-strict raises rsi_core.idwalk.ShadowMismatch,
    a BaseException that no handler here catches.

    A read that is no capture and not inside walked_fresh gets its last answer again, without computing
    it, while all of these hold, and computes it otherwise: the file watch is quiet (_watch_quiet: it
    vouches for every tree, drained clean, its backstop not due); every file the answer's bundle read,
    or could have read in its place (an artifact's other spelling, a pipes*.json added), stats as it did
    then (_bundle_moved); and _unmoved, taken before the walk that computed the answer, is the same now
    (where the trees and the binaries resolve, the binaries' stat keys, the library search variables,
    the installed packages, the libraries, the interpreter, this process, and every loaded module by its
    file). The key holds the rest: the environment and the bundle's directory. A computed answer took 8
    to 12 ms with the watch vouching (load 20 to 35), a served one about 3 ms. The trees enter by the
    watch's vouch either way, so a change the watch misses stays unseen until the backstop is due (120 s
    after the last agreeing walk) or its walk finds it (within 240 s), as it did before."""
    try:
        with _LOCK:
            ids = _memo("ids")
            key = (env_tuple(), str(_sched()._sched_data_dir()))
            shared = None if capture else _SHARED.get()
            if shared is not None and not shared.open:
                shared = None
            guard = None
            if shared is not None:
                guard = _served_guard()
                got = shared.ids.get(key)
                if got is not None and got[0] == guard and _stated(got[2]) == got[2] and not _FRESH.get():
                    shared.seen.append(got[1])
                    return got[1]
            hit = ids.get(key)
            now = time.monotonic()
            if not capture and hit is not None and now - hit[0] < REWALK_S:
                return hit[1]
            if not capture and not _FRESH.get() and hit is not None and hit[1] is not None \
                    and hit[2] is not None and _watch_quiet() and hit[2] == _unmoved() \
                    and not _bundle_moved(hit[3]):
                _memo("computed")["trees"] = hit[1]["trees"]  # in hand, for _stale_process
                if shared is not None:
                    shared.ids[key] = (guard, hit[1], hit[3].get("v"))
                    shared.seen.append(hit[1])
                return hit[1]
            before = _unmoved()  # before the walk, so a move during it is never filed as unmoved
            _memo("newest")["ns"] = 0
            why = None
            try:
                # batched: the walk's new digests reach the shared disk memo in one write per
                # directory as the walk ends, rather than one write per newly hashed file. Only the
                # walk enters it, so an answer from a memo above never writes or waits on the memo.
                with _rsi_identity.batched():
                    _watch_begin()
                    ident = _compute()
                    if ident is not None and _moved_since_walk():
                        ident, why = None, "a save landed while the trees were walked"
                    elif ident is not None:
                        _watch_vouch()
            except _Unusable:
                # libidwalk missing or stale (said with its fix): never read as no identity
                raise
            except (Exception, SystemExit) as e:  # a resolver that exits: no identity
                ident, why = None, "no identity: %s: %s" % (type(e).__name__, e)
            ids[key] = (now, ident, before, dict(_memo("bundlekeys")))  # this answer's own bundle files
            if shared is not None:
                # the bundle keys as this compute read them, so an edit since its hashing shows
                shared.ids[key] = (guard, ident, ids[key][3].get("v"))
                shared.seen.append(ident)
            if capture and ident is not None:
                why = _capture_refusal(ident, key)
                if why is not None:
                    ident = None
            if capture:
                _refused(why)
            return ident
    except _Unusable:
        raise
    except (Exception, SystemExit) as e:
        if capture:
            _refused("no identity: %s: %s" % (type(e).__name__, e))
        return None


def _capture_refusal(ident: dict, key) -> str | None:
    """Why a capture may not vouch for ``ident``, computed under ``key``, or None: this process may not vouch
    (_stale_process), or an engine it loaded ran under other inputs, or under none it could name
    (engine_loaded keeps the error's text, under any environment), so its decisions are not what the
    identity names."""
    why = _stale_process()
    engines = _memo("engines")
    lost = next((s for s in engines.values() if isinstance(s, str)), None)
    if why is None and lost is not None:
        why = "an engine this process loaded ran under no identity: %s" % lost
    elif why is None and any(s != ident for (_ekey, eenv), s in engines.items() if eenv == key):
        why = "an engine this process loaded ran under another identity"
    return why


def _watch():
    """What the file watch vouches for (by root: the digest, the walk's stat keys and its newest
    ctime), else None: never armed, turned off, still arming, or inherited from the process this one
    forked from. Callers keep the dict it returns: turning the watch off drops it from the memo, never
    changes it."""
    w = _memo("watch")
    vouched = w.get("vouched")
    if not vouched or w.get("off") or w.get("pid") != os.getpid():
        return None
    return vouched


def _watch_begin() -> None:
    """Before an identity walks: arm the file watch in a process that has not tried yet, so the first
    walk is the one it vouches for; else drain it, turning it off on any change, and check it against
    a walk when the last check is old (_watch_due)."""
    from kerneltools.sassedit import identity_watch as _iw
    w = _memo("watch")
    if w.get("pid") is not None and w["pid"] != os.getpid():
        # a forked child: the inherited descriptor would read the parent's events, so it arms a watch
        # of its own; a change the parent's watch saw still makes it stale
        state, stale = w.get("state"), w.get("stale")
        if state is not None:
            _iw.close(state, forked=True)
        w.clear()
        if stale:
            w["stale"] = stale
    if w.get("pid") is None:
        rts = frozenset(r for _n, r in roots() if r)  # raises before the try is spent: the next call arms
        w["pid"] = os.getpid()
        if os.environ.get("KBOX_IDENTITY_WATCH", "1") == "0":
            w["off"] = "KBOX_IDENTITY_WATCH=0"
            return
        state, why = _iw.arm(sorted(rts), skip_dir, skip_file)
        if state is None:
            w["off"] = why
            return
        # the watch's own lock, never _LOCK: an operation thread's drain or the backstop's compare may
        # hold it when another thread forks, and a forked child arms a fresh watch with a fresh lock
        w.update(state=state, roots=rts, pending={}, lock=threading.RLock())
        return
    _watch_drain()
    _watch_due(w)


def _watch_drain() -> None:
    """Drain an armed watch in the process that armed it, and stat what it watches through a path (each
    root, each symlink in the trees); any change, an overflow, or a root or link that now names other
    files turns it off and makes the process stale, as a save after the start does."""
    from kerneltools.sassedit import identity_watch as _iw
    w = _memo("watch")
    lock = w.get("lock")
    if lock is None or w.get("pid") != os.getpid():
        return  # never armed, or a forked child's copy, which never reads its parent's events
    with lock:  # _stale_process drains from callers that do not hold _LOCK
        if w.get("state") is None or w.get("off"):
            return
        why = _iw.drain(w["state"], skip_dir, skip_file) or _iw.anchors_moved(w["state"])
        if why is not None:
            _watch_off(w, why, stale=True)


def _watch_off(w: dict, why: str, stale: bool) -> None:
    """Turn the watch off for good in this process: every identity walks from now on."""
    from kerneltools.sassedit import identity_watch as _iw
    with w.get("lock") or contextlib.nullcontext():
        # stale before off: a child forked between the two writes keeps the stale reason, which is all
        # a forked child keeps of its parent's watch
        if stale:
            w["stale"] = why
        w["off"] = why
        w.pop("vouched", None)
        w.pop("pending", None)
        state = w.pop("state", None)
        if state is not None:
            _iw.close(state)


def _watch_vouch() -> None:
    """After an armed watch's first whole walk and its re-check: vouch for every watched tree once the
    watch shows no change since it was armed. That walk is the first check (_watch_due)."""
    w = _memo("watch")
    if w.get("state") is None or w.get("off") or w.get("vouched") or w.get("pid") != os.getpid():
        return
    _watch_drain()
    if w.get("off"):
        return
    rts = {r for _n, r in roots() if r}
    pending = w.get("pending") or {}
    # every tree read now was armed (a root that came since was never watched) and walked since the arm
    if not rts <= w["roots"] or not rts <= set(pending):
        return
    w["checked"] = time.monotonic()  # first: _watch_quiet reads both without _LOCK
    w["vouched"] = {r: pending[r] for r in rts}


def _watch_due(w: dict) -> None:
    """The backstop: once the last walk that agreed with the watch is BACKSTOP_S old, an identity starts
    one in a thread of its own, off the identity's own calls, which ends when it has compared; once it
    is twice that old (the process sat idle, or the thread could not take its locks), the identity
    checks first itself. Either way it first ends the stale check's skip of the module scans
    (_stale_process), so they run in full before the backstop renews the watch. No thread outlives its
    walk: a serve's warm parent forks only when no thread is left running (serve/zygote.py)."""
    vouched = _watch()
    if vouched is None:
        return
    age = time.monotonic() - w["checked"]
    if age >= BACKSTOP_S:
        _memo("scanned").clear()
    if age >= 2 * BACKSTOP_S:
        _backstop_check(w, vouched, _backstop_walk(vouched))
    elif age >= BACKSTOP_S and not w.get("checking"):
        w["checking"] = True
        try:
            threading.Thread(target=_backstop, args=(w, vouched), name="kbox-identity-backstop",
                             daemon=True).start()
        except RuntimeError:  # no thread to be had: check here, so the watch is never left unchecked
            w["checking"] = False
            _backstop_check(w, vouched, _backstop_walk(vouched))


def _backstop_walk(vouched: dict):
    """``(when it began, {root: the walk's stat keys})`` of the vouched trees, or (when, None) when one
    could not be walked; takes no lock."""
    began = time.monotonic()
    try:
        return began, {r: {rel: k for rel, _p, k in _walk(r, newest={})} for r in vouched}
    except OSError:
        return began, None


def _backstop_check(w: dict, vouched: dict, walked) -> None:
    """Compare a backstop walk with what the watch vouches for, under the watch's own lock (never _LOCK,
    which a fork's child may need): a difference the watch raised no event for turns it off for good and
    makes the process stale; agreement is the latest check."""
    began, now = walked
    with w["lock"]:
        if _memo("watch") is not w or w.get("vouched") is not vouched or w.get("off"):
            return
        _watch_drain()
        if w.get("off"):
            return
        if now is None or any(now[r] != vouched[r][1] for r in vouched):
            _watch_off(w, "the backstop walk saw a change the file watch missed", stale=True)
            return
        w["checked"] = max(w["checked"], began)


def _backstop(w: dict, vouched: dict) -> None:
    """The backstop's thread: one walk without any lock, then the compare under the watch's own lock
    alone, so a fork cut while it runs never leaves a child waiting on a lock the child needs."""
    try:
        _backstop_check(w, vouched, _backstop_walk(vouched))
    finally:
        w["checking"] = False


def _watch_close() -> None:
    w = _memo("watch")
    if w.get("pid") == os.getpid():
        _watch_off(w, "closed", stale=False)


def _fresh_identity():
    """identity() from a walk of the trees now, even inside a shared_walk block, never its last answer
    served again (walked_fresh)."""
    token, fresh = _SHARED.set(None), _FRESH.set(True)
    try:
        return identity()
    finally:
        _FRESH.reset(fresh)
        _SHARED.reset(token)


class _Walk:
    """What a shared_walk block served. ``moved``, read when the caller acts on its judgement, walks
    once more and is True when the identity now is not every one the block returned."""

    def __init__(self, served: _Served):
        self._served, self._moved = served, None

    @property
    def moved(self) -> bool:
        if self._moved is None:
            served = list(self._served.seen)
            # nothing served, nothing judged under an identity: no walk
            now = _fresh_identity() if served else None
            self._moved = any(i != now for i in served)
        return self._moved


@contextlib.contextmanager
def shared_walk():
    """One judgement's identity reads share one walk of the trees. Inside the block, the first
    non-capture identity() reads as one outside a block does (it walks, or gets identity()'s last answer
    while nothing that answer was computed from moved), and every later one returns that answer while
    the locators and binaries still stat the same (_served_guard) and so do the answer's own bundle
    files (_stated), else reads again; a capture always walks. The block's ``moved``, read before
    acting on the judgement, walks once more and is True if the identity changed, so a save landing
    inside the block reads as a change, as one landing between two walks did. A verdict judged
    over many records (one lookup per kernel, each reading the identity) then costs at most two walks
    instead of one per record, and a judgement that read no identity costs none.
    A nested block reads the outer block's walk, and its ``moved`` compares what has been served so
    far.

    The contract is the identity at the block's first read and at ``moved``. A change made and undone
    between them is not seen, as one undone between two walks never was. That cannot verify wrong
    bytes, because a judgement runs no verifier code: it compares the identity records were written
    under with the verifier's, and both ends of the block say the verifier is that one. A block that
    does wrap verifier code (the inline-SASS driver's _verify_then_stamp wraps verify-applied) stays
    safe only while no non-capture read comes before the record's fresh re-check (walked_fresh):
    such a read would be served the block's first answer, so a value kept under it could outlive a
    save that overtook it."""
    outer = _SHARED.get()
    if outer is not None and outer.open:
        yield _Walk(outer)
        return
    served = _Served()
    token = _SHARED.set(served)
    try:
        yield _Walk(served)
    finally:
        served.open = False
        _SHARED.reset(token)


@contextlib.contextmanager
def walked_fresh():
    """Inside this block every non-capture identity() walks the trees now, as it does outside any
    shared_walk block, even where an open shared_walk block already holds an answer. The walk's answer
    then serves that block's later reads, and its ``moved`` compares it too. A writer's re-check of the
    identity it records under (verdict.record_verified) runs in here, so a record is never written on a
    served answer, while the reads after the record share the writer's walk."""
    token = _FRESH.set(True)
    try:
        yield
    finally:
        _FRESH.reset(token)


def _refused(why: str | None) -> None:
    """Remember why the last capture refused and say it on stderr once per reason, so a serve that cannot
    vouch says so."""
    m = _memo("why")
    m["last"] = why
    if why and why not in m.setdefault("said", set()):
        m["said"].add(why)
        import sys
        from kerneltools.sassedit import session as _session
        _session.emit("verdict store: this process records nothing verified: %s" % why,
              file=sys.stderr, flush=True)


def last_refusal() -> str | None:
    """Why the last :func:`identity` capture refused, or None."""
    return _memo("why").get("last")


def _moved_since_walk() -> bool:
    """An input changed since _compute walked it: the whole set re-stated, then compared with the stat
    keys the digests were taken under (a lookup racing a save reads no identity). A tree the file watch
    vouches for is not re-stated: the watch is drained instead, and any change in it moves."""
    vouched = _watch()
    if vouched is not None:
        _watch_drain()
        if _memo("watch").get("off"):
            return True
    served = set(vouched or ())
    nows = []
    for _name, r in roots():
        if not r or r in served:
            continue
        now = {}
        for rel, p, key in _walk(r):  # the manifest's own spelling
            if p is None:
                now[rel] = key  # a directory link: its target
            elif key is None:
                now[rel] = "unreadable"  # a dangling link, an unreadable file
            else:
                now[rel] = key
        nows.append((r, now))
    for r, now in nows:
        man = _memo("trees").get(r) or {}
        if set(now) != set(man):
            return True
        for rel, val in now.items():
            got = man[rel]
            if (got[1] if got[0] is None else got[0]) != val:
                return True
    # the binaries, and the bundle's files: one renamed into place between hashing and this re-check
    keys = _memo("binkeys").get("v")
    if keys is not None and keys != _bin_keys():
        return True
    return _bundle_moved(_memo("bundlekeys"))


def _bundle_moved(bk: dict) -> bool:
    """A file of the bundle moved since bundle() noted it in ``bk`` (_memo("bundlekeys")): each file it
    read or could have read in its place, by its stat key then, and the pipes*.json listing of the
    bundle's directory."""
    pipes = bk.get("pipes")
    if pipes is not None and pipes[1] != tuple(n for n in sorted(os.listdir(pipes[0]))
                                               if n.startswith("pipes") and n.endswith(".json")):
        return True
    v = bk.get("v")
    return v is not None and v != _stated(v)


def _late_module_links(start: int) -> bool:
    """A symlink on a loaded verifier module's import path made after ``start``: a fresh resolve follows
    the new link, so only the link's age shows the module came from the old target."""
    import sys
    rts = tuple(r.rstrip("/") + "/" for _n, r in roots() if r)
    seen = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        d = os.path.dirname(os.path.abspath(f))
        if d in seen:
            continue
        seen.add(d)
        if not (os.path.realpath(d) + "/").startswith(rts):
            continue
        try:
            if _late_ctime(d, start):
                return True
        except OSError:
            return True
    return False


def _watch_quiet() -> bool:
    """The file watch this process armed vouches for every tree read now, drained with no change, and
    the last walk that agreed with it is under BACKSTOP_S old, so its backstop is not due. False when
    the watch is off, a forked child's inherited copy, still arming, saw a change, or the backstop is
    due or overdue."""
    _watch_drain()
    vouched = _watch()
    return vouched is not None and \
        time.monotonic() - _memo("watch")["checked"] < BACKSTOP_S and \
        all(r in vouched for _n, r in roots() if r)


def _loaded() -> tuple:
    """Every loaded module by its name and the file it was loaded from, so a module loaded since, or one
    reloaded from another file, gives another tuple."""
    import sys
    return tuple((n, getattr(m, "__file__", None)) for n, m in list(sys.modules.items()))


def _stale_process() -> str | None:
    """Why this process may not vouch until it restarts, or None (_stale_process_now). A sealed image's
    process that was found sound stays so until its environment changes."""
    if not _sealed():
        return _stale_process_now()
    held = _memo("sealed")
    if held.get("sound_key") == _sealed_key():
        return None
    why = _stale_process_now()
    if why is None:
        held["sound_key"] = _sealed_key()
    return why


def _stale_process_now() -> str | None:
    """Why this process may not vouch until it restarts, or None: an input changed after it started (by
    ctime), a file or module it saw is gone, or the environment differs from the one the verifier's
    modules were imported under. A change the file watch saw counts as one after the start, even one
    undone since (a file made and removed between two drains), but an event on a file the walk skips (a
    doc, a test, or an editor's temp file or swap file for one, skip_file) is none.

    The scans of the loaded modules (undeclared knobs, late links on their paths, stale bytecode, files
    gone) took about 15 ms of a 23 ms check with the serve's and the solver's modules loaded. They are
    skipped while all of these hold: _watch_quiet; the last full scan, which found nothing, began under
    BACKSTOP_S ago, in this process; no module has loaded, or reloaded from another file, since; and
    the tree digests in hand (_compute's) are the ones it found nothing under, so any walk that gives
    other digests scans again before the next answer. A backstop that comes due ends the skip before it
    renews the watch (_watch_due). Every other check runs on every call. A change to a loaded module's
    file that the watch reports makes the process stale at the next drain. One the watch never reports
    (a rewritten .pyc, a link made on a module's path) is scanned for at the first call once the last
    full scan is BACKSTOP_S (120 s) old or the backstop is due, whichever comes first. A tree file the
    watch misses is found by the backstop's walk within twice that (240 s), the window the tree digests
    already have (tree_digest)."""
    _watch_drain()
    watched = _memo("watch").get("stale")
    if watched:
        return watched
    import sys
    began, last = time.monotonic(), _memo("scanned")
    scanned = (os.getpid(), _loaded(), _memo("computed").get("trees"))
    scan = last.get("v") != scanned or began - last.get("at", float("-inf")) >= BACKSTOP_S or \
        not _watch_quiet()
    if _memo("newest")["ns"] > started_ns():
        return "a verifier input changed after this process started"
    for k in sorted(OUTSIDE_READS):
        v = os.environ.get(k)
        if not v:
            continue
        p, was = _outside_at(k, v)
        try:
            # another file now (a symlink anywhere on the way retargeted, or another cwd), or this one
            # rewritten
            st = os.stat(p)
            changed = (st.st_dev, st.st_ino) != was or st.st_ctime_ns > started_ns()
        except OSError:
            changed = was is not None
        try:
            # a symlink on the spelled path made after the start, before the inode above was taken
            changed = changed or _late_ctime(p, started_ns())
        except OSError:
            pass
        if changed:
            return "the file %s names changed after this process started" % k
    for root, ever in _memo("ever").items():
        if not ever <= set(_memo("trees").get(root) or ()):
            return "a file of %s this process saw is gone" % root
    gone = _memo("site_ever").get("gone")
    if gone:
        return "an installed package this process saw is gone: %s" % os.path.basename(gone[0])
    env0 = _memo("env0").get("t")
    if env0 is not None:
        keep = _relevant()
        moved = sorted(k for k in set(env0) | set(os.environ)
                       if keep(k) and os.environ.get(k) != env0.get(k))
        if moved:
            return "the environment changed since the solver imported: %s" % ", ".join(moved)
    und = undeclared_reads() if scan else ()
    if und:
        return "a loaded module reads knobs env.tsv does not declare: %s" % ", ".join(sorted(und))
    m0 = _memo("env0")
    snap = m0.get("trees")
    rts = roots_spelled()
    if isinstance(snap, str):
        return "the verifier's trees did not resolve at the first solver call (%s)" % snap
    from kerneltools.sassedit import session as _session
    early = _session.DEFAULT.identity_memo.get("early")
    if isinstance(early, str):
        return "the trees did not resolve when kerneltools.sassedit imported (%s)" % early
    if _session.DEFAULT.identity_memo.get("early_late"):
        return "a solver module was loaded before kerneltools.sassedit imported"
    pre = _session.DEFAULT.identity_memo.get("early_before")
    if pre:
        # the import snapshot could not resolve the solver's roots
        solver = tuple(r.rstrip("/") + "/" for n, r, _s in rts
                       if r and n in ("tools", "stall", "timing"))
        if solver and any(f.startswith(solver) for f in pre):
            return ("a solver module was loaded before kerneltools.sassedit imported, "
                    "while the solver's trees did not resolve")
    now = _snap_roots(rts)
    for old, when in ((early, "import"), (snap, "first solver call")):
        moved = sorted(n for n, v in (old or {}).items() if n in now and now[n] != v)
        if moved:
            return "the %s tree moved since the %s snapshot" % (", ".join(moved), when)
    start = started_ns()
    late = [n for n, r, sp in rts if r and _late_ctime(sp, start)]
    if late:
        return "a symlink on the %s path was made after this process started" % ", ".join(late)
    if scan and _late_module_links(start):
        return "a loaded module's import path holds a symlink made after this process started"
    moved = _bins_moved(m0["bins"]) if m0.get("bins") is not None else None
    if moved:
        return "a binary was re-pointed or replaced since the first solver call (%s)" % moved
    if not scan:
        return None
    stale = _stale_pyc(rts)
    if stale:
        return "a loaded verifier module may run a .pyc older than its source: %s" % stale
    rts = tuple(r.rstrip("/") + "/" for _n, r, _s in rts if r)
    under = _memo("modfiles").setdefault(rts, {})  # __file__ -> under a root
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        hit = under.get(f)
        if hit is None:
            hit = under[f] = os.path.realpath(f).startswith(rts)
        if hit and not os.path.exists(f):
            return "a loaded verifier module's file is gone: %s" % f
    last["at"], last["v"] = began, scanned  # "at" first: a "v" without one scans again
    return None


def _stale_pyc(rts) -> str | None:
    """A loaded verifier module whose timestamp .pyc Python would still accept but which predates the
    source's last save (a same-size save in the .pyc's second runs the older bytecode); an unchecked
    hash-based .pyc must hold its source's hash. Not caught: other bytes with a matching header."""
    import sys
    roots_ = tuple(r.rstrip("/") + "/" for _n, r, _s in rts if r)
    dir_real = {}  # one realpath per module directory in this pass
    # (source, .pyc) -> their stat tags and the timestamp verdict read under them: that verdict reads the
    # .pyc's header (from the file its fstat shows the tags of) and the stat values the tags hold, so
    # equal tags give the same verdict
    seen = _memo("pyc")
    for m in list(sys.modules.values()):
        f, c = getattr(m, "__file__", None), getattr(m, "__cached__", None)
        if not f or not c or not f.endswith(".py"):
            continue
        if not _file_realpath(f, dir_real).startswith(roots_):
            continue
        try:
            src, pyc = os.stat(f), os.stat(c)
        except OSError:
            continue  # no .pyc: compiled from the source it read
        tags = (_stat_tag(src), _stat_tag(pyc))
        got = seen.get((f, c))
        if got is not None and got[0] == tags:
            stale = got[1]
        else:
            stale, keep = _pyc_stale(f, c, src, pyc)
            if keep:
                seen[(f, c)] = (tags, stale)
        if stale:
            return f
    return None


def _stat_tag(st) -> tuple:
    return tuple(getattr(st, k, None) for k in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"))


def _pyc_stale(f: str, c: str, src, pyc) -> tuple:
    """(_stale_pyc's verdict on one module's source ``f`` and .pyc ``c``, whether the stat tags may keep
    it). Only a timestamp .pyc's verdict is kept, and only when the file read is the one ``pyc`` stat'ed
    (a .pyc replaced between the stat and the read is judged again next time). A hash-based one reads the
    import policy or the source's bytes, which no tag shows, and a read error is not a verdict."""
    import _imp
    import importlib.util
    try:
        with open(c, "rb") as fh:
            head = fh.read(16)
            try:
                same = _stat_tag(os.fstat(fh.fileno())) == _stat_tag(pyc)
            except (OSError, ValueError):   # a file object with no descriptor: judged, not kept
                same = False
    except OSError:
        return False, False
    if len(head) < 16:
        return False, same
    flags = int.from_bytes(head[4:8], "little")
    if flags & 1:
        # hash-based: a checked one is compared at import and the source runs when it differs; an
        # unchecked one never is
        policy = getattr(_imp, "check_hash_based_pycs", "default")
        checked = bool(flags & 2)
        if (policy == "always") or (checked and policy != "never"):
            return False, False
        try:
            with open(f, "rb") as fh:
                return importlib.util.source_hash(fh.read()) != head[8:16], False
        except OSError:
            return True, False
    return (int.from_bytes(head[8:12], "little") == int(src.st_mtime) & 0xFFFFFFFF
            and int.from_bytes(head[12:16], "little") == src.st_size & 0xFFFFFFFF
            and src.st_mtime_ns > pyc.st_mtime_ns), same


def note_import_env() -> None:
    """Remember the identity's environment when the solver modules first import: a record is written only
    under that environment, while every tree still holds its files, stat keys and root inodes."""
    m = _memo("env0")
    if "t" not in m:
        m["t"] = dict(os.environ)  # the values every knob had at the import
        m["trees"] = None  # set first: roots() comes back through here
        try:
            rts = roots_spelled()
            m["trees"] = _snap_roots(rts)
            m["bins"] = _snap_binaries()
        except (Exception, SystemExit) as e:
            m["trees"] = _unresolved(e)  # no snapshot to compare: no record


def engine_loaded(key) -> None:
    """Note the identity an engine was loaded under: a record this process writes needs the identity now
    to be that one. A libidwalk that is missing or stale (which the environment's key walks too)
    leaves its error's text in the identity's place, under no environment, so every later capture
    refuses, saying it and that only a new process clears it."""
    try:
        # a walk now, never a shared_walk block's answer: the engine runs under what is on disk
        where = (repr(key), (env_tuple(), str(_sched()._sched_data_dir())))
        _memo("engines")[where] = _fresh_identity()
    except _Unusable as e:
        _memo("engines")[(repr(key), None)] = (
            "%s; after that fix, restart this process, whose engine stays loaded under no identity"
            % e)


def warm() -> None:
    """Fill the memos a verdict's first capture reads besides its walk: the stale-process checks of every
    module loaded so far (each one's env reads, its .pyc and its file). It records no refusal and says
    nothing, so a later capture, which runs every check again, alone decides; never raises."""
    try:
        with _LOCK:
            _stale_process()
    except (Exception, SystemExit):
        pass


def forget() -> None:
    """Drop the in-process memos (tests)."""
    from kerneltools.sassedit import session as _session
    with _LOCK:
        _watch_close()
        keep = {k: v for k, v in _session.DEFAULT.identity_memo.items()
                if k in ("early", "early_late", "early_before", "outside")}  # the modules stay loaded
        _session.DEFAULT.identity_memo.clear()
        _session.DEFAULT.identity_memo.update(keep)
