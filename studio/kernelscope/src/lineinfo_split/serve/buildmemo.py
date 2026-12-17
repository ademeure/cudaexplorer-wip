"""Content-hash memo for /api/recompile: an unchanged TU never re-runs nvcc.

The memo maps a key over every build input to an immutable version id
(versions.py), so a hit is as trustworthy as that hash-verified snapshot. An
under-specified key serves a wrong cubin, so :func:`memo_key` refuses a material
missing any of ``KEY_FIELDS``. A hit still runs the transactional republish tail
(patch reset, pinned-cubin swap), because the stale-patch invariant is about disk
state, not about whether nvcc ran. ``focus`` stays in the key although no build
is focused today: measurements showed that focus changes the kept kernel's code.

The memo, its scan records and its digest sidecar live in the kernel's own work directory
``W/<name>/`` (:func:`kernel_dir`), so they go with the kernel. Every function here that takes a
``workdir`` takes that directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import threading
import time
from typing import Dict, List, NamedTuple, Optional, Tuple

from rsi_core import forksafe
from rsi_core.io import sha256_file as file_digest

from .. import box_level, code_identity, items as _items, libraries as _libraries
from ..depscache import nvcc_options
from ..product_cache import DEPS_DIR
from ..toolchain_identity import (  # noqa: F401 - existing buildmemo callers share these names
    UNREADABLE, _TOOL_CACHE, _cached_while_unchanged, _stat_fingerprint,
    _tool_identity, forget_unreadable, nvcc_release)
from ..launch import records as _records
from ..launch.records import (  # noqa: F401
    recorded_build, tree_include_dirs, tree_search_dirs)
from .validate import _atomic_output, _stat_key

SCHEMA = "kernelscope/build-memo@1"
MEMO_FILE = "build_memo.json"
MAX_ENTRIES = 64

#: Every field a memo material must carry; :func:`memo_key` fails closed without one.
KEY_FIELDS = (
    "schema",
    "name",
    "main",
    "include_dirs",     # present only when the request carried them
    "project_root",
    "sources",          # {relpath: sha256} of every posted file, after unroll and the pre-pass
    "posted_tree",      # posted_tree.digest_sha of the authored tree (None for one source)
    "deps",             # [[path, sha256]] from nvcc -M; None turns the memo off
    "arch",
    "nvcc_flags",
    "defines",          # a different define set compiles and parses different code
    "opt_ptxas",
    "lineinfo_mode",
    "lineinfo_files",
    "library_depth",    # off, rows keep only the person's own frames and no library source is listed
    "split_mode",
    "split_files",
    "verify_kernels",
    "split_builtins",
    "split_inline_helpers",
    "verify_mode",      # an off build persists the unsplit artifact; never replay it for full
    "focus",
    "parse_mode",       # resolved (auto -> cuda/shim), not the request word
    "shim",
    "clang",
    "nvcc",             # path + size + content hash + release
    "compiler",         # the build's choice (nvrtc_path) and the warm NVRTC's identity
    "nvdisasm",         # every SASS line in the artifact is its output
    "toolchain_env",    # env vars nvcc reads: request flags are not the whole argv
    "package_version",
    "impl",             # content digest of the package's own .py sources
    "latency_tables",   # latency class table + pipe catalog fingerprint
    "libraries",        # [[name, commit]] of the shipped header libraries every compile searches
)

# The key fields that name only the product and its toolchain, never the request: static_material
# computes them from the serve's arch alone, so a process that forks a child per op (a zygote,
# serve/zygote.py) computes them before its first request and every child inherits them.
STATIC_KEY_FIELDS = (
    "parse_mode",
    "shim",
    "clang",
    "nvcc",
    "nvdisasm",
    "toolchain_env",
    "package_version",
    "impl",
    "latency_tables",
    "libraries",        # [[name, commit]] of the shipped header libraries every compile searches
)

# Flags that pull in header content the key cannot see: such a build is not memoized.
_UNMEMOIZABLE_FLAG_PREFIXES = ("-I", "--include-path", "-isystem",
                               "-include", "--pre-include", "-idirafter")

# Flags naming a host compiler or its options, which the key cannot identify.
_HOST_COMPILER_FLAG_PREFIXES = ("-ccbin", "--compiler-bindir",
                                "-Xcompiler", "--compiler-options")


def toolchain_identified() -> Tuple[bool, str]:
    """``(is every keyed tool readable, why not)``: a key cannot identify an
    unreadable binary, so the build runs unmemoized and says why."""
    named = env_flags_unkeyable()
    if named:
        return False, (f"the environment hands nvcc {named}, which may name "
                       "a host compiler or a file the build-memo key cannot "
                       "identify, so this build is not memoized")
    for tool, ident in (("nvcc", nvcc_release()),
                        ("nvdisasm", nvdisasm_release())):
        if UNREADABLE in ident:
            return False, (f"{tool} could not be read for the build-memo key "
                           f"({ident}); a tool the key cannot identify could "
                           "be swapped under an unchanged key, so this build "
                           "is not memoized")
    return True, ""


# Environment variables nvcc reads that change the emitted bytes without
# appearing in the request; two servers with different values must not share a memo.
TOOLCHAIN_ENV_VARS = (
    "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN",
    "CUDAFE_FLAGS", "PTXAS_FLAGS",
    "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH",
    "CUDA_PATH", "CUDA_HOME", "CUDA_ROOT",
)


def toolchain_env() -> Dict[str, str]:
    return {name: os.environ[name] for name in TOOLCHAIN_ENV_VARS
            if name in os.environ}


def memoizable(nvcc_flags: Optional[List[str]]) -> Tuple[bool, str]:
    """``(may this build be memoized, why not)``: include, host-compiler and
    non-safe flags can name content or programs outside the keyed tree."""
    for f in (nvcc_flags or []):
        s = str(f)
        if any(s == p or s.startswith(p) for p in _UNMEMOIZABLE_FLAG_PREFIXES):
            return False, (f"nvcc flag {s!r} adds header search/inclusion "
                           "outside the posted sources; the build-memo key "
                           "cannot cover that content, so this build is not "
                           "memoized")
        if any(s == p or s.startswith(p) for p in _HOST_COMPILER_FLAG_PREFIXES):
            return False, (f"nvcc flag {s!r} picks or drives the host "
                           "compiler, which preprocesses the device source "
                           "and which the build-memo key cannot identify, so "
                           "this build is not memoized")
    bad = _unsafe_flags([str(f) for f in (nvcc_flags or [])])
    if bad:
        return False, (f"nvcc flag(s) {bad} are outside the safe "
                       "code-generation set (serve/nvcc_policy.py) and may "
                       "name a file or a program the build-memo key cannot "
                       "identify, so this build is not memoized")
    return True, ""


_IMPL_SEALED: List[str] = []


def impl_digest() -> str:
    """Content digest of the package's own ``.py`` sources.

    ``__version__`` never moves across code changes, so it alone would replay
    yesterday's splitter output; this revalidates per build by stat, except in a
    sealed image (KBOX_IDENTITY_WATCH=sealed, which only an image sets), whose files
    cannot change: there it walks and stats the package's ~700 files once per process."""
    sealed = os.environ.get("KBOX_IDENTITY_WATCH", "").strip().lower() == "sealed"
    if sealed and _IMPL_SEALED:
        return _IMPL_SEALED[0]
    digest = _impl_digest_now()
    if sealed:
        _IMPL_SEALED[:] = [digest]
    return digest


def _impl_digest_now() -> str:
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def _files():
        out = []
        for root, dirs, files in os.walk(pkg):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for fn in sorted(files):
                if fn.endswith(".py"):
                    out.append(os.path.join(root, fn))
        return sorted(out)

    paths = _files()
    fingerprint = tuple(_stat_fingerprint(p) for p in paths)

    def _compute() -> str:
        rows = []
        for p in paths:
            rel = os.path.relpath(p, pkg).replace(os.sep, "/")
            try:
                with open(p, "rb") as f:
                    rows.append((rel, hashlib.sha256(f.read()).hexdigest()))
            except OSError:
                rows.append((rel, "unreadable"))
        h = hashlib.sha256()
        for rel, sha in sorted(rows):
            h.update(rel.encode())
            h.update(b"\0")
            h.update(sha.encode())
            h.update(b"\0")
        # the count keeps a deletion from colliding with an edit
        h.update(str(len(rows)).encode())
        return h.hexdigest()[:32]

    return _cached_while_unchanged("impl", fingerprint, _compute)


def toolchain_record() -> Dict[str, Optional[str]]:
    """``{"nvcc": "<release>", "package": "<version>"}`` for the descriptor's
    ``build.toolchain`` (docs/ux/HISTORY_STATE_CONTRACTS.md §2.2); an
    unreadable release is None."""
    from .. import __version__
    m = re.search(r"release (\d+(?:\.\d+)*)", _tool_identity("nvcc"))
    return {"nvcc": m.group(1) if m else None, "package": __version__}


def build_block(key: str, focus: Optional[List[str]],
                defines: Optional[List[str]] = None,
                include_dirs: Optional[List[str]] = None,
                split: Optional[dict] = None,
                beside: Optional[Dict[str, str]] = None,
                beside_unknown: Optional[str] = None,
                compiler: Optional[dict] = None,
                verify_mode: Optional[str] = None,
                verbatim: bool = False, shed_from: Optional[str] = None, quick: bool = False) -> dict:
    """The build provenance stamped into the immutable descriptor.

    ``memo_key`` makes a replay provable from the stored version itself, not
    from mutable memo metadata. ``focus``, ``defines``, ``include_dirs`` (a
    tree build's -I dirs, relative to its root, [] for none; None for one
    file), ``split`` (the request's split object, :func:`split_record`),
    ``beside`` (the files a one-file build read beside its source, with their
    sha256, which a put-back holds its readers to: serve/tree_record.py), or
    ``beside_unknown`` (why that build could not say, which a put-back's
    readers refuse with), ``compiler`` (the choice and the compiler that built it,
    nvrtc_path.build_record) and ``toolchain`` are provenance, never part of the
    id."""
    blk = {"memo_key": key, "focus": sorted(focus or [])}
    if defines:
        blk["defines"] = list(defines)
    if include_dirs is not None:
        blk["include_dirs"] = list(include_dirs)
    if split:
        blk["split"] = dict(split)
    if beside is not None:
        blk["beside"] = dict(beside)
    if beside_unknown:
        blk["beside_unknown"] = str(beside_unknown)
    if compiler:
        blk["compiler"] = dict(compiler)
    if verify_mode:
        # "off": the cubin is the unproven line-split rewrite, not nvcc's compile
        blk["verify_mode"] = str(verify_mode)
    # built with verify "off" (the artifact's "verbatim"): the source as written, nvcc's
    # own compile, so verify_mode (the proof) says "full" while the reply said "off". Said
    # either way, and for a verbatim build whether a busy box shed its proof (recompile._shed_if_busy)
    # and which mode it was asked for (``shed_from``), so a reader of the mode needs no artifact
    # (look_measure.stored_verify, kept_verify); a record from before says True alone, or nothing
    blk["verbatim"] = bool(verbatim)
    if verbatim:
        blk["shed"] = bool(shed_from)
        if shed_from:
            blk["shed_from"] = str(shed_from)
    if quick:
        # verify "quick": nvcc's compile, its rows placed by one split compile, nothing proven, which
        # a build made from this one asks for again (look_measure.kept_verify)
        blk["quick"] = True
    try:
        blk["toolchain"] = toolchain_record()
    except Exception:                       # noqa: BLE001 — provenance only
        pass
    return blk


def split_record(build_kw: Optional[dict]) -> Optional[dict]:
    """A build's split settings as the ``split`` object recompile takes (mode, files,
    builtin_reads, verify_kernels), for a build that replays them (the inline_sass_ref twin)."""
    if not isinstance(build_kw, dict):
        return None
    out = {"mode": "fast" if build_kw.get("split_salvage") == "statement" else "files",
           "builtin_reads": bool(build_kw.get("split_builtins", True))}
    for key, src in (("files", "split_focus"), ("verify_kernels", "verify_kernels")):
        v = build_kw.get(src)
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            out[key] = list(v)
    return out


def recorded_split(build: dict) -> Optional[dict]:
    """The split object a version's build block recorded, or None (a build from before the
    record)."""
    sp = build.get("split") if isinstance(build, dict) else None
    if not (isinstance(sp, dict) and sp.get("mode") in ("files", "fast")
            and set(sp) <= {"mode", "files", "builtin_reads", "verify_kernels"}):
        return None
    return dict(sp)


def prep_build(prep: dict) -> dict:
    """A build in progress's settings as :func:`build_block` will record them (``defines``, a
    tree's ``include_dirs``), for what runs its cubin before it lands."""
    out = {"defines": list(prep["defines"])} if prep.get("defines") else {}
    if prep.get("tree_form"):
        out["include_dirs"] = list(prep.get("include_dirs") or [])
    return out


def source_build(workdir: str, data_dir: str, name: str, src_path: str,
                 build: Optional[dict] = None) -> Tuple[Optional[str], List[str], List[str]]:
    """launch/records.py:source_build with this module's :func:`recorded_build` as the default
    build, so that a patch of ``buildmemo.recorded_build`` still reaches every serve reader."""
    build = recorded_build(data_dir, name) if build is None else build
    return _records.source_build(workdir, data_dir, name, src_path, build=build)


def discovery_kw(workdir: str, data_dir: str, name: str, src_path: str,
                 build: Optional[dict] = None) -> dict:
    """``list_kernel_defs`` keywords that find the kernels ``name``'s build compiled: a tree's
    -I dirs (without them libclang reports only the main file's kernels) and the defines (or
    none they enable is found). Every reader of /api/trace's kernels takes these. ``build``: a
    saved state's build block, for its frozen source (default: the version of record's)."""
    root, includes, defines = source_build(workdir, data_dir, name, src_path, build=build)
    return {"includes": includes if root else None, **({"defines": defines} if defines else {})}


def defines_of(build: dict, nvcc_flags) -> Tuple[Optional[list], Optional[dict]]:
    """``(nvcc_flags without the -D tokens the recorded defines folded in, {NAME: value})``: a
    rebuild sends defines as defines, since the safe flag policy refuses a raw -D."""
    toks = _records.recorded_defines(build)
    flags = list(nvcc_flags) if isinstance(nvcc_flags, list) else None
    if not toks:
        return flags, None
    folded = {"-D" + t for t in toks}
    return ([f for f in flags if f not in folded] if flags is not None else None,
            {t.split("=", 1)[0]: (t.split("=", 1)[1] if "=" in t else None) for t in toks})


def _unsafe_flags(flags: List[str]) -> List[str]:
    """Flags outside the safe set (serve/nvcc_policy.py): only those can name a
    file or program; a safe flag's whole effect is its spelling."""
    from .nvcc_policy import validate_flags
    return [f for f in flags if validate_flags([f], policy="safe")[1]]


def _without_include_flags(toks: List[str]) -> List[str]:
    """``toks`` minus include-path flags: the dependency scan runs under the same
    environment, so their headers are already hashed in ``deps``."""
    out: List[str] = []
    skip = False
    for t in toks:
        if skip:
            skip = False
            continue
        p = next((p for p in _UNMEMOIZABLE_FLAG_PREFIXES if t.startswith(p)), None)
        if p is None:
            out.append(t)
        elif t == p:
            skip = True
    return out


def env_flags_unkeyable() -> str:
    """What the environment hands nvcc that the key cannot identify, or ''."""
    if os.environ.get("NVCC_CCBIN"):
        return "NVCC_CCBIN=%s" % os.environ.get("NVCC_CCBIN")
    for var in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
        val = os.environ.get(var) or ""
        try:
            toks = shlex.split(val)
        except ValueError:
            return "%s=%s (not parseable)" % (var, val)
        if _unsafe_flags(_without_include_flags(toks)):
            return "%s=%s" % (var, val)
    return ""


def nvdisasm_release() -> str:
    """Disassembler identity: every SASS line in the artifact is its output (rsi_core.nvdisasm's:
    content and banner, re-hashed when its stat moves)."""
    from rsi_core import nvdisasm as nvd
    try:
        i = nvd.identity()
    except nvd.Unavailable as e:
        return "nvdisasm %s%s" % (UNREADABLE, e)
    return "%s sha256=%s %s" % (i.path, i.sha256[:32], i.version)


def clang_release() -> str:
    def _compute() -> str:
        try:
            from .. import clang_setup
            return str(clang_setup.loaded_clang_version())
        except Exception as e:
            return f"unavailable:{type(e).__name__}"
    # Version string only: libclang is pinned once per process and cannot be swapped.
    return _cached_while_unchanged("clang", ("pinned-per-process",), _compute)


# Stat-keyed dependency-digest cache. A no-change recompile hashes ~400
# dependency files three times; bytes cannot have moved while the full stat key
# (shared with versions.py via validate._stat_key) is unchanged, because ctime
# cannot be restored. Any doubt, or KSCOPE_DEPS_FAST=0, re-hashes.

_DIGEST_MAX = 4096
_DIGEST: Dict[str, Tuple[tuple, str]] = forksafe.fresh({})
_DIGEST_LOCK = forksafe.fresh(threading.Lock())
_DIGEST_EPOCH = 0


def deps_fast_enabled() -> bool:
    return os.environ.get("KSCOPE_DEPS_FAST", "1").strip().lower() \
        not in ("0", "false", "no", "off")


_DIGEST_SIDE = ".deps_digests.json"
_DIGEST_PRIMED: set = forksafe.fresh(set())
# the paths this process hashed since a sidecar last saved them
_DIGEST_NEW: set = forksafe.fresh(set())


def digest_sidecar_prime(workdir: str) -> None:
    """Seed the digest cache from the kernel's sidecar (``workdir`` is ``W/<name>``). Each worker
    starts empty and re-hashing was ~150 ms of a warm no-op rebuild; every row is still checked
    against the live stat, so a stale row costs only a re-hash."""
    if not deps_fast_enabled() or workdir in _DIGEST_PRIMED:
        return
    with _DIGEST_LOCK:
        epoch = _DIGEST_EPOCH
        _DIGEST_PRIMED.add(workdir)
    try:
        with open(os.path.join(workdir, _DIGEST_SIDE)) as f:
            d = json.load(f)
        rows = d.get("rows") if isinstance(d, dict) else None
        if not isinstance(rows, dict):
            return
        with _DIGEST_LOCK:
            if epoch != _DIGEST_EPOCH:
                return
            for pth, ent in rows.items():
                if (isinstance(pth, str) and isinstance(ent, list)
                        and len(ent) == 2 and isinstance(ent[0], list)
                        and len(ent[0]) == 5 and isinstance(ent[1], str)
                        and pth not in _DIGEST and len(_DIGEST) < _DIGEST_MAX):
                    _DIGEST[pth] = (tuple(ent[0]), ent[1])
    except (OSError, ValueError):
        pass


def digest_sidecar_flush(workdir: str, paths) -> None:
    """Persist the digests of ``paths`` (one build's dependency files) in the kernel's sidecar when
    this process hashed one of them anew. The sidecar holds those rows alone, so a kernel's work
    directory never names another kernel's files."""
    if not deps_fast_enabled():
        return
    want = {p for p in paths if isinstance(p, str)}
    try:
        with _DIGEST_LOCK:
            if not _DIGEST_NEW & want:
                return
            rows = {pth: [list(_DIGEST[pth][0]), _DIGEST[pth][1]] for pth in sorted(want)
                    if pth in _DIGEST}
            _DIGEST_NEW.difference_update(want)
        with _atomic_output(os.path.join(workdir, _DIGEST_SIDE), fsync=False) as f:
            json.dump({"schema": "kernelscope/deps-digests@1", "rows": rows}, f)
    except Exception:
        pass


def _row_paths(rows, root: str) -> List[str]:
    """The files of dependency rows ``[[path, sha256]]``, as :func:`file_digest_cached` names them."""
    return [r[0] if os.path.isabs(r[0]) else os.path.join(root, r[0]) for r in rows or []
            if isinstance(r, (list, tuple)) and r and isinstance(r[0], str)]


def file_digest_cached(path: str) -> str:
    """:func:`file_digest`, remembered while the file's stat key is unchanged."""
    if not deps_fast_enabled():
        return file_digest(path)
    with _DIGEST_LOCK:
        epoch = _DIGEST_EPOCH
    key = _stat_key(path)
    if key is not None:
        with _DIGEST_LOCK:
            hit = _DIGEST.get(path)
        if hit is not None and hit[0] == key:
            return hit[1]
    sha = file_digest(path)
    # record only when the stat is identical before and after the read
    if key is not None and _stat_key(path) == key:
        with _DIGEST_LOCK:
            if epoch != _DIGEST_EPOCH:
                return sha
            _DIGEST.pop(path, None)
            _DIGEST[path] = (key, sha)
            _DIGEST_NEW.add(path)
            while len(_DIGEST) > _DIGEST_MAX:
                oldest = next(iter(_DIGEST))
                del _DIGEST[oldest]
                _DIGEST_NEW.discard(oldest)
    return sha


def digest_cache_clear() -> None:
    """Tests only."""
    global _DIGEST_EPOCH
    with _DIGEST_LOCK:
        _DIGEST_EPOCH += 1
        _DIGEST.clear()
        _DIGEST_NEW.clear()


def _forget_digest_scope(data_dir) -> None:
    global _DIGEST_EPOCH
    if data_dir is None:
        digest_cache_clear()
        _DIGEST_PRIMED.clear()
        return
    with _DIGEST_LOCK:
        _DIGEST_EPOCH += 1
        entries = list(_DIGEST.items())
    stale = [(path, entry) for path, entry in entries if _stat_key(path) != entry[0]]
    missing = [path for path in list(_DIGEST_PRIMED) if not os.path.isdir(path)]
    with _DIGEST_LOCK:
        for path, entry in stale:
            if _DIGEST.get(path) is entry:
                _DIGEST.pop(path, None)
                _DIGEST_NEW.discard(path)
        _DIGEST_PRIMED.difference_update(missing)


def tree_digest(root: str, relpaths: List[str]) -> Dict[str, str]:
    """{relpath: sha256} over the materialized tree, in caller order."""
    out: Dict[str, str] = {}
    for rel in relpaths:
        p = os.path.join(root, rel)
        try:
            out[rel] = file_digest(p)
        except OSError:
            out[rel] = "missing"
    return out


class DepScan(NamedTuple):
    """One dependency scan. ``rows`` is the key material (None = untrusted, with
    ``why``); ``hint`` is the same answer for ``pipeline._deps_from_hint`` so
    phase A need not rerun ``nvcc -M``; ``shadow`` is the include-shadow probe
    material the record step re-proves (:func:`shadow_moved`)."""
    rows: Optional[List[List[str]]]
    why: str
    hint: Optional[tuple] = None
    shadow: Optional[dict] = None


def _scan_extra(nvcc_flags: Optional[List[str]], opt_ptxas: str,
                includes: Optional[List[str]], src_path: str,
                root: Optional[str] = None) -> List[str]:
    """The flags of the one ``nvcc -M`` invocation: phase A's compile's, its include search first
    (verify.search_dirs: the build's dirs, else the project root), so the scan resolves every
    include as the compile does (a raw -I in the flags comes after them) and phase A can reuse it
    (pipeline._deps_from_hint). ``nvcc_flags`` come as phase A's command line has them, each comma
    list of the build's already one option per path (recompile_prepare's ``scan_nvcc_flags``), so
    a path the server moved them to, as the trace of a saved state does, stays one path."""
    from .. import pipeline, verify
    base = os.path.realpath(root or os.path.dirname(os.path.abspath(src_path)))
    return pipeline.unsplit_compile_flags(nvcc_flags, opt_ptxas, verify.search_dirs(includes, base))


def include_closure(src_path: str, *, arch: str, nvcc_flags: Optional[List[str]],
                    opt_ptxas: str = "-O3", includes: Optional[List[str]] = None,
                    root: Optional[str] = None):
    """The real path of every file this TU's preprocessor reads, the main source among them ->
    ``(paths, "")`` or ``(None, why)``. The memo key's own ``nvcc -M`` invocation, so its
    depscache entry serves both scans."""
    from .. import nvtools
    extra = _scan_extra(nvcc_flags, opt_ptxas, includes, src_path, root)
    try:
        deps = nvtools.scan_dependencies(src_path, arch=arch, opt="-O3", extra=extra)
    except Exception as e:                       # noqa: BLE001 — said, never guessed past
        return None, f"the nvcc dependency scan raised ({type(e).__name__}: {e})"
    if deps:
        return {os.path.realpath(d) for d in deps}, ""
    argv = nvtools.dep_argv(src_path, arch=arch, opt="-O3", extra=extra)
    unsafe = nvtools.nvcc_argv_refusal(argv)
    if unsafe is not None:
        return None, "the nvcc dependency scan did not run: " + unsafe
    try:
        cp = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=180,
                            env=nvtools._tool_env())
        said = nvtools.clip_stderr(cp.stderr or "").strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        said = f"{type(e).__name__}: {e}"
    return None, ("the nvcc dependency scan (nvcc -M) returned no dependency list"
                  + (f"; nvcc said: {said}" if said else
                     ": the source does not preprocess, a header's path is not UTF-8, or there "
                     "is no toolchain"))


def device_closure(src_path: str, *, arch: str, nvcc_flags: Optional[List[str]],
                   includes: Optional[List[str]] = None, root: Optional[str] = None,
                   cancel=None):
    """The real path of every file the device pass's preprocessor reads, the main source among
    them -> ``(paths, "")`` or ``(None, why)`` (:func:`nvtools.device_dependencies`). A source
    whose host pass does not preprocess (an unguarded ``#if __CUDA_ARCH__ < 800`` / ``#error``)
    builds, and has this closure, where ``nvcc -M`` has none."""
    from .. import nvtools
    paths, why = nvtools.device_dependencies(
        src_path, arch, "-O3", _scan_extra(nvcc_flags, "-O3", includes, src_path, root), cancel)
    if paths is None:
        return None, why
    return {os.path.realpath(p) for p in paths}, ""


class BesideScan:
    """device_closure() of a one-file build on a thread beside its compile, with the sha256 of
    each file in the source's directory as the scan read it (serve/tree_record.py).
    A file written at or after ``t0``, when the request began, may hold bytes the compile did not
    read, so the scan says so instead of answering. It starts with the request, beside the
    compile and never after it: a file the compile read that is gone before the scan reaches it
    leaves no trace in its answer, and only starting together keeps that window as short as the
    compile's own read of the file (docs/perf/EDIT_LOOP.md, section 12). ``cancel``: the build's
    stop, which kills the scan's nvcc (:func:`device_closure`)."""

    def __init__(self, src_path: str, *, arch: str, nvcc_flags: Optional[List[str]],
                 includes: Optional[List[str]], root: Optional[str], t0: float, cancel=None):
        self._out: Optional[Tuple[Optional[Dict[str, str]], str]] = None
        self._cancel = threading.Event()

        def stopped():
            return self._cancel.is_set() or (cancel is not None and cancel())

        def _run():
            if stopped():
                self._out = (None, "the device-pass dependency scan was stopped by a cancel")
                return
            try:
                self._out = self._scan(src_path, arch, nvcc_flags, includes, root, t0, stopped)
            except Exception as e:               # noqa: BLE001 — said, never guessed past
                self._out = (None, f"the device-pass dependency scan raised "
                                   f"({type(e).__name__}: {e})")
        # carried, so the scan's compiler time and any limit it meets stay this build's (box_level.carry)
        self._thread = threading.Thread(target=box_level.carry(_run), daemon=True, name="kscope-beside-scan")
        self._thread.start()

    def join(self, timeout: float) -> bool:
        """Wait for the scan -> whether it ended (a stopped build's last look at its helpers)."""
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def cancel_and_join(self, timeout: float) -> bool:
        """Retire this build's reader even after its op committed and cannot be cancelled."""
        self._cancel.set()
        return self.join(timeout)

    @staticmethod
    def _scan(src_path, arch, nvcc_flags, includes, root, t0, cancel=None):
        paths, why = device_closure(src_path, arch=arch, nvcc_flags=nvcc_flags,
                                    includes=includes, root=root, cancel=cancel)
        if paths is None:
            return None, why
        here = os.path.realpath(os.path.dirname(os.path.abspath(src_path)))
        own = {os.path.realpath(src_path), os.path.realpath(src_path + ".orig")}
        out: Dict[str, str] = {}
        for p in sorted(paths):
            if p in own or not p.startswith(here + os.sep):
                continue
            # the digest first: a save before the stat trips it, and one after it the record's
            # look again; the ctime of path and link
            # catches a retargeted symlink and a utime-restored rewrite
            out[p] = file_digest(p)
            st, lst = os.stat(p), os.lstat(p)
            if max(st.st_mtime, st.st_ctime, lst.st_mtime, lst.st_ctime) >= t0:
                return None, (f"{os.path.relpath(p, here)} was written while the build ran, so "
                              "nothing says which of its texts the build read")
        return out, ""

    def result(self, timeout: float = 60.0) -> Tuple[Optional[Dict[str, str]], str]:
        self._thread.join(timeout)
        if self._out is None:
            if not self.cancel_and_join(timeout):
                raise RuntimeError("dependency_scan_stop_unconfirmed: the device-pass scan still owns its tree")
            return None, f"the device-pass dependency scan did not finish within {timeout:.0f} s"
        return self._out


def dependency_digest(src_path: str, *, root: Optional[str], arch: str,
                      nvcc_flags: Optional[List[str]], opt_ptxas: str = "-O3",
                      includes: Optional[List[str]] = None, cancel=None) -> "DepScan":
    """The content of every file this TU includes, from ``nvcc -M``.

    The posted sources are not enough: ``#include "dep.cuh"`` resolves beside
    the source, so a header edit would leave the key unchanged. A failed scan
    or unreadable dependency gives ``rows=None``: the memo turns off, out loud.
    Paths under ``root`` are recorded relative, others absolute. ``cancel``:
    polled while nvcc runs, and a fired one kills its process group, which
    stays in the caller's session so a kill of the worker sweeps it."""
    from .. import nvtools
    extra = _scan_extra(nvcc_flags, opt_ptxas, includes, src_path, root)
    try:
        deps = nvtools.scan_dependencies(src_path, arch=arch, opt="-O3",
                                         extra=extra, cancel=cancel)
    except Exception as e:
        return DepScan(None, "the nvcc dependency scan raised (%s: %s), so the "
                       "build memo cannot cover the headers this source "
                       "includes and this build is not memoized"
                       % (type(e).__name__, e))
    if not deps:
        return DepScan(None, "the nvcc dependency scan did not return a "
                       "dependency list (a source that does not preprocess, a "
                       "header path that is not UTF-8, a name nvcc's shell would "
                       "read, or no toolchain), so the "
                       "build memo cannot cover the "
                       "headers this source includes and this build is not "
                       "memoized")
    hint = (arch, "-O3", tuple(extra), list(deps))
    base = os.path.realpath(root) if root else os.path.dirname(
        os.path.realpath(src_path))
    rows: List[List[str]] = []
    for dep in deps:
        real = os.path.realpath(dep)
        try:
            real.encode("utf-8")
        except UnicodeEncodeError:
            # as nvtools.scan_dependencies: a path that is not UTF-8 has no name the key and the
            # memo can carry, so no rows, never a replaced name (memo_key would raise on it)
            return DepScan(None, "dependency %r resolves to %r, a path that is not UTF-8, so the "
                           "build memo cannot name it and this build is not memoized"
                           % (dep, os.fsencode(real)), hint)
        try:
            rows.append([_dep_key_path(real, base), file_digest_cached(real)])
        except OSError as e:
            # the scan stands for phase A; only the key is refused
            return DepScan(None, "dependency %r could not be hashed (%s), so "
                           "the build memo cannot cover it and this build is "
                           "not memoized" % (dep, type(e).__name__), hint)
    return DepScan(sorted(rows), "", hint)


def inputs_moved(deps: Optional[List[List[str]]], root: str) -> str:
    """``""`` when every hashed input still has its keyed content, else why not.

    Digests are taken before the compile and the memo recorded after it (the
    phased flow widens that window to user think time), so an edit in between
    must refuse to record. The built artifact itself stays valid."""
    if not deps:
        return ""
    base = os.path.realpath(root) if root else ""
    for row in deps:
        try:
            rel, want = row[0], row[1]
        except (IndexError, TypeError):
            return "the recorded dependency list is malformed"
        path = rel if os.path.isabs(rel) else os.path.join(base, rel)
        try:
            if file_digest_cached(path) != want:
                return (f"{rel} changed while the build ran, so the memo key "
                        "describes inputs these bytes did not come from")
        except OSError as e:
            return (f"{rel} could not be re-read after the build "
                    f"({type(e).__name__}), so the key cannot be confirmed")
    return ""


def _dep_key_path(path: str, base: str) -> str:
    if path == base or path.startswith(base + os.sep):
        return os.path.relpath(path, base).replace(os.sep, "/")
    return path


class AsyncDepScan:
    """:func:`dependency_digest` on a background thread, for a request whose
    source bytes were never recorded: it is a miss, so only the record step
    needs the scan. A scan unfinished at ``result()`` reads as a failed scan
    (memo off), never as a wrong key. It starts with the request, beside the
    compile, as :class:`BesideScan` does and for its reason: a header the
    compile read that is removed before the scan reaches it is missing from
    the rows, and no check after the scan can see it. ``cancel``: the build's
    stop, which kills the scan's nvcc (:func:`dependency_digest`)."""

    def __init__(self, src_path: str, *, root: Optional[str], arch: str,
                 nvcc_flags: Optional[List[str]], opt_ptxas: str = "-O3",
                 includes: Optional[List[str]] = None,
                 exclude: Optional[List[str]] = None,
                 t0: Optional[float] = None,
                 shadow_probe=None, cancel=None):
        self._scan: Optional[DepScan] = None
        self._cancel = threading.Event()

        def stopped():
            return self._cancel.is_set() or (cancel is not None and cancel())
        # posted sources this request just wrote are exempt from the write sweep
        excluded = {os.path.realpath(p) for p in (exclude or [src_path])}
        # Wall time from when the caller began handling the request. Bytes on
        # disk before it are declared state; a write during it races the
        # compile. An epsilon band below t0 false-positived on save-then-recompile.
        t0 = time.time() if t0 is None else t0

        def _run():
            from .. import stages
            if stopped():
                self._scan = DepScan(None, "the background nvcc dependency scan was stopped by a "
                                     "cancel, so this build is not memoized")
                return
            with stages.span("deps:beside"):   # beside the build, so stage_lines never compares it
                scan = dependency_digest(
                    src_path, root=root, arch=arch, nvcc_flags=nvcc_flags,
                    opt_ptxas=opt_ptxas, includes=includes, cancel=stopped)
            # The synchronous flow hashed before nvcc read anything; this scan
            # runs beside the compile, so a write at or after t0 is ambiguous
            # and turns the memo off.
            if scan.rows is not None:
                _, _, _, paths = scan.hint or (None, None, None, [])
                for dep in paths:
                    if os.path.realpath(dep) in excluded:
                        continue
                    try:
                        # ctime of path and link catches a retargeted symlink
                        # and a utime-restored rewrite. Coarse timestamps can
                        # miss one; the record-time re-hash is the backstop.
                        st, lst = os.stat(dep), os.lstat(dep)
                        newest = max(st.st_mtime, st.st_ctime,
                                     lst.st_mtime, lst.st_ctime)
                        if newest >= t0:
                            scan = DepScan(
                                None, "%r was written while the background "
                                "dependency scan ran, so the memo key cannot "
                                "claim to describe the bytes the compile "
                                "read and this build is not memoized"
                                % dep, scan.hint)
                            break
                    except OSError:
                        scan = DepScan(
                            None, "%r could not be re-checked after the "
                            "background dependency scan, so this build is "
                            "not memoized" % dep, scan.hint)
                        break
            # The shadow probe must be taken now, while the resolution still
            # matches what the compiler saw; failure turns the memo off.
            if scan.rows is not None and shadow_probe is not None:
                try:
                    scan = scan._replace(shadow=shadow_probe(scan))
                except Exception as exc:
                    scan = DepScan(
                        None, "the include-shadow probe could not be taken "
                        "beside the background dependency scan (%s: %s), so "
                        "this build is not memoized"
                        % (type(exc).__name__, exc), scan.hint)
            self._scan = scan

        self._thread = threading.Thread(target=box_level.carry(_run), daemon=True,   # as the beside scan
                                        name="kscope-deps-scan")
        self._thread.start()

    def join(self, timeout: float) -> bool:
        """Wait for the scan -> whether it ended (a stopped build's last look at its helpers)."""
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def cancel_and_join(self, timeout: float) -> bool:
        """Retire this build's reader even after its op committed and cannot be cancelled."""
        self._cancel.set()
        return self.join(timeout)

    def result(self, timeout: float = 30.0) -> DepScan:
        self._thread.join(timeout)
        if self._scan is None:
            if not self.cancel_and_join(timeout):
                raise RuntimeError("dependency_scan_stop_unconfirmed: the memo scan still owns its tree")
            return DepScan(None, "the background nvcc dependency scan did not "
                           "finish in time, so the build memo cannot cover the "
                           "headers this source includes and this build is not "
                           "memoized")
        return self._scan


# Recorded-scan reuse. ``nvcc -M`` (~250-400 ms on llm.c) is the largest fixed
# cost of a no-change recompile, and its answer is a pure function of the bytes
# the preprocessor reads. The sidecar records, per (sources fingerprint, config),
# the rows plus a stat fingerprint of every directory the include search can
# resolve from; an edit moves a row hash, a created or removed file moves a dir
# stat, and anything unproven reruns the scan.
#
# The posted tree and the single-file materialize root are rewritten by the
# serve on every request, so they are dropped from the stat guard and answered
# by the shadow probe (:func:`_shadow_material`) instead: has a file appeared
# that would now win an include these rows resolved elsewhere?

# @2 adds the shadow probe; an @1 record cannot answer it, so it is rescanned.
# @3: an include-less build scans with the project root as its search (verify.search_dirs);
# an @2 record scanned without it, so it is rescanned.
# Beyond the schema, each config holds "code", the code that resolved its rows (code_identity), so
# a record that other code made is rescanned without a version to bump.
_DEPS_SIDE_SCHEMA = "kernelscope/build-memo-deps@3"
_DEPS_SIDE_MAX = 128         # sidecar files kept, oldest mtime pruned first
_DEPS_CFG_MAX = 4            # configs kept per source fingerprint


def _deps_side_path(workdir: str, fp: str) -> str:
    return os.path.join(workdir, DEPS_DIR, fp + ".json")


def _deps_sig(arch: str, nvcc_flags: Optional[List[str]], opt_ptxas: str,
              include_dirs: Optional[List[str]]) -> Optional[str]:
    """One compile config's identity, including ``toolchain_env``: env flags
    change what ``nvcc -M`` reports, and the compiler that runs it
    (:func:`nvcc_release`, as the memo key names it), whose preprocessor
    decides what the rows hold. None when that compiler cannot be read, so
    the scan is neither recorded nor replayed (:func:`toolchain_identified`)."""
    compiler = nvcc_release()
    if UNREADABLE in compiler:
        return None
    blob = json.dumps([arch, list(nvcc_flags or []), opt_ptxas,
                       list(include_dirs or []), toolchain_env(), compiler, _libraries.identity()],
                      sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


# Env-flag spellings that add include search dirs. Any other include-ish token
# makes the env unparseable, and that refuses reuse: a missed
# ``--include-path=DIR`` once replayed stale rows.
_ENV_DIR_FLAGS = ("-I", "-isystem", "--include-path", "-idirafter")
_ENV_INCLUDEISH = _ENV_DIR_FLAGS + ("-include", "--pre-include",
                                    "--system-include", "-isysroot",
                                    "--sysroot", "-iquote", "-imacros",
                                    "-idirafter", "-iprefix")


def _env_include_dirs() -> Optional[List[str]]:
    """Raw include dirs injected through the environment, or None when an
    include-ish flag cannot be parsed exactly (then no reuse)."""
    dirs: List[str] = []
    env = toolchain_env()
    for var in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
        try:
            toks = shlex.split(env.get(var, ""))
        except ValueError:
            return None
        for fl, value, _form in nvcc_options(toks, _ENV_DIR_FLAGS):
            if fl is not None:
                if value is None:
                    return None
                dirs.append(value)
            elif value.startswith(_ENV_INCLUDEISH):
                return None
    for var in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
        dirs += [d for d in env.get(var, "").split(os.pathsep) if d]
    # Missing dirs stay in: one created later starts resolving includes. Raw
    # paths, so the link map can catch a retargeted symlink.
    return sorted(set(dirs))


def _dir_stat(d: str) -> list:
    """A directory's guard fingerprint: mtime/ctime catch entry changes, and
    inode/size/nlink catch the directory being replaced. Missing is its own state."""
    try:
        st = os.stat(d)
    except OSError:
        return ["missing"]
    return [st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_size,
            st.st_nlink]


def _link_map(paths) -> Dict[str, str]:
    """{raw path: realpath} for every path resolved through a symlink: a
    retargeted link changes what the compiler reads while the real paths keep
    their bytes."""
    out: Dict[str, str] = {}
    for p in paths:
        try:
            real = os.path.realpath(p)
        except (OSError, ValueError):
            continue
        if real != p:
            out[p] = real
    return out


def _dir_names_sha(d: str) -> Optional[str]:
    """sha256 over the directory's sorted entry names, or None if unreadable.

    The fallback proof when a guard dir's stat moved only because an existing
    file was rewritten (the serve rewrites the posted source every request):
    a byte rewrite cannot change include resolution, a new name can."""
    try:
        return hashlib.sha256(
            "\n".join(sorted(os.listdir(d))).encode()).hexdigest()
    except OSError:
        return None


def _guard_dirs(rows: List[List[str]], base: str,
                includes: Optional[List[str]],
                tree_form: bool,
                owned: Optional[List[str]] = None) -> List[str]:
    """The directories whose stat must not move for a reuse to stand.

    ``tree_form``: the posted tree is cleared and rewritten per request, so its
    dirs are covered by the sources fingerprint and excluded. ``owned``: the
    single-file materialize root, likewise. Files beside a single-file source
    are not request-controlled; :func:`_shadow_material` answers for every
    excluded dir."""
    env_dirs = _env_include_dirs()
    if env_dirs is None:
        raise ValueError("environment include flags could not be parsed "
                         "exactly — no guard set can be trusted")
    dirs = {os.path.realpath(d) for d in (includes or [])}
    dirs.update(os.path.realpath(d) for d in env_dirs)
    if base:
        dirs.add(base)
    for row in rows:
        rel = row[0]
        p = rel if os.path.isabs(rel) else os.path.join(base, rel)
        dirs.add(os.path.dirname(os.path.realpath(p)))
    if tree_form and base:
        dirs = {d for d in dirs
                if not (d == base or d.startswith(base + os.sep))}
    # owned dirs are excluded for the tree_form reason; the shadow probe covers them
    for o in (owned or []):
        if not o:
            continue
        o = os.path.realpath(o)
        dirs = {d for d in dirs
                if not (d == o or d.startswith(o + os.sep))}
    return sorted(dirs)


def _unguarded_dirs(base: str, tree_form: bool,
                    owned: Optional[List[str]]) -> List[str]:
    """The request-controlled roots :func:`_guard_dirs` drops; the shadow probe
    answers for them."""
    out = {os.path.realpath(o) for o in (owned or []) if o}
    if tree_form and base:
        out.add(os.path.realpath(base))
    return sorted(out)


def _suffixes(path: str) -> List[str]:
    """Every trailing fragment of ``path``: ``/inc/a/dep.cuh`` gives ``dep.cuh``,
    ``a/dep.cuh``, ``inc/a/dep.cuh``. The compiler reports where an include
    landed, not how it was spelled, so every suffix counts (over-approximate:
    an extra rebuild, never a wrong cubin)."""
    parts = [p for p in os.path.normpath(path).split(os.sep)
             if p and p != "."]
    return [os.sep.join(parts[-i:]) for i in range(1, len(parts) + 1)]


def _shadow_outside(dep_paths, base: str, unguarded: List[str]) -> List[str]:
    """Dependency paths outside every request-controlled dir: the ones a new file
    in such a dir could take over. Those inside are row-hashed already."""
    out = set()
    for p in dep_paths:
        ap = p if os.path.isabs(p) else os.path.join(base, p)
        try:
            rp = os.path.realpath(ap)
        except (OSError, ValueError):
            continue
        if any(rp == d or rp.startswith(d + os.sep) for d in unguarded):
            continue
        out.add(p)
    return sorted(out)


def _shadow_occupied(dirs, outside, base: str) -> Optional[List[str]]:
    """The probe points occupied right now, sorted, or None if unanswerable.

    A probe point is (unguarded dir, trailing fragment of an outside dependency):
    where a new file could win an include resolved elsewhere. One listdir per
    dir, a stat only when the fragment's head is present (0.6 ms on a
    206-dependency TU). The head match is case-insensitive because a
    case-insensitive filesystem lets ``DEP.CUH`` win an include of ``dep.cuh``."""
    if not (isinstance(dirs, list) and isinstance(outside, list)):
        return None
    hits = set()
    for d in dirs:
        if not isinstance(d, str) or not d:
            return None
        try:
            names = {n.lower() for n in os.listdir(d)}
        except OSError:
            return None
        for p in outside:
            if not isinstance(p, str):
                return None
            ap = p if os.path.isabs(p) else os.path.join(base, p)
            for rel in _suffixes(ap):
                if rel.split(os.sep)[0].lower() not in names:
                    continue
                point = os.path.join(d, rel)
                if os.path.lexists(point):
                    hits.add(point)
    return sorted(hits)


def _shadow_material(dep_paths, base: str, unguarded: List[str]) -> dict:
    """The shadow probe material, with the occupancy it observed.

    Single-file materialization replaces only the ``.cu``, so a new
    ``dep.cuh`` beside it could take over an include resolved to
    ``inc/dep.cuh`` while the recorded rows still replay. Occupancy is a set,
    not a flag: refusing on any occupied point refused forever for an
    irrelevant same-named file, so reuse and record compare the set the scan
    saw against the set now."""
    dirs, outside = list(unguarded), _shadow_outside(dep_paths, base,
                                                     unguarded)
    return {"dirs": dirs, "outside": outside,
            "occupied": _shadow_occupied(dirs, outside, base)}


def _shadow_appeared(shadow, base: str) -> bool:
    """True when the probe points differ from what the recorded scan saw, or
    cannot be read: the reuse must be refused."""
    if not isinstance(shadow, dict):
        return True
    now = _shadow_occupied(shadow.get("dirs"), shadow.get("outside"), base)
    if now is None:
        return True
    if "occupied" not in shadow:
        # pre-occupancy record: read as nothing occupied (the old rule)
        then = []
    else:
        then = shadow["occupied"]
        if then is None:
            # the probe could not be taken when the scan ran
            return True
    if not isinstance(then, list):
        return True
    return sorted(str(x) for x in then) != now


def shadow_material(rows, raw_paths, root: str, tree_form: bool,
                    owned_dirs: Optional[List[str]]) -> dict:
    """The probe material for a scan that just ran; :func:`shadow_moved`
    re-checks it after the compile."""
    ung = _unguarded_dirs(root, tree_form, owned_dirs)
    return _shadow_material(
        list(raw_paths or []) + [r[0] for r in (rows or [])], root, ung)


def shadow_moved(shadow, root: str) -> str:
    """``""`` when the probe points are still as ``shadow`` recorded, else why
    the memo mapping may not be published.

    The other half of :func:`inputs_moved`: a re-hash cannot see a local file
    that took over an include the key names elsewhere, and once that file
    left, the poisoned entry would be reusable for good."""
    if shadow is None:
        # never taken: nothing is claimed (the sidecar path re-derives it)
        return ""
    if _shadow_appeared(shadow, root):
        return ("a file in a request-controlled directory appeared on, or "
                "left, an include-shadowing path while the build ran, so "
                "the memo key may name headers the compiler did not read")
    return ""


def record_scan(workdir: str, fp: str, *, rows: Optional[List[List[str]]],
                root: str, includes: Optional[List[str]], arch: str,
                nvcc_flags: Optional[List[str]], opt_ptxas: str,
                include_dirs: Optional[List[str]],
                tree_form: bool = False,
                raw_paths: Optional[List[str]] = None,
                owned_dirs: Optional[List[str]] = None,
                shadow: Optional[dict] = None) -> None:
    """Best-effort: remember one completed scan for :func:`reuse_scan`.

    ``root`` is the resolved base the rows are relative to. ``raw_paths`` are the
    compiler's own pre-realpath paths, so a retargeted symlink refuses reuse;
    without them nothing is recorded."""
    if not deps_fast_enabled() or not rows or not fp or raw_paths is None:
        return
    env_dirs = _env_include_dirs()
    if env_dirs is None:
        return
    try:
        path = _deps_side_path(workdir, fp)
        side = {"schema": _DEPS_SIDE_SCHEMA, "sources_fp": fp,
                "root": root, "configs": {}}
        try:
            with open(path) as f:
                old = json.load(f)
            if (isinstance(old, dict)
                    and old.get("schema") == _DEPS_SIDE_SCHEMA
                    and old.get("sources_fp") == fp
                    and old.get("root") == root
                    and isinstance(old.get("configs"), dict)):
                side = old
        except (OSError, ValueError):
            pass
        sig = _deps_sig(arch, nvcc_flags, opt_ptxas, include_dirs)
        if sig is None:
            return
        cfgs = side["configs"]
        cfgs.pop(sig, None)
        # rows are what this code's scan resolved, so another code's record must not replay
        # them (a code change once moved which file a "link/.." dependency names)
        code = code_identity.record(os.path.dirname(path))
        if code is None:
            return
        gd = _guard_dirs(rows, root, includes, tree_form, owned=owned_dirs)
        # Prefer the material taken beside the scan: occupancy observed after
        # the compile is not what the compiler resolved against.
        if shadow is None:
            shadow = shadow_material(rows, raw_paths, root, tree_form,
                                     owned_dirs)
        cfgs[sig] = {"rows": [list(r) for r in rows],
                     "owned": sorted(os.path.realpath(o)
                                     for o in (owned_dirs or []) if o),
                     "dirs": {d: _dir_stat(d) for d in gd},
                     # absent in old records, which refuse on any stat move
                     "dnames": {d: _dir_names_sha(d) for d in gd},
                     "links": _link_map(list(raw_paths) + env_dirs
                                        + list(includes or [])),
                     "shadow": shadow,
                     "tree_form": bool(tree_form),
                     "code": code,
                     "at": int(time.time())}
        while len(cfgs) > _DEPS_CFG_MAX:
            cfgs.pop(min(cfgs, key=lambda k: cfgs[k].get("at", 0)))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with _atomic_output(path, fsync=False) as f:
            json.dump(side, f)
        _prune_deps_sidecars(os.path.dirname(path))
        digest_sidecar_flush(workdir, _row_paths(rows, root))
    except Exception:
        pass


def _prune_deps_sidecars(d: str) -> None:
    try:
        names = [n for n in os.listdir(d) if n.endswith(".json")]
        if len(names) <= _DEPS_SIDE_MAX:
            return
        aged = sorted(names,
                      key=lambda n: os.path.getmtime(os.path.join(d, n)))
        for n in aged[:len(names) - _DEPS_SIDE_MAX]:
            try:
                os.unlink(os.path.join(d, n))
            except OSError:
                pass
    except OSError:
        pass


def reuse_scan(workdir: str, fp: str, *, root: str,
               includes: Optional[List[str]], arch: str,
               nvcc_flags: Optional[List[str]], opt_ptxas: str,
               include_dirs: Optional[List[str]],
               tree_form: bool = False) -> Optional["DepScan"]:
    """A recorded scan for these source bytes and config, re-proven against the
    filesystem, or None (run the real scan).

    Proof: guard dirs stat as recorded (or keep their name set), shadow probe
    unchanged, symlinks unmoved, every row re-hashes identical. No ``hint``:
    the hit path never runs a phase A."""
    if not deps_fast_enabled() or not fp:
        return None
    digest_sidecar_prime(workdir)
    try:
        with open(_deps_side_path(workdir, fp)) as f:
            side = json.load(f)
    except (OSError, ValueError):
        return None
    if not (isinstance(side, dict)
            and side.get("schema") == _DEPS_SIDE_SCHEMA
            and side.get("sources_fp") == fp
            and side.get("root") == root
            and isinstance(side.get("configs"), dict)):
        return None
    cfg = side["configs"].get(_deps_sig(arch, nvcc_flags, opt_ptxas,
                                        include_dirs))
    if not isinstance(cfg, dict):
        return None
    if not code_identity.holds(os.path.dirname(_deps_side_path(workdir, fp)), cfg.get("code")):
        return None                      # made by other code, or by code that was not known
    if bool(cfg.get("tree_form")) != bool(tree_form):
        return None
    # older records without a links map have no symlink policing
    if _env_include_dirs() is None or not isinstance(cfg.get("links"), dict):
        return None
    rows, dirs = cfg.get("rows"), cfg.get("dirs")
    # single-file records need a non-empty guard set, or nothing polices a
    # new shadowing header
    if not (isinstance(rows, list) and rows and isinstance(dirs, dict)
            and (dirs or tree_form or cfg.get("owned"))):
        return None
    # owned dirs and the posted tree are policed only by the shadow probe
    shadow = cfg.get("shadow")
    if _shadow_appeared(shadow, root):
        return None
    dnames = cfg.get("dnames") if isinstance(cfg.get("dnames"), dict) \
        else {}
    for d, st in dirs.items():
        if _dir_stat(d) != list(st):
            # same name set: an in-place rewrite, include resolution unchanged
            want = dnames.get(d)
            if not (isinstance(want, str)
                    and _dir_names_sha(d) == want):
                return None
    # a retargeted link changes what the compiler reads, invisible to dir
    # stats and row hashes
    for raw, real in cfg["links"].items():
        try:
            if os.path.realpath(raw) != real:
                return None
        except (OSError, ValueError):
            return None
    out: List[List[str]] = []
    for row in rows:
        if not (isinstance(row, list) and len(row) == 2
                and isinstance(row[0], str) and isinstance(row[1], str)):
            return None
        rel, want = row
        p = rel if os.path.isabs(rel) else os.path.join(root, rel)
        try:
            if file_digest_cached(p) != want:
                return None
        except OSError:
            return None
        out.append([rel, want])
    digest_sidecar_flush(workdir, _row_paths(out, root))
    # carry the probe state, so the record step can re-prove it after the compile
    return DepScan(sorted(out), "", None,
                   shadow if isinstance(shadow, dict) else None)


def sources_fingerprint(sources: Dict[str, str]) -> str:
    """Digest of ``{relpath: sha256}``. The full key hashes the same dict, so no
    recorded entry with this fingerprint means a guaranteed miss."""
    blob = json.dumps(dict(sources), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:32]


def sources_known(workdir: str, fp: str) -> bool:
    """Could any recorded memo entry have been built from these source bytes?

    Unstamped legacy entries count as no: that costs at most one rebuild,
    while counting them kept the ~0.15 s serial scan on every keystroke until
    the LRU turned over."""
    for ent in _load(workdir)["entries"].values():
        if ent.get("sources_fp") == fp:
            return True
    return False


def build_material(*, name: str, main: str, project_root: Optional[str],
                   sources: Dict[str, str], deps: Optional[List[List[str]]],
                   arch: str, include_dirs: Optional[List[str]] = None,
                   nvcc_flags: Optional[List[str]], opt_ptxas: str,
                   lineinfo_mode: str, lineinfo_files: Optional[List[str]],
                   split_mode: str, split_files: Optional[List[str]],
                   verify_kernels: Optional[List[str]],
                   split_builtins: bool, split_inline_helpers: bool,
                   focus: Optional[List[str]],
                   verify_mode: str = "full", library_depth: bool = True,
                   defines: Optional[List[str]] = None,
                   compiler="nvcc", posted_tree: Optional[str] = None) -> dict:
    """The full key material, toolchain identity included. ``deps=None`` means
    not scanned, and the caller must turn the memo off; never default it to []."""
    return {
        "schema": SCHEMA,
        "name": name,
        "main": main,
        # always present ([] = none): different -I precedence compiles differently
        "include_dirs": list(include_dirs or []),
        "project_root": os.path.realpath(project_root) if project_root else "",
        "sources": dict(sources),
        "posted_tree": posted_tree,
        "deps": None if deps is None else [list(d) for d in deps],
        "arch": arch,
        # order matters to nvcc
        "nvcc_flags": list(nvcc_flags or []),
        "defines": list(defines or []),
        "opt_ptxas": opt_ptxas,
        "lineinfo_mode": lineinfo_mode,
        "lineinfo_files": list(lineinfo_files or []),
        "library_depth": bool(library_depth),
        "split_mode": split_mode,
        "split_files": list(split_files or []),
        # scoped verification produces a different artifact
        "verify_kernels": list(verify_kernels or []),
        "split_builtins": bool(split_builtins),
        "split_inline_helpers": bool(split_inline_helpers),
        "verify_mode": str(verify_mode or "full"),
        "focus": sorted(focus or []),
        "compiler": compiler,
        **static_material(arch),
    }


def static_material(arch) -> dict:
    """The key's :data:`STATIC_KEY_FIELDS` for ``arch``: the toolchain's identity and the package's
    own, which read no request. Each is kept in this process (``_TOOL_CACHE`` revalidated by stat, or
    an lru_cache), so a child forked after this ran re-stats the files instead of re-reading them. A
    child that computes them itself re-reads the package's ~500 .py files for ``impl``, which took
    26-71 s with a cold page cache on a busy host."""
    from .. import __version__
    from ..clang_setup import resolve_parse_mode
    from ..cuda_shim import shim_fingerprint
    return {
        "parse_mode": resolve_parse_mode("auto"),
        "shim": shim_fingerprint(),
        "clang": clang_release(),
        "nvcc": nvcc_release(),
        "nvdisasm": nvdisasm_release(),
        "toolchain_env": toolchain_env(),
        "package_version": __version__,
        "impl": impl_digest(),
        "latency_tables": latency_tables_digest(arch),
        "libraries": _libraries.identity(),
    }


def latency_tables_digest(arch) -> str:
    """Fingerprint of the latency class table and pipe catalog for ``arch``:
    data inputs impl_digest cannot see."""
    try:
        from .. import pipeline
        return pipeline._latency_calibration(arch).fingerprint if arch else ""
    except Exception as e:
        # a key that matches nothing, never a reusable "unavailable"
        return "unavailable:%s:%s" % (type(e).__name__, os.urandom(16).hex())


def memo_key(material: dict) -> str:
    missing = [f for f in KEY_FIELDS if f not in material]
    if missing:
        raise KeyError("build-memo key material is missing "
                       f"{missing} — every build input must be in the key "
                       "(an under-specified memo serves a stale cubin)")
    extra = [f for f in material if f not in KEY_FIELDS]
    if extra:
        raise KeyError(f"build-memo key material has unknown field(s) {extra} "
                       "— add them to KEY_FIELDS deliberately")
    blob = json.dumps({f: material[f] for f in KEY_FIELDS}, sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def kernel_dir(workdir: str, name: str) -> str:
    """The kernel's own work directory ``W/<name>``, which holds its memo."""
    return os.path.join(workdir, name)


def _path(workdir: str) -> str:
    return os.path.join(workdir, MEMO_FILE)


def _load(workdir: str) -> dict:
    try:
        with open(_path(workdir)) as f:
            d = json.load(f)
        if isinstance(d, dict) and d.get("schema") == SCHEMA \
                and isinstance(d.get("entries"), dict):
            return d
    except (OSError, ValueError):
        pass
    return {"schema": SCHEMA, "entries": {}}


def lookup(workdir: str, key: str) -> Optional[dict]:
    ent = _load(workdir)["entries"].get(key)
    return ent if isinstance(ent, dict) and ent.get("version_id") else None


# Memo files are written without fsync: a memo is mutable metadata, never
# evidence, and an fsync on the live RAID costs 10-500 ms per build.
def record(workdir: str, key: str, *, version_id: str, artifact_file: str,
           name: str, focus: Optional[List[str]] = None,
           sources_fp: Optional[str] = None) -> None:
    """Remember one successful build. Best-effort: never fail a committed build."""
    try:
        d = _load(workdir)
        # pop-then-set: ``at`` is whole seconds, so insertion order breaks ties
        # and the trim keeps the newest, not whichever 64 came first
        d["entries"].pop(key, None)
        d["entries"][key] = {"version_id": version_id, "name": name,
                             "artifact_file": artifact_file,
                             "focus": sorted(focus or []), "at": int(time.time()),
                             **({"sources_fp": sources_fp} if sources_fp
                                else {})}
        if len(d["entries"]) > MAX_ENTRIES:
            order = {k: i for i, k in enumerate(d["entries"])}
            keep = sorted(d["entries"].items(),
                          key=lambda kv: (kv[1].get("at", 0), order[kv[0]]),
                          reverse=True)[:MAX_ENTRIES]
            # restore insertion order so the next trim reads the same order
            d["entries"] = {k: v for k, v in
                            sorted(keep, key=lambda kv: order[kv[0]])}
        os.makedirs(workdir, exist_ok=True)
        with _atomic_output(_path(workdir), fsync=False) as f:
            json.dump(d, f)
    except (OSError, ValueError, TypeError):
        pass


def forget(workdir: str, key: str) -> None:
    """Drop one entry (used when its frozen version can no longer be read)."""
    try:
        d = _load(workdir)
        if d["entries"].pop(key, None) is not None:
            with _atomic_output(_path(workdir), fsync=False) as f:
                json.dump(d, f)
    except (OSError, ValueError, TypeError):
        pass


_items.on_forget_scope(_forget_digest_scope)
