"""Discover source entries and reconcile them with the built cubin's symbols: the AST and
mangled guesses are provisional, the ELF and its demangled ABI define what launches, and an
ambiguous name refuses with its candidates."""
from __future__ import annotations

import collections
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

from rsi_core import identity

from . import cuda_shim, libraries, parse_inputs
from .splitter import is_global_fn, walk_in_files, safe_kind


# 1. Source-level entry discovery (templates provisional until a build)

def _qualified_name(cur) -> str:
    parts = [cur.spelling]
    p = cur.semantic_parent
    while p is not None and safe_kind(p) in ("NAMESPACE", "CLASS_DECL",
                                             "STRUCT_DECL", "CLASS_TEMPLATE"):
        if p.spelling:
            parts.append(p.spelling)
        p = p.semantic_parent
    return "::".join(reversed(parts))


def _params_of(cur) -> List[dict]:
    out = []
    for ch in cur.get_children():
        if safe_kind(ch) != "PARM_DECL":
            continue
        t = ch.type
        canon = ""
        try:
            canon = t.get_canonical().spelling
        except Exception:
            pass
        out.append({"name": ch.spelling or "", "type": t.spelling,
                    "canonical": canon or t.spelling})
    return out


def _template_params(cur) -> List[str]:
    out = []
    for ch in cur.get_children():
        k = safe_kind(ch)
        if k in ("TEMPLATE_TYPE_PARAMETER", "TEMPLATE_NON_TYPE_PARAMETER",
                 "TEMPLATE_TEMPLATE_PARAMETER"):
            out.append(ch.spelling or "?")
    return out


# Detached AST memo keyed by parsed bytes plus closure and search identity; results are copied.

_AST_CACHE_MAX = 64
_AST_DEP_MAX_FILES = 32
_AST_DEP_MAX_BYTES = 4 * 1024 * 1024

# The closure tier caches only with readable names and content, no moving inputs and every
# include literal within the listed roots; noise names, embeds, macro-built names and time
# macros refuse. KSCOPE_AST_CLOSURE_CACHE disables this tier, KSCOPE_AST_CACHE both.
_AST_CLOSURE_MAX_FILES = 256
_AST_NAMES_MAX = 512
_AST_UNCACHEABLE_SRC = re.compile(
    r"#\s*(?:include|import|embed)|__has_(?:include|embed)")
_AST_UNCACHEABLE_SCAN = re.compile(
    rb"#\s*(?:include|import|embed)|__has_(?:include|embed)")
_ast_cache: "dict[tuple, tuple]" = {}      # key -> (result, depfile)
_ast_cache_order: List[tuple] = []
_ast_cache_stats = {"hits": 0, "misses": 0, "bypasses": 0}
_ast_cache_lock = __import__("threading").Lock()


def _ast_cache_enabled() -> bool:
    return os.environ.get("KSCOPE_AST_CACHE", "1") not in ("0", "off")


def _closure_cache_enabled() -> bool:
    return os.environ.get("KSCOPE_AST_CLOSURE_CACHE", "1") not in ("0", "off")


def ast_cache_clear() -> None:
    with _ast_cache_lock:
        _ast_cache.clear()
        _ast_cache_order.clear()
        for k in _ast_cache_stats:
            _ast_cache_stats[k] = 0


def _sha_file(path: str, accept=None):
    """sha256 of the file, None when unreadable, over budget, or rejected by ``accept``."""
    import hashlib
    try:
        raw = open(path, "rb").read(_AST_DEP_MAX_BYTES + 1)
    except OSError:
        return None
    if len(raw) > _AST_DEP_MAX_BYTES:
        return None
    if accept is not None and not accept(raw):
        return None
    return hashlib.sha256(raw).hexdigest()


_HAS_INCLUDE_AT = re.compile(rb"__has_include(?:_next)?\b")
_HAS_INCLUDE_ARG = re.compile(rb"\s*\(\s*(<[^>\n]*>|\"[^\"\n]*\")\s*\)")


_HAS_INCLUDE_TEST = re.compile(rb"(?:defined\s*\(?|#\s*ifn?def)\s*$")


def _has_include_ok(raw: bytes, allowed=()) -> bool:
    """False when a ``__has_include`` asks about a file the closure memo's listings cannot see
    appear (a noise name, a macro argument, or a spelling that could become one); the feature
    test itself asks about no file."""
    for m in _HAS_INCLUDE_AT.finditer(raw):
        rest = raw[m.end():m.end() + 1024]
        if not rest.lstrip().startswith(b"("):
            if _HAS_INCLUDE_TEST.search(raw[max(0, m.start() - 64):m.start()]):
                continue
            return False
        a = _HAS_INCLUDE_ARG.match(rest)
        if a is None:
            return False
        name = a.group(1)[1:-1].decode("utf-8", "replace")
        if _ast_noise_path(name) or _escapes(name, allowed):
            return False
    return True


_EMBED_AT = re.compile(rb"#\s*embed\b|__has_embed\b")
_INCLUDE_NAME = re.compile(
    rb"#\s*(?:include(?:_next)?|import)\s*(<[^>\n]*>|\"[^\"\n]*\")")


_SPLICE = re.compile(rb"\\[ \t\f\v]*(?:\r\n|\r|\n)")
#: an include directive whose operand is not a literal name
_INCLUDE_NOT_LITERAL = re.compile(
    rb"#\s*(?:include(?:_next)?|import)\b(?!\s*[\"<])")
#: a comment between `#` and the directive name (`#/**/include`) hides it from the others
_HASH_COMMENT = re.compile(rb"#\s*/\*")
#: what no scan here can read, or no key holds: the two forms above, pragmas that read files or rename
#: includes, and the macros that expand to a clock or a file's time (a
#: header replaced with the same bytes and a new mtime changed `__TIMESTAMP__` under a fresh-looking key)
_UNREADABLE = re.compile(
    rb"#\s*/\*|#\s*(?:include(?:_next)?|import)\b(?!\s*[\"<])"
    rb"|(?i:pragma)[^\n]*dependency|include_alias"
    rb"|__(?:TIMESTAMP|DATE|TIME)__")


def _escapes(name: str, allowed=()) -> bool:
    """An include name that can resolve outside every listed dir (``..``, or absolute outside
    ``allowed``)."""
    parts = name.replace("\\", "/").split("/")
    if ".." in parts:
        return True
    if name.startswith(("/", "\\")):
        try:
            real = os.path.realpath(name)
        except ValueError:                 # an embedded NUL byte: no dir vouches for it
            return True
        return not any(real == r or real.startswith(r + os.sep)
                       for r in allowed)
    return False


def _scan_text(raw: bytes) -> bytes:
    """``raw`` with line splices joined and ``%:`` spelled ``#``. Comments stay: reading one only
    refuses more, and dropping them needs a real lexer (a raw string may hold ``/*``)."""
    return _SPLICE.sub(b"", raw).replace(b"%:", b"#")


def _closure_bytes_ok(raw: bytes, scanned: bool = False,
                      allowed=()) -> bool:
    """The closure memo's test of one file's bytes (via :func:`_scan_text`): no embeds, every
    include a literal non-noise name, every ``__has_include`` answerable by the listings."""
    if not scanned:
        raw = _scan_text(raw)
    if _EMBED_AT.search(raw) or _UNREADABLE.search(raw):
        return False
    for m in _INCLUDE_NAME.finditer(raw):
        name = m.group(1)[1:-1].decode("utf-8", "replace")
        if _ast_noise_path(name) or _escapes(name, allowed):
            return False
    return _has_include_ok(raw, allowed)


#: how far before the parse the change guard reaches: coarse clocks stamp writes a tick early
_CLOSURE_SETTLE_NS = 1_000_000_000


def _written_since(path: str, t_ns: int) -> bool:
    """The file changed at or after ``t_ns`` (or is unreadable), by st_ctime_ns: tar, cp -p and
    utime restore mtimes, never ctimes."""
    try:
        return os.stat(path).st_ctime_ns >= t_ns
    except OSError:
        return True


def _arg_search_dirs(args) -> List[str]:
    """Dirs a clang arg list adds to the search: -I/-isystem and each -include's dir (the shim)."""
    from .clang_setup import _search_path_args
    return [os.path.dirname(os.path.realpath(path)) if option == "-include"
            else os.path.realpath(path)
            for option, path in _search_path_args(args)]


def _allowed_dep_roots(includes: List[str], root: str):
    """Prefixes a cacheable included file may live under: the caller's dirs plus the clang args'."""
    roots = [os.path.realpath(d) for d in includes] + [root]
    roots += _arg_search_dirs(cuda_shim.clang_args())
    return tuple(sorted(set(roots)))


def search_dir_state(args) -> "tuple | None":
    """``(path, sha256)`` of every non-noise file under the non-system dirs ``args`` searches
    (the shim), or None over budget."""
    # a shipped library's tree is pinned by hash and checked before each use (libraries.py), so its
    # state is its name and commit, never a walk of its files (CUTLASS's 875 are over the budget)
    pinned = tuple(tree + os.sep for _name, tree in libraries.roots())
    dirs = [d for d in _arg_search_dirs(args)
            if not (d + os.sep).startswith(parse_inputs.SKIP_PREFIXES + pinned)]
    names = _names_fingerprint(dirs)
    if names is None:
        return None
    out = [("libraries", tuple(map(tuple, libraries.identity())))] if pinned else []
    for p in names:
        if not isinstance(p, str):
            out.append(p)                  # a symlink's record, as listed
            continue
        sha = _sha_file(p)
        if sha is None:
            return None
        out.append((p, sha))
    return tuple(out)


# serve noise is excluded only because a parse including such a name bypasses caching; older serves marked a reference
# twin pending beside the kernel (.twin-pending.*), which a work dir may still hold, and a build's inline-SASS pass
# keeps its store staged there until the compile ends (serve/inline_sass_build.py)
_AST_NOISE_RE = re.compile(
    r"(\.(h5|json|lock|log|cubin|bin|ptx|sass|ncu-rep|nvvp|sqlite)$)|(^rn_)|(^\.twin-(pending\.|tmp-))"
    r"|(\.json\.staged$)")
# serve-owned top-level churn, the kernel's derivatives (.products) included; an included file
# under these roots forbids caching (_ast_noise_path). The kernel's lasting records are here too: its
# build memo's sidecars (serve/buildmemo.py:DEPS_DIR) and its library headers' rows
# (library_sources.py:DEPS_FILE). A kernel's first build writes them after its background parse has
# listed the directory, so while the listing counted them the run after that build parsed again. A
# parse that includes a file under them, or asks __has_include about one, stays uncacheable through
# _ast_noise_path, so leaving their churn out of the key cannot serve a stale parse.
_AST_NOISE_DIRS = frozenset({"inlinesass", "runs", ".stages", ".proof", "shadow", "plans", "ktime",
                             "textedits", ".products", "build_memo_deps", ".library_deps"})
# A build's own scratch beside the kernel, there only while it compiles: nvcc's scratch directory and the
# proof's link to the kernel's directory with the staging links that repoint it. The build parses its source
# in the background while they exist (serve/recompile_phased.py:_prewarm_entries), and while a listing
# counted them that parse was never kept and the run after the build parsed again. A listing skips such a
# name at its roots whatever it is when read, because a link caught mid-rename or mid-removal is no longer a
# directory. A path with such a name in it is noise, so a parse that reads through one, or asks about one, is
# never kept. The proof owns these names and hands them out through verify (verify.BUILD_SCRATCH_PREFIXES),
# since its link's name stays inside the proof's own modules (tests/test_verify_linkproof.py).
_ast_scratch_prefixes: Optional[tuple] = None


def _ast_noise(basename: str) -> bool:
    return bool(_AST_NOISE_RE.search(basename))


def _ast_scratch(name: str) -> bool:
    """A name of a build's own scratch (see above)."""
    global _ast_scratch_prefixes
    if _ast_scratch_prefixes is None:
        from .verify import BUILD_SCRATCH_PREFIXES
        _ast_scratch_prefixes = BUILD_SCRATCH_PREFIXES
    return name.startswith(_ast_scratch_prefixes)


def _ast_noise_path(path: str) -> bool:
    """The base name is noise, a directory component is a serve-owned noise dir, or any component
    is a build's scratch."""
    parts = path.replace("\\", "/").split("/")
    return (_ast_noise(parts[-1])
            or any(d in _AST_NOISE_DIRS for d in parts[:-1])
            or any(_ast_scratch(p) for p in parts))


def _main_identity(main_path: str, walked) -> Optional[tuple]:
    """The main source's part of a memo key: its spelling, which file it is (its realpath), and the
    realpath of the directory its path names, where a quoted include is looked for first. None when the
    listing did not read both directories, so a header that appears beside it could not move the key;
    ``walked`` holds the realpath of every directory the listing read. A directory it skips (a noise
    directory or a build's scratch directly under a root), or one outside every root, leaves the parse
    unkept. The in-process memo and gdb_validate's disk tier both key by it.

    The path's directory is resolved as written, since a link's ``..`` leaves from its target and
    abspath would collapse it first. A link anywhere on the way that is repointed moves the realpath or
    the directory, so it misses (the proof link's ``main.cu``
    retargeted from a.cu to b.cu kept a.cu's entries, so did a linked directory outside the roots, and so did a
    main source that is itself a link reached through a repointed directory link)."""
    real = os.path.realpath(main_path)
    written_dir = os.path.realpath(os.path.dirname(os.path.join(os.getcwd(), main_path)))
    if written_dir not in walked or os.path.dirname(real) not in walked:
        return None
    try:
        st = os.stat(real)
    except OSError:
        return None
    # a main file with a second name is also which inode it is, as the listing records any such file:
    # its scratch name is skipped there, and `#import` of a hard-linked alias depends on
    # that inode
    from .statkey import inode_key
    inode = inode_key(st) if st.st_nlink > 1 else None
    # the spelling as given, not abspath: clang's __FILE__ is that spelling
    return (os.fspath(main_path), real, written_dir, inode)


def _target_id(path: str) -> tuple:
    """(st_dev, st_ino) of a symlink's target, or (None,) when it dangles: the path alone misses
    a target replaced under the same name."""
    from .statkey import inode_key
    try:
        return inode_key(os.stat(path))
    except OSError:
        return (None,)


def _names_fingerprint(dirs, walked=None) -> "tuple | None":
    """Fingerprint non-noise names, link targets and hard-link identities, following dirs
    cycle-safely; None when unreadable or over budget. ``walked``, a set, receives the realpath of
    each directory read."""
    names = set()
    links = set()
    seen_dirs = set() if walked is None else walked
    inodes = set()
    # (dir, top): a caller-given root skips its direct noise subdirs; deeper trees walk whole
    stack = [(os.path.realpath(d), True) for d in dirs]
    while stack:
        d, top = stack.pop()
        if d in seen_dirs or not os.path.isdir(d):
            continue
        seen_dirs.add(d)
        try:
            with os.scandir(d) as it:
                for e in it:
                    if top and _ast_scratch(e.name):
                        continue               # a build's own scratch, see above
                    if e.is_dir(follow_symlinks=True):
                        if top and e.name in _AST_NOISE_DIRS:
                            continue           # serve-owned churn, see above
                        stack.append((os.path.realpath(e.path), False))
                    elif not _ast_noise(e.name):
                        names.add(e.path)
                    if e.is_symlink():
                        links.add((e.path, os.path.realpath(e.path))
                                  + _target_id(e.path))
                    elif not e.is_dir(follow_symlinks=False):
                        try:
                            st = e.stat(follow_symlinks=False)
                        except FileNotFoundError:
                            if _ast_noise(e.name):
                                continue       # noise removed since the read (a proof's record)
                            raise
                        if st.st_nlink > 1:        # a second name somewhere
                            inodes.add((e.path, st.st_dev, st.st_ino))
                    if len(names) + len(links) + len(inodes) > _AST_NAMES_MAX:
                        return None
        except OSError:
            return None
    return tuple(sorted(names)) + tuple(sorted(links)) + tuple(sorted(inodes))


def _depfile_fresh(deps) -> bool:
    for path, sha in deps:
        if _sha_file(path) != sha:
            return False
    return True


def list_global_entries(main_path: str,
                        includes: Optional[List[str]] = None,
                        project_root: Optional[str] = None,
                        defines: Optional[List[str]] = None,
                        vouched: Optional[dict] = None,
                        memo_only: bool = False,
                        src: Optional[str] = None,
                        system_out: Optional[list] = None,
                        parses: Optional[dict] = None) -> Optional[dict]:
    """Defined project __global__ entries of the TU, headers included (overloads distinct,
    templates provisional), parsed with ``defines`` (the build's tokens). A cached result is
    copied only after fresh closure and search identity checks.

    ``vouched``: ``{realpath: (sha256, st_ctime_ns, st_ino)}`` of files the caller wrote just before
    this parse, read and stat'ed before it starts (``vouch``). The memo keeps a parse whose closure
    was written within its settle window only when each such file still has the vouched bytes,
    ctime and inode, so nothing wrote or replaced it since, during the parse included (a build's
    freshly materialized tree, parsed beside its compile, is otherwise never kept).

    ``memo_only``: answer from the memo or not at all (None), never parse.

    ``src``: the main file's text as the caller read it, parsed in place of a second read, so the
    answer is the one for the bytes the caller keys it by.

    ``system_out``: a fresh parse appends ``(spelling, path, stat)`` for each system header it read,
    which the closure and the key leave out (a durable caller's cache checks them); a stat is None
    for a header written during the parse.

    ``parses``: one caller's own memo (a plan's, from its evaluation to its launch bind), keyed
    and checked as the memo is, which also keeps what the memo never does: an include-free parse
    libclang recovered from errors. The memo refuses one because what the recovery hid may change
    unseen (tests/test_ast_cache.py); a caller takes that risk for the seconds it holds one."""
    import copy
    import hashlib
    from .clang_setup import defines_to_flags
    if includes is None:
        includes = [os.path.dirname(os.path.abspath(main_path))]
    root = os.path.realpath(project_root
                            or os.path.dirname(os.path.abspath(main_path)))
    dflags = defines_to_flags(defines)
    if src is None:
        src = open(main_path).read()
    key = None
    # which memo may hold this parse: include-free, the closure memo, or none
    tier = None
    if _ast_cache_enabled() \
            and not parse_inputs.cache_bypassed():
        scan = _scan_text(src.encode())
        if _UNREADABLE.search(scan):
            pass                           # no tier can vouch for it
        elif not _AST_UNCACHEABLE_SCAN.search(scan):
            tier = "plain"
        elif _closure_cache_enabled() and _closure_bytes_ok(
                scan, scanned=True, allowed=_allowed_dep_roots(includes, root)):
            tier = "closure"
    names = ident = None
    if tier is not None:
        walked = set()
        names = _names_fingerprint(list(includes) + [root], walked)
        if names is not None:
            ident = _main_identity(main_path, walked)
            if ident is None:
                tier = None                # the listing leaves its directory out: no tier can vouch for it
    if tier is not None:
        state = (search_dir_state(cuda_shim.clang_args())
                 if tier == "closure" else ())
        if names is not None and state is not None:
            key = (ident,
                   hashlib.sha256(src.encode()).hexdigest(),
                   tuple(os.path.realpath(d) for d in includes), root,
                   tuple(cuda_shim.clang_args() + dflags), names)
            if tier == "closure":
                key = key + ("closure", state)
            with _ast_cache_lock:
                entry = _ast_cache.get(key)
            if entry is None and parses is not None:
                entry = parses.get(key)
            if entry is not None:
                result, deps = entry
                if _depfile_fresh(deps):       # re-hash OUTSIDE the lock
                    with _ast_cache_lock:
                        _ast_cache_stats["hits"] += 1
                    return copy.deepcopy(result)
                with _ast_cache_lock:          # an included file changed
                    if _ast_cache.get(key) is entry:
                        _ast_cache.pop(key, None)
                        try:
                            _ast_cache_order.remove(key)
                        except ValueError:
                            pass
            with _ast_cache_lock:
                _ast_cache_stats["misses"] += 1
    if memo_only:
        return None
    if key is None and _ast_cache_enabled():
        with _ast_cache_lock:
            _ast_cache_stats["bypasses"] += 1
    out, closure, deps = _list_global_entries_uncached(
        main_path, src, includes, root, closure_tier=(tier == "closure"), dflags=dflags,
        vouched=vouched, system_out=system_out,
        keep_recovered=parses is not None and key is not None)
    # expose the closure for durable caller caches; an unfingerprintable one stays absent
    if closure is not None:
        out["deps"] = list(closure)
    if key is not None and deps is not None:
        # re-list after the parse: a name or link that moved during it invalidates both tiers, and
        # so does a main source that became another file (a link
        # repointed mid-parse)
        walked_after = set()
        if (_names_fingerprint(list(includes) + [root], walked_after) != key[5]
                or _main_identity(main_path, walked_after) != key[0]
                or (tier == "closure"
                    and search_dir_state(cuda_shim.clang_args()) != key[7])):
            deps = None
    if key is not None and deps is not None and parses is not None:
        parses[key] = (copy.deepcopy(out), deps)
    # the include-free memo never keeps an error-recovered parse (tests/test_ast_cache.py); the
    # closure memo takes a plain error
    if key is not None and deps is not None and (tier == "closure" or not out["notes"]):
        with _ast_cache_lock:
            if key not in _ast_cache:
                _ast_cache[key] = (copy.deepcopy(out), deps)
                _ast_cache_order.append(key)
                while len(_ast_cache_order) > _AST_CACHE_MAX:
                    _ast_cache.pop(_ast_cache_order.pop(0), None)
    return out


def _vouched_for(vouched: Optional[dict], path: str, sha: str) -> bool:
    """``path`` holds the vouched bytes and nothing wrote or replaced it since they were read (its
    ctime and inode: a materialize removes the tree and writes new files)."""
    want = (vouched or {}).get(path)
    if not want or want[0] != sha:
        return False
    try:
        st = os.stat(path)
    except OSError:
        return False
    return (st.st_ctime_ns, st.st_ino) == want[1:]


def vouch(paths_sha: dict) -> dict:
    """``{realpath: (sha256, st_ctime_ns, st_ino)}`` for the files that hold the expected bytes now:
    stat'ed before they are read, so a write after the stat shows as a newer ctime or inode later."""
    import hashlib
    out = {}
    for path, sha in paths_sha.items():
        try:
            st = os.stat(path)
            with open(path, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != sha:
                    continue
        except OSError:
            continue
        out[os.path.realpath(path)] = (sha, st.st_ctime_ns, st.st_ino)
    return out


def _system_stat(path: str, settled_ns: int) -> Optional[tuple]:
    """A system header's identity and times, or None when it does not stat or changed at or after
    ``settled_ns`` (its bytes may not be the ones parsed)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    if st.st_ctime_ns >= settled_ns:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _list_global_entries_uncached(main_path: str, src: str,
                                  includes: List[str], root: str,
                                  closure_tier: bool = False, dflags: List[str] = (),
                                  vouched: Optional[dict] = None,
                                  system_out: Optional[list] = None,
                                  keep_recovered: bool = False):
    """-> ``(result_dict, closure_or_None, depfile_or_None)``; ``keep_recovered``: a caller's own
    memo may keep an include-free parse libclang recovered from errors, so it gets a depfile."""
    from .clang_setup import drop_tu_caches, get_index
    args = cuda_shim.clang_args() + [a for d in includes for a in ("-I", d)] + list(dflags)
    # neither memo keeps a parse whose closure changed after this instant (st_ctime_ns)
    parse_started_ns = time.time_ns() - _CLOSURE_SETTLE_NS
    tu = get_index().parse(main_path, args=args,
                           unsaved_files=[(main_path, src)])
    try:
        return _entries_of_unit(tu, main_path, includes, root, closure_tier, vouched, system_out,
                                parse_started_ns, keep_recovered)
    finally:
        # the walk's cursor memos hold the unit in a cycle only a gc pass would free
        drop_tu_caches(tu)


def _entries_of_unit(tu, main_path: str, includes: List[str], root: str, closure_tier: bool,
                     vouched: Optional[dict], system_out: Optional[list], parse_started_ns: int,
                     keep_recovered: bool = False):
    """_list_global_entries_uncached's reading of its parsed unit."""
    closure: "list | None" = []
    main_real = os.path.realpath(main_path)
    allowed = _allowed_dep_roots(includes, root)
    system_seen: set = set()
    try:
        for inc in tu.get_includes():
            p = os.path.realpath(str(inc.include))
            if _ast_noise(os.path.basename(p)) or _ast_noise_path(p):
                # an included file the names fingerprint would ignore: caching would blind it
                closure = None
                break
            if p == main_real or p.startswith(parse_inputs.SKIP_PREFIXES):
                if system_out is not None and p != main_real and p not in system_seen:
                    system_seen.add(p)
                    system_out.append((str(inc.include), p,
                                       _system_stat(p, parse_started_ns)))
                continue                   # the key covers the main file
            if not any(p == r or p.startswith(r + os.sep)
                       for r in allowed):
                closure = None             # outside every fingerprintable
                break                      # dir: bypass caching
            if p not in closure:
                closure.append(p)
    except Exception:
        closure = None                     # unknowable closure: bypass
    diags = list(tu.diagnostics)
    notes = [f"{d.severity}:{d.spelling}" for d in diags
             if d.severity >= 3][:20]
    if any(d.severity >= 4 for d in diags):
        # A fatal diagnostic (a missing include, a cut parse): the file's later appearance is
        # invisible to every fingerprint, so nothing may cache.
        closure = None
    depfile: "list | None" = None
    # the include-free memo never keeps an error-recovered parse (tests/test_ast_cache.py), so it
    # gets a depfile only for a caller's own memo (keep_recovered); the closure memo takes a plain
    # error but refuses an unanswerable __has_include
    if closure is not None and (closure_tier or not notes or keep_recovered) \
            and len(closure) <= (_AST_CLOSURE_MAX_FILES if closure_tier
                                 else _AST_DEP_MAX_FILES):
        depfile = []
        for p in closure:
            # read the closure's bytes too: a shim-pulled header may be the project's
            sha = _sha_file(p, accept=lambda raw: _closure_bytes_ok(
                raw, allowed=allowed))
            if sha is None or (_written_since(p, parse_started_ns)
                               and not _vouched_for(vouched, p, sha)):
                depfile = None             # unreadable, over budget, asks,
                break                      # or written during the parse
            depfile.append((p, sha))
    entries: List[dict] = []
    seen = set()

    def _under_root(p: str) -> bool:
        return p == root or p.startswith(root + os.sep)

    # prune only provably foreign subtrees; cross-file nested project definitions survive
    for c in walk_in_files(tu, _under_root):
        k = safe_kind(c)
        if k not in ("FUNCTION_DECL", "FUNCTION_TEMPLATE"):
            continue
        if not c.is_definition() or not is_global_fn(c):
            continue
        loc = c.location
        if loc.file is None:
            continue
        fpath = os.path.realpath(str(loc.file))
        if not (fpath == root or fpath.startswith(root + os.sep)):
            continue                       # outside the project: library code
        key = (fpath, loc.line, loc.column, c.spelling)
        if key in seen:                    # defensive: one cursor per def
            continue
        seen.add(key)
        is_tmpl = (k == "FUNCTION_TEMPLATE")
        mangled = ""
        if not is_tmpl:
            try:
                mangled = c.mangled_name or ""
            except Exception:
                mangled = ""
        extern_c = bool(mangled) and mangled == c.spelling
        entries.append({
            "name": c.spelling,
            "qualified_name": _qualified_name(c),
            "file": os.path.relpath(fpath, root),
            "line": loc.line, "col": loc.column,
            "params": _params_of(c),
            "is_template": is_tmpl,
            "template_params": _template_params(c) if is_tmpl else [],
            "extern_c": extern_c,
            "mangled_guess": mangled,
        })
    # every fatal or missing-file diagnostic, named (types may be wrong); absent when none
    missing = [d.spelling for d in diags
               if d.severity >= 4 or (d.severity >= 3
                                      and "file not found" in d.spelling)][:3]
    out = {"entries": entries, "notes": notes}
    if missing:
        out["missing"] = missing
    return out, closure, (tuple(depfile) if depfile is not None else None)


# 2. Built-cubin symbol catalog (post-build ABI truth)
_SHF_COMPRESSED = 0x800
_RELOC_ENTSIZE = {4: 24, 9: 16, 19: 8}


def _validate_sections(cubin_bytes: bytes, secs) -> None:
    """Refuse section shapes that a cubin cannot hold (compressed past EOF, bad reloc/symtab links)."""
    import struct
    n = len(secs)
    e_machine = struct.unpack_from("<H", cubin_bytes, 18)[0]
    for s in secs:
        if s.flags & _SHF_COMPRESSED and s.offset + s.size > len(cubin_bytes):
            raise ValueError("compressed section past end of cubin")
        if s.type in _RELOC_ENTSIZE and s.entsize != _RELOC_ENTSIZE[s.type]:
            raise ValueError("corrupt relocation section")
        if s.type in (2, 11) and (not (0 < s.link < n) or secs[s.link].type != 3
                                  or s.entsize != 24 or s.size % 24 != 0):
            raise ValueError("corrupt symbol table")
        if s.type == 6 and (not (0 < s.link < n) or secs[s.link].type != 3):
            raise ValueError("corrupt dynamic section")
        if s.type in (5, 0x6ffffff6, 0x6fffffff) and (not (0 < s.link < n) or secs[s.link].type not in (2, 11)):
            raise ValueError("corrupt hash/version section")
        if s.type == 0x70000003 and e_machine in (40, 243):
            raise ValueError("unsupported attributes section")


def cubin_symbols(cubin_bytes: bytes) -> List[str]:
    """STT_FUNC symbol names (launchable entries) in symtab order; ValueError when unreadable."""
    from rsi_core.elf_sections import iter_symtab, sections
    secs = sections(cubin_bytes)
    _validate_sections(cubin_bytes, secs)
    return _entry_symbols(iter_symtab(cubin_bytes, secs))


def _entry_symbols(syms) -> List[str]:
    """STT_FUNC symbol names from an iterable of :class:`rsi_core.elf_sections.Symbol`."""
    # raw STO_CUDA_ENTRY bits, undefined imports excluded; without the bits, defined functions
    defined, marked = [], []
    for s in syms:
        if (s.info & 0x0F) != 2 or not s.name or s.shndx == 0:
            continue
        defined.append(s.name)
        if s.other & 0x10:
            marked.append(s.name)
    return marked or defined


def short_names(symbols: List[str], only: Optional[List[str]] = None
                ) -> Dict[str, str]:
    """symbol -> the shortest spelling ``resolve_among`` takes for it (source name, then with
    template args, then qualified, then the symbol), each verified to resolve back to it.
    ``only`` limits which symbols are named."""
    syms = [s for s in symbols if isinstance(s, str)]
    resolve = _among_resolver(syms)
    dm = demangle(syms)
    out = {}
    for sym in (syms if only is None else [s for s in only if s in dm]):
        parsed = parse_demangled(dm[sym]) if dm[sym] != sym else None
        cands = []
        if parsed is not None:
            q = parsed["qualified_name"]
            cands.append(q.split("::")[-1])
            if parsed.get("template_args") is not None:
                cands.append(display_name(parsed))
            cands.append(q)
        out[sym] = next((c for c in cands if resolve(c) == (sym, None)), sym)
    return out


# (c++filt's identity, symbols) -> their demangled text; only a demangle that ran is kept, so a
# c++filt missing, failing or timing out once is asked again next time
_DEMANGLED: "collections.OrderedDict[tuple, Tuple[str, ...]]" = collections.OrderedDict()
_DEMANGLED_MAX = 32
_DEMANGLED_LOCK = threading.Lock()      # guards _DEMANGLED


def _demangle_tuple(symbols: Tuple[str, ...]) -> Tuple[str, ...]:
    if not symbols:
        return ()
    exe = shutil.which("c++filt")
    try:
        key = (identity.tool(exe), symbols) if exe else None
    except OSError:
        key = None
    if key is not None:
        with _DEMANGLED_LOCK:
            hit = _DEMANGLED.get(key)
            if hit is not None:
                _DEMANGLED.move_to_end(key)
                return hit
        try:
            out = subprocess.run([exe], input="\n".join(symbols) + "\n",
                                 capture_output=True, text=True, timeout=20)
            lines = out.stdout.splitlines()
            if out.returncode == 0 and len(lines) == len(symbols):
                with _DEMANGLED_LOCK:
                    _DEMANGLED[key] = got = tuple(lines)
                    while len(_DEMANGLED) > _DEMANGLED_MAX:
                        _DEMANGLED.popitem(last=False)
                return got
        except (OSError, subprocess.SubprocessError):
            pass
    return tuple(symbols)                  # honest fallback: mangled as-is, never kept


def demangle(symbols: List[str]) -> Dict[str, str]:
    """symbol -> demangled text (one cached c++filt call); extern "C" maps to itself."""
    syms = tuple(symbols)
    return dict(zip(syms, _demangle_tuple(syms)))


_INTERNAL_SYM = re.compile(r"^(__lis_|_INTERNAL|\$)")


def _split_top(s: str) -> List[str]:
    """Split a demangled parameter list on top-level commas."""
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_demangled(dem: str) -> Optional[dict]:
    """A demangled signature -> ``{qualified_name, template_args, params}``, or None."""
    dem = dem.strip()
    if not dem.endswith(")"):
        return None
    depth = 0
    start = -1
    for i in range(len(dem) - 1, -1, -1):
        ch = dem[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                start = i
                break
    if start <= 0:
        return None
    params_str = dem[start + 1:-1].strip()
    head = dem[:start].strip()
    for prefix in ("void ",):              # __global__ entries return void
        if head.startswith(prefix):
            head = head[len(prefix):]
    template_args = None
    if head.endswith(">"):
        depth = 0
        for i in range(len(head) - 1, -1, -1):
            ch = head[i]
            if ch == ">":
                depth += 1
            elif ch == "<":
                depth -= 1
                if depth == 0:
                    template_args = _split_top(head[i + 1:-1])
                    head = head[:i]
                    break
    if not head or "(" in head or " " in head.replace("::", ""):
        return None                        # operator/lambda/etc.: not an entry
    params = [] if params_str in ("", "void") else _split_top(params_str)
    return {"qualified_name": head, "template_args": template_args,
            "params": params}


def entry_catalog(cubin_bytes: bytes) -> List[dict]:
    """``[{symbol, demangled, qualified_name, template_args, params}]`` of a cubin's launchable
    entries, internal ``__lis_*`` helpers excluded."""
    syms = [s for s in cubin_symbols(cubin_bytes)
            if not _INTERNAL_SYM.match(s)]
    dm = demangle(syms)
    out = []
    for s in syms:
        parsed = parse_demangled(dm[s]) if dm[s] != s else None
        if parsed is None:
            # extern "C": the symbol is the name; parameter types come from the source AST. So
            # does a C++ symbol whose signature no c++filt read: ``source_name`` is its Itanium
            # name, which resolve_symbol takes as resolve_among does, and launch/entry.py reads
            # the source by. It stays out of qualified_name, which project rows join the AST on.
            out.append({"symbol": s, "demangled": dm[s],
                        "qualified_name": s, "template_args": None,
                        "params": None, "source_name": itanium_name(s)})
        else:
            out.append({"symbol": s, "demangled": dm[s], **parsed})
    return out


# 3. Name -> symbol resolution (fail-closed on ambiguity)
def display_name(entry: dict) -> str:
    """An entry's name as build replies print it: ``k<float>`` for a template instantiation,
    else its qualified name."""
    if entry.get("template_args") is None:
        return entry["qualified_name"]
    return entry["qualified_name"] + "<" + ", ".join(entry["template_args"]) + ">"


def entry_spellings(entry: dict) -> set:
    """The whole spellings that name one entry, as _spelling writes them: its demangled
    signature, with or without the ``void``, and for a template instantiation its display_name."""
    out = {_spelling(entry["demangled"]),
           _spelling(re.sub(r"^\s*void\s+", "", entry["demangled"]))}
    if entry.get("template_args") is not None:
        out.add(_spelling(display_name(entry)))
    return out


def _named(entries: List[dict]) -> str:
    """``k<float> (_Z1kIfEvPT_), ...``: entries as a refusal lists them, so that the caller can
    copy either spelling."""
    return ", ".join(f"{display_name(e)} ({e['symbol']})" for e in entries[:20])


def resolve_symbol(catalog: List[dict], function: str) -> Tuple[Optional[dict],
                                                                Optional[str]]:
    """Resolve a user-named ``function`` against a cubin's entry catalog: its exact symbol, then
    one whole spelling (``k<float>``, as the build reply names it), then its qualified or plain
    name, which a template's instantiations share."""
    for e in catalog:
        if e["symbol"] == function:
            return e, None
    whole = [e for e in catalog if _spelling(function) in entry_spellings(e)]
    if len(whole) == 1:
        return whole[0], None
    if whole:  # overloads of one instantiation share its spelling
        return None, (f"function {function!r} is ambiguous in the built cubin — pass one "
                      f"exact symbol: {_named(whole)}")
    def names_of(e):
        q, untagged = e["qualified_name"], _ABI_TAG.sub("", e["qualified_name"])
        return q, q.split("::")[-1], untagged, untagged.split("::")[-1], e.get("source_name")
    matches = [e for e in catalog if function in names_of(e)]
    if len(matches) == 1:
        unread = _unread_namesakes(
            [e for e in catalog if e is not matches[0] and not e.get("source_name")
             and e["qualified_name"] == e["symbol"]], function)
        if unread:
            return None, _unread_why(function, unread)
        return matches[0], None
    if not matches:
        names = sorted({display_name(e) for e in catalog})
        return None, (f"function {function!r} matches no entry in the built "
                      f"cubin (entries: {names[:40]})")
    return None, (f"function {function!r} is ambiguous in the built cubin — pass one of: "
                  f"{_named(matches)}")


_MANGLED_LEN = re.compile(r"[1-9][0-9]*")
# c++filt writes a function's abi tags into its name (``k7[abi:v1]``); a source names it without
_ABI_TAG = re.compile(r"\[abi:[^\]]*\]")


def _itanium_parts(sym: str, partial: bool = False):
    """The source-name components of an Itanium function symbol's name, or None for a shape this
    does not read: ``(parts, tagged)``, where each part is ``(start, name_end, end, name)`` and
    ``sym[start:end]`` is the component's ``<length><name>`` token with its abi tags, and
    ``tagged`` says whether any component carries an abi tag.

    Reads `_Z<name>...` and a nested `_ZN...E` of source names only, each optionally marked
    internal (`L`, which clang writes for a static function and nvcc does not); a nested name with
    template arguments needs c++filt (`ns::A<int>::k`). Checked against c++filt over nvcc 13.4's
    symbols. ``partial`` returns the components read up to whatever stops the walk (a nested
    template instance's ``I``), which name a kernel's scope and then the kernel, because a
    ``__global__`` function is never a class member."""
    if not sym.startswith("_Z"):
        return None
    i = 2
    nested = sym.startswith("N", i) or sym.startswith("LN", i)
    if sym.startswith("L", i):
        i += 1
    if nested:
        i += 1
    if sym.startswith("St", i):
        i += 2
    parts, tagged = [], False
    while True:
        if nested and sym.startswith("L", i):
            i += 1
        m = _MANGLED_LEN.match(sym, i)
        if m is None or m.end() + int(m.group()) > len(sym):
            break
        start, name_end = m.start(), m.end() + int(m.group())
        i = name_end
        while sym.startswith("B", i):  # abi_tag
            t = _MANGLED_LEN.match(sym, i + 1)
            if t is None or t.end() + int(t.group()) > len(sym):
                return None
            i = t.end() + int(t.group())
            tagged = True
        parts.append((start, name_end, i, sym[m.end():name_end]))
        if not nested:
            break
    if not parts or (nested and not partial and not sym.startswith("E", i)):
        return None
    return parts, tagged


def itanium_name(sym: str) -> Optional[str]:
    """The unqualified function name of an Itanium symbol (``_Z8row_scanPKfPfS1_`` -> ``row_scan``,
    ``_ZN2ns4kernEPf`` -> ``kern``), or None for a shape this does not read: the fallback where no
    c++filt reads the symbol (_itanium_parts)."""
    read = _itanium_parts(sym)
    return read[0][-1][3] if read else None


def itanium_abi_tagged(sym: str) -> bool:
    """Whether the name of the Itanium symbol ``sym`` carries an abi tag (``_Z2k7B2v1Pf``), a
    template's too (``_ZN2ns7specialB2tgIdEEvPT_``), whose tag comes before its arguments."""
    read = _itanium_parts(sym, partial=True)
    return bool(read and read[1])


def _unread_namesakes(unread: List[dict], function: str) -> List[str]:
    """The C++ symbols among ``unread`` (entries whose name the resolver could not read: a nested
    template instance without c++filt, an anonymous namespace's template with it) that the name
    ``function`` could mean. Each one's scope and name read up to its template arguments, so
    ``mix`` and ``ns3::mix`` match ``ns3::mix<double>`` while ``k`` and ``reduce`` do not match
    ``ns::kernel_main<float>`` or ``cub::detail::reduce::DeviceReduceKernel<...>``. A symbol with
    nothing readable could be any name, so it matches a length-prefixed token of the name."""
    want = _ABI_TAG.sub("", function).split("::")
    token = re.compile(rf"(?<![0-9]){len(want[-1])}{re.escape(want[-1])}")
    out = []
    for e in unread:
        sym = e["symbol"]
        if not sym.startswith("_Z"):
            continue
        read = _itanium_parts(sym, partial=True)
        if read is None:
            if token.search(sym):
                out.append(sym)
            continue
        # every component but the last is a scope; the last is the function, whatever its name
        path = ["(anonymous namespace)" if _anon_ns(p[3]) else p[3] for p in read[0][:-1]]
        path.append(read[0][-1][3])
        if path[-len(want):] == want:
            out.append(sym)
    return sorted(out)


def _unread_why(function: str, unread: List[str]) -> str:
    return (f"function {function!r} may also name {', '.join(unread[:8])}, whose full name "
            "could not be read here — pass the exact symbol")


def resolve_among(symbols: List[str], function: str) -> Tuple[Optional[str],
                                                              Optional[str]]:
    """Resolve a user function among mangled symbols: the exact symbol wins, ambiguity returns a
    reason, no match ``(None, None)`` for the caller's refusal."""
    return _among_resolver(symbols)(function)


def _spelling(t) -> str:
    """``t`` with its whitespace normalised but its tokens kept apart: a space stays only
    between two identifier characters (word characters and ``$``, which NVCC allows), so
    ``k< float >`` reads as ``k<float>`` while ``long long`` stays apart from a type named
    ``longlong``."""
    return re.sub(r"(?<![\w$]) | (?![\w$])", "", re.sub(r"\s+", " ", str(t)).strip())


def _among_resolver(symbols: List[str]):
    """``resolve_among`` over one list with its catalog built once (short_names asks many names)."""
    syms = [s for s in symbols if isinstance(s, str)]
    symset = set(syms)
    dm = demangle(syms)
    whole_ix: Dict[str, list] = {}
    qual_ix: Dict[str, list] = {}
    catalog: List[dict] = []
    for sym in syms:
        parsed = parse_demangled(dm[sym]) if dm[sym] != sym else None
        if parsed is None:
            e = {"symbol": sym, "demangled": dm[sym],
                 "qualified_name": itanium_name(sym) or sym,
                 "template_args": None}
        else:
            e = {"symbol": sym, "demangled": dm[sym], **parsed}
        catalog.append(e)
        for sp_ in entry_spellings(e):
            whole_ix.setdefault(sp_, []).append(e)
        q, untagged = e["qualified_name"], _ABI_TAG.sub("", e["qualified_name"])
        for name in {q, q.split("::")[-1], untagged, untagged.split("::")[-1]}:
            qual_ix.setdefault(name, []).append(e)

    def resolve(function) -> Tuple[Optional[str], Optional[str]]:
        if function in symset:
            return function, None
        if not isinstance(function, str) or not function:
            return None, None
        want = _spelling(function)
        if not want:
            return None, None
        whole = whole_ix.get(want, [])
        if len(whole) == 1:
            return whole[0]["symbol"], None
        matches = qual_ix.get(function, [])
        if len(matches) == 1:
            unread = _unread_namesakes(
                [e for e in catalog if e is not matches[0] and e["qualified_name"] == e["symbol"]],
                function)
            if unread:
                return None, _unread_why(function, unread)
            return matches[0]["symbol"], None
        if len(matches) > 1:
            return None, (f"function {function!r} is ambiguous: "
                          + "; ".join(f"{e['symbol']} ({e['demangled']})"
                                      for e in matches[:20])
                          + ". Pass one symbol")
        return None, None
    return resolve


def ast_params_for(entries: List[dict], function: str) -> Optional[List[dict]]:
    """AST params ({name, type, canonical}) when exactly one source entry has that name."""
    matches = [e for e in entries
               if e["name"] == function or e["qualified_name"] == function]
    if len(matches) == 1:
        return matches[0]["params"]
    return None


def ast_entry_by_symbol(entries: List[dict], symbol: str) -> Optional[dict]:
    """The one source entry whose clang mangling is ``symbol``: the same name and parameter types,
    so this reads a C++ kernel's signature when no c++filt is there to. None for none or several."""
    want = _one_spelling(symbol)
    matches = [e for e in entries if _one_spelling(e.get("mangled_guess") or "") == want]
    return matches[0] if len(matches) == 1 else None


# nvcc's name for a file's anonymous namespace, _GLOBAL__N__<hash>_<length>_<file>_<suffix>, whose
# suffix is a hash or the file's first short symbol (``__Z2k1Pf``); one nested in another is
# plain _GLOBAL__N_, where clang writes _GLOBAL__N_1 for each
_NVCC_ANON_NS = re.compile(r"_GLOBAL__N__[0-9a-f]{8}_([1-9][0-9]*)_")


def _anon_ns(name: str) -> bool:
    """Whether a mangled name component is an anonymous namespace as nvcc or clang spells it.
    nvcc's has the file name's length before the file name, so a namespace a user named
    ``_GLOBAL__N_one`` or ``_GLOBAL__N__deadbeef_one`` is not one."""
    if name in ("_GLOBAL__N_1", "_GLOBAL__N_"):
        return True
    m = _NVCC_ANON_NS.match(name)
    return bool(m) and name[m.end() + int(m.group(1)):].startswith("_")


def _one_spelling(symbol: str) -> str:
    """``symbol`` with the two places where nvcc's and clang's manglings of one kernel differ
    spelled one way. nvcc names a file's anonymous namespace per translation unit
    (``37_GLOBAL__N__839657e7_5_lt_cu_acda59ef``) where clang writes ``12_GLOBAL__N_1``, and clang
    marks a static function internal (``_ZL2skPfi``) where nvcc writes ``_Z2skPfi``. A file has one
    anonymous namespace, and cannot hold a static and an external function of one signature, so
    no two kernels compare equal."""
    read = _itanium_parts(symbol)
    if read is None:
        return symbol
    parts = read[0]
    head = "_ZN" if symbol.startswith(("_ZN", "_ZLN")) else "_Z"
    if symbol[len(head) + symbol.startswith("_ZL"):].startswith("St"):
        head += "St"
    out = [head]
    for k, (start, name_end, end, name) in enumerate(parts):
        # a scope may be an anonymous namespace; the last component is the function itself
        scope = k < len(parts) - 1
        out.append("12_GLOBAL__N_1" if scope and _anon_ns(name) else symbol[start:name_end])
        out.append(symbol[name_end:end])
    return "".join(out) + symbol[parts[-1][2]:]
