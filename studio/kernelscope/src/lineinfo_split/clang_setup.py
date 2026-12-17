"""Configure libclang and host-shim or real-CUDA parsing.

Honor explicit library/toolkit overrides and compatible resource directories.
PCH and mutable-TU reuse are accelerators with cold-parse fallback.
Reparse requires sole TU ownership, fresh dependencies and search names.
Missing-header stand-ins are reported and never admitted to the TU cache.
"""
from __future__ import annotations

import fcntl
import gc
import glob
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Tuple

import clang.cindex as cindex
from rsi_core import io as _rio
from rsi_core import serve_mode
from rsi_core import spans as _spans

from . import libraries
from . import parse_inputs

# System libclang with a known major version first (it can serve cuda and shim mode); the pip
# wheel is the shim-only fallback.
_SYSTEM_GLOBS = [
    "/usr/lib/x86_64-linux-gnu/libclang-*.so*",
    "/usr/lib/llvm-*/lib/libclang.so*",
    "/usr/lib/llvm-*/lib/libclang-*.so*",
    "/opt/homebrew/opt/llvm*/lib/libclang.dylib",
    "/usr/local/opt/llvm*/lib/libclang.dylib",
]
_FALLBACK_GLOBS = [
    "/usr/lib/x86_64-linux-gnu/libclang.so*",
    "/usr/local/lib/libclang.so*",
    "/usr/lib/libclang.so*",
    # Xcode / CommandLineTools: no versioned resource dir, so shim mode only
    "/Library/Developer/CommandLineTools/usr/lib/libclang.dylib",
    "/Applications/Xcode.app/Contents/Developer/Toolchains/"
    "XcodeDefault.xctoolchain/usr/lib/libclang.dylib",
]

# Exclude libclang-cpp: its C++ API lacks the stable C symbols clang.cindex requires.
_LIBCLANG_CPP_RE = re.compile(r"(^|/)libclang-cpp[.-]")


def _glob_libclang(pattern: str) -> List[str]:
    return sorted(h for h in glob.glob(pattern)
                  if not _LIBCLANG_CPP_RE.search(h))

_PARSE_MODES = ("auto", "cuda", "shim")


def _lib_major_version(path: str) -> Optional[int]:
    """Major version of a libclang shared object, from its path."""
    m = re.search(r"libclang-(\d+)\.so", path) or re.search(r"/llvm-(\d+)/", path)
    if m:
        return int(m.group(1))
    m = re.search(r"libclang\.so\.(\d+)(?:\.|$)", path)
    if m and int(m.group(1)) > 1:
        return int(m.group(1))
    if not path.endswith(".dylib"):              # the Linux names stop here
        return None
    m = re.search(r"/llvm@(\d+)/", path)          # Homebrew keg llvm@21
    if m:
        return int(m.group(1))
    if path.endswith("/libclang.dylib"):
        # Xcode, CLT and Homebrew keep the resource dir beside the library: <lib>/clang/<N>
        try:
            names = os.listdir(os.path.join(os.path.dirname(path), "clang"))
        except OSError:
            return None
        majors = {int(n.split(".")[0]) for n in names
                  if re.fullmatch(r"\d+(\.\d+)*", n)}
        if len(majors) == 1:
            return majors.pop()
    return None


def _pip_wheel_lib() -> Optional[str]:
    base = os.path.join(os.path.dirname(cindex.__file__), "native")
    for name in ("libclang.so", "libclang.dylib"):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return None


def _resource_dir_for(major: int, lib: Optional[str] = None) -> Optional[str]:
    """The clang resource directory whose major version matches the chosen library."""
    env = os.environ.get("LINEINFO_SPLIT_RESOURCE_DIR")
    if env:
        if os.path.exists(os.path.join(env, "include", "__clang_cuda_runtime_wrapper.h")):
            return env
        raise RuntimeError(
            f"LINEINFO_SPLIT_RESOURCE_DIR={env} does not contain "
            "include/__clang_cuda_runtime_wrapper.h — not a clang resource dir")
    cands = [f"/usr/lib/llvm-{major}/lib/clang/{major}",
             f"/usr/lib/clang/{major}"]
    if lib and lib.endswith(".dylib"):
        cands.append(os.path.join(os.path.dirname(lib), "clang", str(major)))
    for cand in cands:
        if os.path.exists(os.path.join(cand, "include", "__clang_cuda_runtime_wrapper.h")):
            return cand
    return None


def _find_cuda_path() -> Optional[str]:
    """The CUDA install clang parses against: under a toolkit epoch its root, LINEINFO_SPLIT_CUDA_PATH
    held to it (rsi_core.toolkit.cuda_home), else the override, /usr/local/cuda or the newest
    /usr/local/cuda-* that holds include/cuda_runtime.h."""
    from rsi_core import toolkit
    try:
        cp = toolkit.cuda_home(_ambient_cuda_path, override="LINEINFO_SPLIT_CUDA_PATH")
    except ValueError as exc:
        raise RuntimeError(str(exc)) from None
    return cp if cp is None or os.path.exists(os.path.join(cp, "include", "cuda_runtime.h")) else None


def _ambient_cuda_path() -> Optional[str]:
    env = os.environ.get("LINEINFO_SPLIT_CUDA_PATH")
    if env:
        if os.path.exists(os.path.join(env, "include", "cuda_runtime.h")):
            return env
        raise RuntimeError(
            f"LINEINFO_SPLIT_CUDA_PATH={env} does not contain include/cuda_runtime.h")
    cands = ["/usr/local/cuda"] + sorted(glob.glob("/usr/local/cuda-*"), reverse=True)
    for c in cands:
        if os.path.exists(os.path.join(c, "include", "cuda_runtime.h")):
            return c
    return None


def _find_libclang() -> Optional[str]:
    env = os.environ.get("LINEINFO_SPLIT_LIBCLANG", "")
    if env:
        return env if os.path.exists(env) else None
    # One process gets one libclang, and a cuda-capable one serves shim mode too, not the reverse.
    best: Optional[Tuple[int, str]] = None
    for pattern in _SYSTEM_GLOBS:
        for hit in _glob_libclang(pattern):
            ver = _lib_major_version(hit)
            if ver is None:
                continue
            try:
                if _resource_dir_for(ver, hit) is None:
                    continue
            except RuntimeError:
                continue
            if best is None or ver > best[0]:
                best = (ver, hit)
    if best is not None:
        return best[1]
    pip = _pip_wheel_lib()
    if pip:
        return pip
    for pattern in _SYSTEM_GLOBS + _FALLBACK_GLOBS:
        hits = _glob_libclang(pattern)
        if hits:
            return hits[-1]  # prefer the highest version
    return None


@lru_cache(maxsize=1)
def configure() -> str:
    """Point ``clang.cindex`` at a usable libclang; returns the chosen path."""
    lib = _find_libclang()
    if lib is None:
        raise RuntimeError(
            "Could not find libclang.so. Install it with `pip install "
            "libclang==18.1.1` or set LINEINFO_SPLIT_LIBCLANG=/path/to/libclang.so"
        )
    # the bindings may be older than the library; we never call the niche symbols it lacks
    cindex.Config.compatibility_check = False
    try:
        cindex.Config.set_library_file(lib)
    except Exception:
        pass
    return lib


@lru_cache(maxsize=1)
def get_index() -> "cindex.Index":
    configure()
    return cindex.Index.create()


@lru_cache(maxsize=1)
def get_local_index() -> "cindex.Index":
    """An index whose units hand out only their own top-level cursors, never those of the toolkit
    PCH they load (clang_createIndex's excludeDeclarationsFromPCH): the tree split's walks then
    visit a few hundred cursors instead of the PCH's ~22 000. :func:`parse_cached` gives such a
    unit no precompiled preamble, since the exclusion would hide the preamble's cursors too, and
    the facts the walks took from the PCH's own cursors come from :func:`pch_facts`. What else the
    two kinds of unit list differently is splitter.prepare_tree_split's to reconcile."""
    configure()
    index = cindex.Index.create(excludeDecls=True)
    index._lis_local = True
    return index


def index_is_local(index) -> bool:
    return bool(getattr(index, "_lis_local", False))


def tu_is_local(tu) -> bool:
    """Was ``tu`` parsed under :func:`get_local_index`?"""
    return bool(getattr(tu, "_lis_local", False))


def tu_full_preamble(tu) -> bool:
    """Does ``tu`` have a precompiled preamble, or, for a local unit (which never has one), would
    the full unit :func:`parse_cached` makes of the same file and arguments have one? It does
    where the cache is on, and such a unit's inclusion listing needs :func:`tu_list_as_full`."""
    return bool(getattr(tu, "_lis_full_preamble", False))


# the directives a precompiled preamble may hold (clang's Lexer::ComputePreamble); any other
# ends it at its '#'
_PREAMBLE_DIRECTIVES = frozenset((
    "include", "__include_macros", "define", "undef", "line", "error", "pragma", "import",
    "include_next", "warning", "ident", "sccs", "assert", "unassert", "if", "ifdef", "ifndef",
    "elif", "elifdef", "elifndef", "else", "endif"))
# a line splice: what clang removes between two characters of a token or of the whitespace
_SPLICE_RE = re.compile(rb"\\[ \t\f\v]*(?:\r\n|\n\r|\r|\n)")
_NEWLINE_RE = re.compile(rb"[\r\n]")


def preamble_stop(tu, path: str, src: bytes, limit: int) -> Tuple[int, Optional[str]]:
    """``(end, refusal)`` of the precompiled preamble clang would make of ``src``, the main file
    of ``tu``, reading libclang's raw tokens of ``src[:limit]`` (``limit``: no later than the
    first token a preamble cannot hold). This is clang's Lexer::ComputePreamble, which skips
    comments and whole directive lines whose name it knows and stops at any other token. A
    directive line runs to the next token at the start of a line. ``end`` is where that token
    starts, or where the comments right before it start (those after the last directive), and 0
    means no preamble. ``refusal`` names a reason not to trust ``end``, and where there is one a
    caller that needs the full unit's view parses one instead of porting more of clang:
      * that token is a '#' that a comment before it on its line keeps from starting a line, and
        as clang resumes after the preamble with the same view, the full unit reads the
        directive there as stray tokens, which a unit without the preamble cannot;
      * a line splice, a digraph or a trigraph comes before it (libclang's tokens spell a splice
        into the next token, and clang reads a spelled hash or name its own way);
      * a '#' has no name on its own line (clang takes the next token as the name wherever it
        stands), or none before ``limit``."""
    tokens = tu.get_tokens(extent=tu.get_extent(path, (0, limit)))
    comment = cindex.TokenKind.COMMENT
    names = (cindex.TokenKind.IDENTIFIER, cindex.TokenKind.KEYWORD)
    prev_end = None
    in_directive = want_name = False
    hash_at = 0
    comments_at = None          # the first comment since the last directive

    def bounded(end: int, seen: int, refusal: Optional[str] = None):
        if refusal is None and _UNPLAIN_RE.search(src, 0, seen) is not None:
            refusal = "a line splice, digraph or trigraph before the preamble's end"
        return end, refusal

    for tok in tokens:
        ext = tok.extent
        a, b = ext.start.offset, ext.end.offset
        if a >= limit:
            break
        at_line_start = prev_end is None or _NEWLINE_RE.search(src, prev_end, a) is not None
        prev_end = b
        if want_name:
            # the token after the '#': a name it knows, on the same line, makes a directive line
            want_name = False
            if at_line_start:
                return bounded(hash_at, b, "a '#' whose name is on another line")
            spelling = tok.spelling
            if (tok.kind in names and spelling in _PREAMBLE_DIRECTIVES
                    and src[a:b] == spelling.encode()):
                in_directive = True
                continue
            return bounded(hash_at, b)
        if in_directive and not at_line_start:
            continue
        in_directive = False
        if tok.kind == comment:
            if comments_at is None:
                comments_at = a
            continue
        hash_tok = tok.spelling in ("#", "%:")
        if hash_tok and at_line_start:
            hash_at, want_name, comments_at = a, True, None
            continue
        end = comments_at if comments_at is not None else a
        return bounded(end, b, ("a full unit misreads the directive after its preamble"
                                if hash_tok and end > 0 else None))
    if want_name:
        return bounded(hash_at, limit, "a '#' with no name before the limit")
    return bounded(comments_at if comments_at is not None else limit, limit)


# what clang reads its own way where a preamble may end: a line splice, a digraph, a trigraph
_UNPLAIN_RE = re.compile(_SPLICE_RE.pattern + rb"|%:|\?\?")


def tu_pch_facts(tu) -> "Optional[PchFacts]":
    """The :class:`PchFacts` of the toolkit PCH a local unit loaded; None when it loaded none,
    or when they could not be read (``tu_pch_unread``)."""
    return getattr(tu, "_lis_pch_facts", None)


def tu_pch_unread(tu) -> bool:
    """Did a local unit load a PCH whose facts could not be read? Its walks would then miss what
    the PCH's cursors tell, so the split must not use it."""
    return bool(getattr(tu, "_lis_pch_unread", False))


@dataclass(frozen=True)
class PchFacts:
    """What a full unit's top-level cursors from one toolkit PCH tell the tree split, read once
    from a unit of an empty file that loads it: every cursor in that list comes from the PCH, and
    every unit that loads the PCH lists the same ones ahead of its own. ``inclusions`` are its
    inclusion directives' file names in order (None for one whose file cannot be read), as
    split_collect._pp_scan reads them; ``children`` how many top-level cursors it has;
    ``decls_without_file`` how many of its declarations have no file, which a walk could not
    prove foreign; ``files`` the realpath of every file it names."""
    inclusions: Tuple[Optional[str], ...]
    children: int
    decls_without_file: int
    files: frozenset
    # Only the parameter parse uses the shim's precompiled definitions.
    shim_definitions: Optional[frozenset] = None


_PCH_FACTS: "OrderedDict[tuple, PchFacts]" = OrderedDict()   # _pch_version(...) -> PchFacts
_PCH_FACTS_MAX = 4
_PCH_FACTS_LOCK = __import__("threading").Lock()


def _pch_version(pch: str, args: List[str], options: int) -> tuple:
    """What tells one build of ``pch`` from another, from one stat: its device, inode, size and
    modification and change times.

    Neither the name nor the inode number proves the bytes. toolkit_pch names a PCH after the
    stats of its inputs, not their content, and a rebuild unlinks the old file before it writes
    the new one, so the number can come back. A sample of the bytes cannot prove them either: a
    header moved from outside the project into it changes a few bytes in the middle of an
    11 MB file and nothing at its ends or in its size. The times can, because every write moves
    them and nothing else does: the recency touch lands on a sidecar marker (_pch_touch), never
    on the PCH. Two builds that both exist at once are two inodes, and one build follows another
    by a whole clang parse, far more than a tick of the file system's clock."""
    st = os.stat(pch)
    return (pch, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
            tuple(args), int(options))


def pch_facts(pch: str, args: List[str], options: int,
              loaded: Optional[tuple] = None) -> PchFacts:
    """:class:`PchFacts` of ``pch`` as loaded with ``args`` and ``options``, memoized per PCH file
    version (a rebuilt PCH is read again) for the last few versions. Raises when they cannot be
    read, and when the file is not the version ``loaded`` names (the :func:`_pch_version` taken
    just before a parse loaded it): another build replaced it since, so its facts would describe
    a PCH that unit never loaded."""
    key = _pch_version(pch, args, options)
    if loaded is not None and key != loaded:
        raise OSError(f"{pch} was replaced after the parse loaded it")
    memo = serve_mode.memo("clang.pch-facts", _PCH_FACTS)
    with _PCH_FACTS_LOCK:
        got = memo.get(key) if memo is not None else None
        if got is not None:
            memo.move_to_end(key)
    if got is not None:
        return got
    import tempfile
    fd, stub = tempfile.mkstemp(suffix=".cu", prefix="lis_pch_facts_")
    os.close(fd)
    try:
        tu = get_index().parse(stub, args=list(args) + ["-include-pch", pch],
                               unsaved_files=[(stub, b"")], options=int(options))
        names: list = []
        nofile = 0
        kids = fast_children(tu.cursor)
        for c in kids:
            k = c._kind_id
            if k == _INCLUSION_DIRECTIVE_ID:
                try:
                    names.append(c.get_included_file().name)
                except Exception:  # noqa: BLE001 — _pp_scan's reading of it
                    names.append(None)
            elif not (_FIRST_PP_ID <= k <= _LAST_PP_ID) and c.location.file is None:
                nofile += 1
        files = frozenset(os.path.realpath(n) for n in names if n is not None)
        definitions = None
        if options == 0 and "-nocudainc" in args:
            functions = set()
            visit_function_definitions(tu, lambda c, _parent: functions.add(c.spelling))
            definitions = frozenset(functions)
        got = PchFacts(tuple(names), len(kids), nofile, files, definitions)
        kids = c = tu = None
    finally:
        try:
            os.unlink(stub)
        except OSError:
            pass
    if _pch_version(pch, args, options) != key:
        # replaced while the empty unit loaded it: these may be the facts of the new file
        raise OSError(f"{pch} was replaced while its facts were read")
    with _PCH_FACTS_LOCK:
        if memo is not None:
            memo[key] = got
            while len(memo) > _PCH_FACTS_MAX:
                memo.popitem(last=False)
    return got


_INCLUSION_DIRECTIVE_ID = cindex.CursorKind.INCLUSION_DIRECTIVE.value
_FIRST_PP_ID = cindex.CursorKind.PREPROCESSING_DIRECTIVE.value
_LAST_PP_ID = cindex.CursorKind.INCLUSION_DIRECTIVE.value


_MISSING_INCLUDE_RE = re.compile(r"^'(.+?)' file not found")
_MISSING_STAND_IN_TEXT = ("// lineinfo_split: empty stand-in for a header the parse could not\n"
                          "// find (its symbols are unknown to the parse; statements that use\n"
                          "// them are tracked verbatim). Never installed anywhere; per-parse dir.\n")


def parse_with_missing_header_stand_ins(index: "cindex.Index", path: str,
                                        args: List[str], unsaved_files, options,
                                        max_rounds: int = 4
                                        ) -> Tuple["cindex.TranslationUnit", List[str]]:
    """Parse, retrying missing literal includes with empty stand-ins at the last -I (real
    headers keep precedence). Escaping names are refused and every stand-in is reported."""
    tu = _index_parse(index, path, args, unsaved_files, options)
    stand_ins: List[str] = []
    d = None
    for _ in range(max_rounds):
        missing: List[str] = []
        for diag in tu.diagnostics:
            if diag.severity < cindex.Diagnostic.Error:
                continue
            m = _MISSING_INCLUDE_RE.match(diag.spelling)
            if not m:
                continue
            name = m.group(1)
            if name in stand_ins or name in missing:
                continue
            if not _standable_header_name(name):
                continue                         # cannot stand in safely
            missing.append(name)
        if not missing:
            break
        if d is None:
            # One fixed root shared across parses and processes (constant stand-in text, last
            # -I); a per-parse mkdtemp leaked a directory per degraded parse. Private to this
            # user, because another user could plant a real-looking header there.
            d = _missing_headers_dir()
            os.makedirs(d, mode=0o700, exist_ok=True)
            args = list(args) + ["-I", d]
        wrote = []
        for name in missing:
            fp = os.path.join(d, name)
            try:
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                if not os.path.isfile(fp):
                    # 0600, as in the private directory; derived, so no fsync
                    _rio.atomic_write_text(fp, _MISSING_STAND_IN_TEXT, fsync=False,
                                           create_mode=0o600)
            except OSError:
                continue                         # unwritable name: leave the
            wrote.append(name)                   # diagnostic as it is
        if not wrote:
            break
        stand_ins += wrote
        tu = _index_parse(index, path, args, unsaved_files, options)
    return tu, stand_ins


# Toolkit PCHs avoid re-parsing the CUDA headers; an invalid PCH rebuilds once, then is retired.
_PCH_LOCK = __import__("threading").Lock()
_PCH_MEMO: dict = {}          # key -> pch path, or None (known bad / unbuildable)
#: option bits a PCH must carry (the preprocessing record the collect walk reads back)
_PCH_OPTION_MASK = getattr(cindex.TranslationUnit,
                           "PARSE_DETAILED_PROCESSING_RECORD", 0x01)


def _missing_headers_dir(*, create=True):
    from rsi_core.private_tmp import private_tmp_dir
    return (serve_mode.session_memo_dir("missing-headers") if serve_mode.owned_memos()
            else private_tmp_dir("lineinfo_split_missing_hdrs", create=create))


def _pch_dir(*, create=True, public=False) -> Optional[str]:
    """Where PCHs go: a serve owner's own directory, else (and for a ``public`` PCH, one that
    holds nothing a user chose, :func:`_public_pch`) the process-wide one."""
    d = (serve_mode.session_memo_dir("clang-pch")
         if serve_mode.owned_memos() and not public
         else os.environ.get("LINEINFO_SPLIT_PCH_DIR"))
    if not d:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache")
        d = os.path.join(base, "lineinfo_split", "pch")
    if not create:
        return os.path.abspath(d)
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        return None
    return d if os.access(d, os.W_OK) else None


_PCH_USED = ".used"       # <key>.pch.used: the sidecar whose time says when the PCH was last used


def _pch_touch(path: str) -> None:
    """Mark the PCH at ``path`` as just used, for the prune's recency order, on its sidecar
    marker. The PCH's own times stay as its build left them, because they key the facts read
    from it (:func:`_pch_version`)."""
    marker = path + _PCH_USED
    try:
        os.utime(marker)
    except FileNotFoundError:
        try:
            with open(marker, "ab"):
                pass
        except OSError:
            pass
    except OSError:
        pass


def _pch_last_use_ns(path: str) -> int:
    """When the PCH at ``path`` was last built or used: the later of its own modification time
    and its marker's (a rebuild leaves an older marker behind)."""
    t = os.stat(path).st_mtime_ns
    try:
        return max(t, os.stat(path + _PCH_USED).st_mtime_ns)
    except OSError:
        return t


#: how old a build's leftover must be before a prune removes it (_pch_prune_leftovers)
_PCH_LEFTOVER_AGE_S = 86400


def _pch_keep() -> int:
    """How many PCHs a PCH directory keeps: LINEINFO_SPLIT_PCH_KEEP, by default 8."""
    try:
        return int(os.environ.get("LINEINFO_SPLIT_PCH_KEEP", "8"))
    except ValueError:
        return 8


def _pch_prune(d: str, keep: Optional[int] = None) -> None:
    """Keep the ``keep`` most recently used PCHs in ``d`` (every hit touches its marker) and
    forget memo entries naming a dropped one. A marker whose PCH is gone goes too, and so does
    what killed builds left behind (:func:`_pch_prune_leftovers`). A dropped PCH's stub stays,
    touched, for :func:`_pch_prune_leftovers` to remove a day later, however old it was: no unit
    of this code reads a stub (:data:`_PCH_STUB_TEXT`), but a process of an older build may hold
    a PCH whose stub it reads, and lost it to the prunes of processes with other keys."""
    if keep is None:
        keep = _pch_keep()
    found = []
    names = os.listdir(d)
    for name in names:
        if name.endswith(".pch"):
            try:
                found.append((_pch_last_use_ns(os.path.join(d, name)), name))
            except OSError:
                pass
    for _, name in sorted(found, reverse=True)[max(keep, 1):]:
        for victim in (name, name + _PCH_USED, name + _PCH_NAMES_EXT):
            try:
                os.unlink(os.path.join(d, victim))
            except OSError:
                pass
        try:
            # its day starts now
            os.utime(os.path.join(d, name[:-len(".pch")] + ".stub.cu"), follow_symlinks=False)
        except OSError:
            pass
        gone = os.path.join(d, name)
        for k in [k for k, v in _PCH_MEMO.items() if v == gone]:
            del _PCH_MEMO[k]
    for name in names:
        if name.endswith(".pch" + _PCH_USED) and not os.path.exists(
                os.path.join(d, name[:-len(_PCH_USED)])):
            try:
                os.unlink(os.path.join(d, name))
            except OSError:
                pass
    _pch_prune_leftovers(d, names)


def _pch_prune_leftovers(d: str, names: List[str]) -> None:
    """Remove a day-old temp file of rsi_core.io's writers (``is_temp_name``: a PCH's, its
    sidecar's or its stub's, and the ``.temp-stream-*`` file clang writes beside a PCH's), or of
    the names builds used before them (``.pch.tmp``, ``.pch.tmp.temp-stream-*``), which a build
    killed between creating and renaming it leaves, a day-old empty
    ``.stub.cu`` whose PCH is gone (a pruned PCH's, a failed or killed build's, a rebuild's
    unlink), and a day-old ``.pch.names`` sidecar whose PCH is gone or ``.names.tmp`` (a build
    that failed after writing it, before its PCH was moved into place). Nothing else: a build
    writes its temp files within one parse. No build or unit reads a stub (_pch_build), so one
    removed while a build runs costs nothing."""
    import stat
    import time
    old = time.time() - _PCH_LEFTOVER_AGE_S
    for name in names:
        stub = name.endswith(".stub.cu")
        side = name.endswith(".pch" + _PCH_NAMES_EXT)
        if not (stub or side or name.endswith((".pch.tmp", _PCH_NAMES_EXT + ".tmp"))
                or ".pch.tmp.temp-stream-" in name or _rio.is_temp_name(name)):
            continue
        p = os.path.join(d, name)
        try:
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode) or st.st_mtime > old:
                continue
            if stub and (st.st_size or os.path.exists(p[:-len(".stub.cu")] + ".pch")):
                continue
            if side and os.path.exists(p[:-len(_PCH_NAMES_EXT)]):
                continue
            os.unlink(p)
        except OSError:
            pass


def pch_enabled(args: List[str], shim: bool = False) -> bool:
    """A CUDA parse a PCH can serve: cuda language, no caller PCH, kill switch unset. Without
    ``shim``, a toolkit-backed parse (not shim's ``-nocudainc``). With it, a shim-mode parse with
    no include-path environment variable set, because blindness is judged for ``-I``
    directories alone: a ``shim`` caller passes the shim's arguments plus ``-I`` directories
    and ``-D`` defines, and nothing else that searches for headers."""
    if os.environ.get("LINEINFO_SPLIT_NO_PCH"):
        return False
    args = list(args)
    try:
        if args[args.index("-x") + 1] != "cuda":
            return False
    except (ValueError, IndexError):
        return False
    if "-include-pch" in args:
        return False
    if shim:
        return "-nocudainc" in args and not parse_inputs.cache_bypassed()
    return "-nocudainc" not in args


def _pch_identity(args: List[str], options: int) -> str:
    """PCH name: digest of args, option bits, the unsaved stub the build hands clang, libclang
    binary and toolkit entry header (clang re-validates headers at load; this only keeps
    toolchains apart). The stub names apart a PCH an older build parsed from the stub on disk,
    which every unit with a preamble then needs on disk too (:data:`_PCH_STUB_TEXT`). The PCH of
    arguments with no user include directory is also named by the scanner code that writes its
    sidecar (:func:`_scanner_code`), so a PCH and its sidecar are one build product of that code."""
    import hashlib
    h = hashlib.sha256()
    for a in args:
        h.update(a.encode("utf-8", "surrogateescape") + b"\0")
    h.update(b"opts=%d\0" % (int(options) & _PCH_OPTION_MASK))
    h.update(b"unsaved stub=%s\0" % hashlib.sha256(_PCH_STUB_TEXT).hexdigest().encode())
    try:
        lib = cindex.conf.lib._name
        st = os.stat(lib)
        h.update(f"{lib}\0{st.st_size}\0{st.st_mtime_ns}\0".encode())
    except Exception:
        h.update(b"lib?\0")
    from rsi_core import toolkit
    if toolkit.EPOCH is not None:       # a toolkit epoch names its build too (unset keys are unchanged)
        h.update(f"toolkit={toolkit.build_id()}\0".encode())
    cfg = cuda_parse_config()
    if cfg is not None:
        for f in (os.path.join(cfg.cuda_path, "include", "cuda_runtime.h"),
                  os.path.join(cfg.resource_dir, "include",
                               "__clang_cuda_runtime_wrapper.h")):
            try:
                st = os.stat(f)
                h.update(f"{f}\0{st.st_size}\0{st.st_mtime_ns}\0".encode())
            except OSError:
                h.update(b"?\0")
    if not _strip_user_dirs(args)[1]:
        code = _scanner_code()
        h.update(b"scanner=%s\0" % (code.sha.encode() if code is not None else b"?"))
    return h.hexdigest()[:32]


_PCH_NAMES_EXT = ".names"   # <key>.pch.names: the names its preamble's lookups spell (pch_lean)


def _scanner_scope(path: str) -> bool:
    """The modules whose code makes a sidecar: this one (which gathers the files and names) and
    pch_lean (which scans them). Nothing else computes it, so an edit elsewhere keeps it.
    rsi_core.identity asks this of every loaded module each time a new one has loaded, so it
    resolves a path only when its file name is one of theirs: three realpath calls a module cost a
    person's lane worker 136 ms on its first build."""
    names, real = _scanner_files()
    return os.path.basename(path) in names and os.path.realpath(path) in real


@lru_cache(maxsize=1)
def _scanner_files() -> Tuple[frozenset, frozenset]:
    """(the file names, the real paths) of the modules :func:`_scanner_scope` keeps."""
    from . import pch_lean
    files = (__file__, pch_lean.__file__)
    real = frozenset(os.path.realpath(f) for f in files)
    return frozenset(os.path.basename(f) for f in (*files, *real)), real


def _scanner_code():
    """The identity of the code that makes sidecars (:func:`_scanner_scope`, rsi_core.identity),
    or None when it cannot be known: then no sidecar is written and no lean PCH serves."""
    from rsi_core import identity
    from . import pch_lean
    code = identity.code(entry=False, scope=_scanner_scope)
    # both of the scanner's modules, or unknown: a scope that kept neither (their files moved, as a
    # hot update repoints its release link) would name the interpreter alone, a key another release
    # makes too
    return code if code is not None and {__name__, pch_lean.__name__} <= set(code.modules) else None


#: what clang's driver includes or looks up by name with no file spelling it: the CUDA runtime
#: wrapper (-include) and glibc's predefines (-fsystem-include-if-exists on Linux)
_DRIVER_SPELLINGS = ("__clang_cuda_runtime_wrapper.h", "stdc-predef.h")


def _preamble_sidecar(tu, args: List[str]) -> dict:
    """:func:`pch_lean.scan` of every file the stub unit ``tu`` read, with the names its
    arguments and the driver look up. An inclusion no file spells and no argument names (one
    the driver added that :data:`_DRIVER_SPELLINGS` does not list) makes it opaque."""
    from . import pch_lean
    given = [path for option, path in _search_path_args(args) if option == "-include"]
    absolute = {os.path.realpath(p) for p in given if os.path.isabs(p)}
    spellings = [p for p in given if not os.path.isabs(p)] + list(_DRIVER_SPELLINGS)
    files = set()
    for inc in tu.get_includes():
        name = inc.include.name
        files.add(name)
        if inc.source is not None:
            files.add(inc.source.name)
        elif not (os.path.realpath(name) in absolute
                  or any(name == s or name.endswith("/" + s) for s in spellings)):
            return {"schema": pch_lean.SCHEMA, "first": [], "dotdot": [],
                    "opaque": f"an implicit include no argument names: {name}"}
    return pch_lean.scan(files, spellings, opaque=(
        "the arguments may enable trigraphs" if pch_lean.trigraphs_possible(args) else None))


def _write_sidecar(d: str, key: str, final: str, data: dict) -> None:
    # a build product beside its PCH: 0600 like the PCH directory's other temps, no fsync
    _rio.atomic_write_json(final + _PCH_NAMES_EXT, data, sort_keys=True, fsync=False,
                           create_mode=0o600)


#: What a PCH build hands clang as its stub (an unsaved file), so the PCH carries its main file and
#: no unit that loads it ever looks for the stub on disk. A unit with a precompiled preamble loads
#: the toolkit PCH unchecked and reads the PCH's input files only when it first needs their source
#: entries, which can be after its parse. An input file gone by then sends clang into an endless
#: recursion (SourceManager::associateFileChunkWithMacroArgExp), the SIGSEGV that
#: split_collect._MacroFiles._check died of while each prune (:func:`_pch_prune`) removed stubs.
_PCH_STUB_TEXT = b""


def _pch_build(key: str, d: str, args: List[str], options: int, replace: bool = False
               ) -> Optional[str]:
    """Precompile the toolkit include into ``<d>/<key>.pch`` atomically; None on any error: a PCH
    is a speed-up, never a place to hide a broken toolchain. _PCH_LOCK orders this process's builds
    only, so another process may publish the key first. Its PCH then stays, because replacing it
    would change the file under the units that loaded it, unless ``replace``: a rebuild of a PCH
    clang refused, which must not settle for whatever another build published meanwhile (that may
    be refused too, and a second refusal retires the key for the process).

    clang reads the stub ``<d>/<key>.stub.cu`` from :data:`_PCH_STUB_TEXT`, never from disk, so the
    PCH depends on no file a prune removes. The empty stub is still written beside it, because a
    unit's inclusion listing names it as the toolkit headers' includer, and a reader of that
    listing may open the files it names. The dependency record skips it (:func:`_is_pch_stub`).

    A build of arguments with no user include directory (lean arguments, :func:`_strip_user_dirs`)
    also writes the names its preamble's lookups spell beside the PCH (:func:`_preamble_sidecar`),
    once it has published the PCH, so a build that finds the key taken leaves that PCH's sidecar
    alone. A PCH found before its sidecar reads as opaque (:func:`_blind_dirs`) and serves no unit
    with user directories for that moment. Only such a PCH serves those units, so only it needs
    one."""
    final = os.path.join(d, key + ".pch")
    stub = os.path.join(d, key + ".stub.cu")
    try:
        index = cindex.Index.create()
        tu = index.parse(stub, args=list(args), unsaved_files=[(stub, _PCH_STUB_TEXT)],
                         options=int(options) & _PCH_OPTION_MASK)
        if any(diag.severity >= cindex.Diagnostic.Error for diag in tu.diagnostics):
            return None
        # clang writes the PCH by name (through a temp-stream file of its own), so the published
        # file has clang's bits; a derived build product, so no fsync
        built = getattr(_BUILT_HERE, "paths", None)
        try:
            with _rio.atomic_path(final, fsync=False, create_mode=0o600,
                                  overwrite=replace) as tmp:
                tu.save(tmp)
        except FileExistsError:
            if built is not None:
                built.add(final)          # this call paid the parse, though another published first
            return final                  # another process's build of this key, and its sidecar
        if built is not None:
            built.add(final)
        # only a PCH named by the scanner code now running gets that code's sidecar
        if not _strip_user_dirs(args)[1] and _scanner_code() is not None \
                and _pch_identity(args, options) == key:
            _write_sidecar(d, key, final, _preamble_sidecar(tu, args))
        if not os.path.isfile(stub):
            _rio.atomic_write_bytes(stub, _PCH_STUB_TEXT, fsync=False, create_mode=0o600)
        return final
    except Exception:
        return None


def toolkit_pch(args: List[str], options: int = 0,
                rebuild: bool = False) -> Optional[str]:
    """The PCH for ``args``, built on first use and shared on disk; ``rebuild`` discards the
    current file. None when disabled, unwritable or unbuildable. Where the PCH of ``args``
    without their user include directories is the same PCH, that one (:func:`_preamble_pch`)."""
    if not pch_enabled(args):
        return None
    return _preamble_pch(args, options, rebuild)


def shim_pch(args: List[str], options: int = 0, rebuild: bool = False) -> Optional[str]:
    """:func:`toolkit_pch` for a shim-mode parse (``pch_enabled(args, shim=True)``), but only
    the lean PCH, and otherwise None, so the unit parses with no PCH as its callers always did.
    A PCH of the full arguments would be built for every private copy that holds a name the
    preamble spells (debug/, bits/), and it goes stale when such a directory later gains a
    header the preamble probes for, which clang does not notice."""
    if not pch_enabled(args, shim=True):
        return None
    return _preamble_pch(args, options, rebuild, lean_only=True)


#: options whose value is the next argument, which is never itself an option to strip
_ARG_TAKES_VALUE = frozenset((
    "-x", "-resource-dir", "-include", "-isystem", "-iquote", "-idirafter", "-D", "-U",
    "-include-pch", "-Xclang", "-o", "-MF", "-target"))


def _base_include_dirs(args: List[str]) -> frozenset:
    """The ``-I`` directories the parse mode itself adds (cuda: the toolkit's cccl and compat
    stub directories; shim: the shim's stub headers), which a lean PCH keeps."""
    out = set()
    try:
        if "-nocudainc" in args:
            from . import cuda_shim           # local: cuda_shim imports this module
            out.add(os.path.join(cuda_shim._shim_dir(), "include"))
        else:
            cfg = cuda_parse_config()
            if cfg is not None:
                out.update(p for o, p in _search_path_args(
                    _toolkit_compat_args(cfg.cuda_path, cfg.resource_dir, _named_set(args))) if o == "-I")
    except Exception:  # noqa: BLE001 — then every -I counts as the user's, and the lean
        pass           # PCH serves only where each is blind, which stays exact
    return frozenset(out)


def _strip_user_dirs(args: List[str]) -> Tuple[List[str], List[str]]:
    """``(lean, stripped)``: ``args`` without the ``-I`` directories the parse mode does not add
    (both ``-I dir`` and ``-Idir``), and those directories in order."""
    base = _base_include_dirs(args)
    lean: List[str] = []
    stripped: List[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-I" and i + 1 < len(args):
            if args[i + 1] in base:
                lean += [a, args[i + 1]]
            else:
                stripped.append(args[i + 1])
            i += 2
            continue
        if a.startswith("-I") and len(a) > 2:
            if a[2:] in base:
                lean.append(a)
            else:
                stripped.append(a[2:])
            i += 1
            continue
        lean.append(a)
        if a in _ARG_TAKES_VALUE and i + 1 < len(args):
            lean.append(args[i + 1])
            i += 1
        i += 1
    return lean, stripped


def _pch_built_args(pch: Optional[str], args: List[str], options) -> List[str]:
    """The arguments ``pch`` was built with: the lean arguments when it is their PCH (its name is
    their key), else ``args``. Its facts and version are taken with them, as a unit with more
    include directories loads the same file."""
    lean = _strip_user_dirs(list(args))[0]
    if pch is not None and os.path.basename(pch) == _pch_identity(lean, options) + ".pch":
        return lean
    return list(args)


def _lean_pch(d: str, lean: List[str], options: int, stripped: List[str]) -> Optional[str]:
    """The PCH of ``lean`` when it is the one the full arguments would build: its sidecar lists
    the names its preamble's lookups spell, and no ``stripped`` directory holds any of them
    (:func:`pch_lean.blind`). A missing or unreadable sidecar is opaque."""
    if _scanner_code() is None:
        return None
    path = _keyed_pch(d, lean, options, False)
    return path if path is not None and _blind_dirs(path, stripped) else None


def _blind_dirs(path: str, stripped: List[str]) -> bool:
    """Whether no ``stripped`` directory holds a name the sidecar of the lean PCH at ``path`` lists
    (:func:`pch_lean.blind`). A missing or unreadable sidecar is opaque."""
    import json
    from . import pch_lean
    try:
        with open(path + _PCH_NAMES_EXT) as f:
            data = json.load(f)
        if data["schema"] != pch_lean.SCHEMA or data["opaque"] is not None:
            return False
        first = frozenset(str(n).casefold() for n in data["first"])
        dotdot = tuple(str(n) for n in data["dotdot"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return all(pch_lean.blind(s, first, dotdot) for s in stripped)


#: public PCHs (:func:`_public_pch`) a warm template built in the install's own cache before any
#: process forked from it (:func:`warm_public_pch`), by key. A person's process keeps its cache in
#: the person's storage, so each built its own copy on its first parse (0.6 s and 11 MB on sm_120a);
#: it reads these instead, which the front adds to each person's read jail
#: (serve/zygote.py:_personal_public_files). The owner's forks read them too, so the owner's first
#: build after the key changed does not build one inside the request.
_HELD_PUBLIC: dict = {}
#: the subdirectory of the process-wide PCH directory that only warm_public_pch builds in
_HELD_SUBDIR = "held"
#: the fewest PCHs that subdirectory keeps, whatever smaller LINEINFO_SPLIT_PCH_KEEP says for the process-wide one: a
#: personal template holds one for each arch a guest may build for (serve/guest_build.py GUEST_ARCHES, six) and the
#: box's own, so a smaller keep dropped the ones it had just held
_HELD_KEEP = 8
#: the files those PCHs' parses read outside the toolkit, for the read jail (:func:`held_public_files`)
_HELD_FILES: list = []


def _public_args(arch: int) -> Optional[List[str]]:
    """The arguments of the public PCH of a split parse for ``arch`` (:func:`cuda_clang_args` with no
    include directory or define), or None where no such PCH would serve: PCHs are off, the arguments
    are not public (:func:`_public_pch`), or the scanner's code is unknown, so no sidecar could say
    which parses it serves."""
    args = cuda_clang_args(arch)
    if not pch_enabled(args) or not _public_pch(args) or _scanner_code() is None:
        return None
    return args


def warm_public_pch(arch: int) -> List[str]:
    """Build or find the public PCH of a split parse for ``arch`` (:func:`_public_args`, with the
    detailed processing record) in the process-wide directory, and hold it for the processes forked
    from this one -> :func:`held_public_files`, or [] when there is none. Never raises."""
    try:
        args = _public_args(arch)
        if args is None:
            return []
        d = _pch_dir(public=True)
        if d is None:
            return []
        # a directory only warm templates build in: the process-wide one's prune keeps the 8 most
        # recently used, and a person's process cannot mark the held file used, so any CLI run or
        # owner build that made 8 newer ones dropped it
        d = os.path.join(d, _HELD_SUBDIR)
        os.makedirs(d, mode=0o700, exist_ok=True)
        # one template at a time, as the owner's and the personal one of an install build the same key
        # here: _pch_build publishes the PCH before its sidecar, so a second build that found it
        # published in between would hold nothing (_blind_dirs). The lock ends with its holder's process.
        lock = os.open(os.path.join(d, ".lock"), os.O_CREAT | os.O_WRONLY | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = _keyed_pch(d, args, _PCH_OPTION_MASK, False, keep=max(_HELD_KEEP, _pch_keep()))
            held = path is not None and _blind_dirs(path, [])
        finally:
            os.close(lock)
        if not held:
            return []
        cfg = cuda_parse_config()
    except Exception:  # noqa: BLE001 — each parse then builds its own, as before
        return []
    key = os.path.basename(path)[:-len(".pch")]
    _HELD_PUBLIC[key] = path
    # the compat stubs' private directory and the sm_32 declarations header (_toolkit_compat_args),
    # which a person's process would otherwise make again in its own temp directory, under another
    # name that keys another PCH
    toolkit = os.path.realpath(cfg.cuda_path) + os.sep if cfg is not None else None
    extra = [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-I", "-include")
             and not (toolkit and os.path.realpath(args[i + 1]).startswith(toolkit))]
    for f in (path, path + _PCH_NAMES_EXT, os.path.join(d, key + ".stub.cu"), *extra):
        if f not in _HELD_FILES:
            _HELD_FILES.append(f)
    return held_public_files()


def held_public_files() -> List[str]:
    """The files the parses through a held PCH (:func:`warm_public_pch`) read outside the toolkit: each
    PCH, its sidecar and stub, and the compat directory and header its arguments name."""
    return list(_HELD_FILES)


def _held_pch(lean: List[str], options: int, stripped: List[str]) -> Optional[str]:
    """The held public PCH of ``lean`` (:func:`warm_public_pch`) where it serves ``stripped``, else
    None."""
    if not _HELD_PUBLIC:
        return None
    path = _HELD_PUBLIC.get(_pch_identity(lean, options))
    if path is None or not os.path.isfile(path):
        return None
    return path if _blind_dirs(path, stripped) else None


#: The release's own PCH set (release_pch.py): for each arch the release serves, the public PCH of a
#: split parse (:func:`_public_args`) with its sidecar and stub, and the compat files its arguments
#: name, at fixed paths in the one directory LINEINFO_SPLIT_RELEASE_PCH names. Any process whose
#: arguments name those compat files finds the PCH there by its key, forked or started anew, where a
#: held PCH (warm_public_pch) reaches only the forks of the template that holds it: a new person's
#: starting install, a child of their serve, built one per kernel in each kernel's own directory.
#: Only the release's build writes there (build_release_pch).
_SET_COMPAT = "compat"
_SET_STUB = os.path.join(_SET_COMPAT, "texture_fetch_functions.h")
#: the set this process builds or checks (build_release_pch, check_release_pch), which it names in its
#: arguments as the set's readers will, whatever its mount
_SET_NAMED_HERE: list = []
#: the set's PCHs clang refused in this process, which keeps its own from then on (_preamble_pch)
_SET_REFUSED: set = set()


def _read_only(path: str) -> bool:
    """Whether ``path`` lies on a mount this process cannot write: the kernel's answer, which no
    owner or mode of the file changes."""
    try:
        return bool(os.statvfs(path).f_flag & os.ST_RDONLY)
    except OSError:
        return False


def _release_set() -> Optional[str]:
    """The real path of the release's PCH set where this process may read it, else None: the process
    then keeps its own compat files and PCHs, as with no set.

    One person must never be able to put code into another person's builds, and where a box gives
    no namespace view every person's serve runs as the Unix user that owns the release, so no file's
    owner or mode can show that no person wrote it. So the set counts only on a mount this process
    cannot write, which is what the release is inside a person's view of the filesystem
    (serve/person_view.py), where no other person's serve can write it either. Where it is writable
    (a box whose AppArmor refuses the view, a developer's serve, the owner's commands, and the
    personal warm parent, which forks people's serves before they enter their views) the set goes
    unused. So the process that reads the set asks this at each use, and no answer outlives a fork.
    Whether it serves a given arch is :func:`_release_set_for`'s to say."""
    if _SET_NAMED_HERE:
        return _SET_NAMED_HERE[0]
    d = _configured_set()
    if d is None or not _read_only(d) or _set_file(d, _SET_STUB) is None:
        return None
    return d


def _configured_set() -> Optional[str]:
    """The real path of the set LINEINFO_SPLIT_RELEASE_PCH names, unchecked, or None."""
    named = os.environ.get("LINEINFO_SPLIT_RELEASE_PCH")
    return os.path.realpath(named) if named and os.path.isabs(named) else None


def _set_file(d: str, name: str) -> Optional[str]:
    """The file ``name`` of the set ``d`` (:func:`_release_set`), by its real path, where that is a
    file inside ``d`` on a mount this process cannot write (or in the set it builds or checks) and
    this process can open it, else None. Neither a stat nor statvfs asks Landlock: a person's read
    jail binds the set it found at the serve's start, and a path that now resolves into another
    release's set (``current`` moved under a running serve) passes both and still fails clang's open,
    which would end every parse in a fatal error instead of in the process's own files."""
    path = os.path.realpath(os.path.join(d, name))
    if not path.startswith(d + os.sep) or not os.path.isfile(path):
        return None
    if not (_SET_NAMED_HERE == [d] or _read_only(path)):
        return None
    return path if _readable(path) else None


def _set_entry(d: str, key: str) -> Optional[str]:
    """The set ``d``'s PCH of ``key`` where a reader can use it: the PCH and its sidecar are files of
    the set it can open (:func:`_set_file`), clang has not refused the PCH in this process, and the
    sidecar is not opaque (:func:`_blind_dirs` of no directory), else None. Every reader, the build's
    own answer and the release check ask this one question."""
    path = _set_file(d, key + ".pch")
    if path is None or path in _SET_REFUSED or _set_file(d, key + ".pch" + _PCH_NAMES_EXT) is None:
        return None
    return path if _blind_dirs(path, []) else None


def _release_set_for(arch: int) -> Optional[str]:
    """The release set where it serves the public arguments of ``arch`` in this process
    (:func:`_release_set`, then every compat file and the PCH of their key, :func:`_set_entry`), else
    None: the process then composes its arguments exactly as with no set, so the PCH its warm template
    holds still matches them (:func:`warm_public_pch`). A set with compat files but no usable PCH for
    these arguments (another arch, another toolchain or code, an entry a build left unfinished) would
    otherwise move every argument list onto compat paths no PCH is keyed on, and each person would
    build one of their own again. Asked at each use, as :func:`_release_set` is: a few opens and one
    key, never kept across a fork."""
    if _SET_NAMED_HERE:
        return _SET_NAMED_HERE[0]
    d = _release_set()
    cfg = cuda_parse_config()
    if d is None or cfg is None or parse_inputs.cache_bypassed(nvcc=True) or _scanner_code() is None:
        return None
    if not all(_set_file(d, name) for name in _set_compat_names(cfg)):
        return None
    args = _cuda_base_args(arch, cfg) + _toolkit_compat_args(cfg.cuda_path, cfg.resource_dir, d)
    if not pch_enabled(args):
        return None
    return d if _set_entry(d, _pch_identity(args, _PCH_OPTION_MASK)) else None


def _named_set(args: List[str]) -> Optional[str]:
    """The release set whose compat directory ``args`` name (:func:`_release_set_for` chose it when
    they were composed), else None. They name it by a search path (``-I``, the texture stub) or a
    forced include in it (the sm_32 header): a toolkit that still ships texture_fetch_functions.h
    names it by the forced include alone, and a set not recognised then would make
    :func:`_base_include_dirs` write this process's private compat files."""
    d = _SET_NAMED_HERE[0] if _SET_NAMED_HERE else _configured_set()
    if d is None:
        return None
    compat = os.path.join(d, _SET_COMPAT)
    return d if any((o == "-I" and p == compat) or (o == "-include" and os.path.dirname(p) == compat)
                    for o, p in _search_path_args(args)) else None


def _release_pch(lean: List[str], options: int, stripped: List[str]) -> Optional[str]:
    """The release set's PCH of ``lean`` (:func:`_set_entry`) where it serves ``stripped``, else None.
    The set holds public PCHs alone (:func:`_public_pch`), so a kernel's own define, forced include,
    overlay or search-path variable never reaches one, and neither does a user directory that holds a
    name its preamble looks up (:func:`_blind_dirs`), as for a held PCH."""
    d = _release_set()
    if d is None or _SET_NAMED_HERE or not _public_pch(lean):
        return None
    path = _set_entry(d, _pch_identity(lean, options))
    return path if path is not None and _blind_dirs(path, stripped) else None


def _set_compat_names(cfg: "CudaParseConfig") -> List[str]:
    """The names in the set of the compat files a process reading the set names in its arguments
    (:func:`_toolkit_compat_args`). Cheap enough for every composition of arguments: the sm_32
    header's name is cached by its inputs' paths (:func:`_sm32_header_name`), as the private
    header's is, where its text takes a regex search per declaration (about 140 ms)."""
    names = [_SET_STUB]
    sm32 = os.path.join(cfg.cuda_path, "include", "sm_32_intrinsics.h")
    name = _sm32_header_name(sm32, cfg.resource_dir) if os.path.exists(sm32) else ""
    return names + [os.path.join(_SET_COMPAT, name)] if name else names


def _set_compat_files(cfg: "CudaParseConfig") -> dict:
    """{name in the set: text} of :func:`_set_compat_names`, which the set's build writes."""
    sm32 = os.path.join(cfg.cuda_path, "include", "sm_32_intrinsics.h")
    return {name: _COMPAT_STUB_TEXT if name == _SET_STUB else _sm32_header_text(sm32, cfg.resource_dir)
            for name in _set_compat_names(cfg)}


def build_release_pch(d: str, arch: int) -> Optional[str]:
    """Build into ``d`` the release's PCH set for ``arch`` (release_pch.py): the compat files, then
    the public PCH of a split parse whose arguments name them, with its sidecar and stub -> the PCH's
    path, or None when there is none a reader could use (:func:`_set_entry`). The arguments, and so
    the key, name ``d``, so it runs at the set's final path, before any serve reads it; nothing else
    ever writes there. Each file lands whole under its final name, and a PCH counts for a reader only
    with its sidecar (:func:`_set_entry`), so a build cut short leaves no entry half-usable, and a
    set whose PCH never came leaves readers' arguments as with no set (:func:`_release_set_for`)."""
    cfg = cuda_parse_config()
    if cfg is None:
        return None
    d = os.path.realpath(d)
    os.makedirs(os.path.join(d, _SET_COMPAT), exist_ok=True)
    for name, text in _set_compat_files(cfg).items():
        if not os.path.isfile(os.path.join(d, name)):
            _rio.atomic_write_text(os.path.join(d, name), text, fsync=False)
    _SET_NAMED_HERE[:] = [d]
    try:
        args = _public_args(arch)
        if args is None:
            return None
        key = _pch_identity(args, _PCH_OPTION_MASK)
        path = os.path.join(d, key + ".pch")
        if not os.path.isfile(path + _PCH_NAMES_EXT):
            # never _keyed_pch: its prune keeps 8, and a release may serve more arches. A PCH with no
            # sidecar is one a build cut short left, which no reader uses: it is built again over it
            _pch_build(key, d, args, _PCH_OPTION_MASK, replace=os.path.isfile(path))
        return _set_entry(d, key)
    finally:
        _SET_NAMED_HERE.clear()


def check_release_pch(d: str, arch: int) -> str:
    """Whether the set ``d`` serves ``arch`` to a reader in this process's environment, by the
    readers' own predicate (:func:`_set_entry` of the key their arguments give) but for the read-only
    mount, which only a person's view gives and the caller reports apart: "match"; "entry unusable"
    when the PCH of that key is there but its sidecar is missing, unreadable or opaque, or the PCH
    cannot be opened; "key mismatch" when there is no PCH of that key (built for another toolchain,
    environment or code, or not for this arch); "set missing" when the set or a compat file is not
    there or cannot be opened; "no public PCH" where none would serve (no CUDA parse, PCHs off). It
    builds and changes nothing: the key is computed only once every compat file its arguments name is
    in the set, so no private compat file is made. Its one possible write is the code-identity digest
    memo (rsi_core.identity), which release_pch.py --check turns off."""
    cfg = cuda_parse_config()
    if cfg is None:
        return "no public PCH"
    d = os.path.realpath(d)
    _SET_NAMED_HERE[:] = [d]
    try:
        if not all(_set_file(d, name) for name in _set_compat_names(cfg)):
            return "set missing"
        args = _public_args(arch)
        if args is None:
            return "no public PCH"
        key = _pch_identity(args, _PCH_OPTION_MASK)
        if _set_entry(d, key):
            return "match"
        return "entry unusable" if os.path.isfile(os.path.join(d, key + ".pch")) else "key mismatch"
    finally:
        _SET_NAMED_HERE.clear()


#: ``paths``: during one of this thread's _preamble_pch lookups, the PCHs its _pch_build parsed, so the
#: lookup tells the one it returns built from found, even where it built another and rejected it
_BUILT_HERE = threading.local()


def _preamble_pch(args: List[str], options: int, rebuild: bool,
                  lean_only: bool = False) -> Optional[str]:
    """The lean PCH where it serves ``args``, else the PCH of ``args`` themselves, or None for
    ``lean_only``. ``rebuild`` builds again the one this would return. The release set's PCH comes
    first where it serves, and one clang refused (``rebuild``) leaves this process its own.

    The lookup is an op's rollup row ``pch:<source>@<key>``: where the PCH came from (``release``,
    the release set; ``held``, a warm template's; ``disk``, found on disk; ``built``, built here) and
    the first 8 characters of its key. A lookup that returns no PCH, other than a ``lean_only`` one,
    is the row ``pch:none``. So a build's STAGE lines say, release by release, whether its PCH's key
    moved or the PCH went missing. Its ``:cpu`` row (rsi_core.spans.add_cpu) says whether a
    slow lookup computed or waited."""
    t0, cpu0, _BUILT_HERE.paths = time.monotonic(), _spans.cpu_now(), set()
    try:
        path, source = _find_preamble_pch(args, options, rebuild, lean_only)
        built = _BUILT_HERE.paths
    finally:
        _BUILT_HERE.paths = None
    ms = (time.monotonic() - t0) * 1000
    row = None
    if path is not None:
        if source == "disk" and path in built:
            source = "built"
        row = f"pch:{source}@{os.path.basename(path)[:8]}"
    elif not lean_only:
        row = "pch:none"                # the unit parses with no PCH: none was found or could be built
    if row:
        _spans.add(row, ms)
        _spans.add_cpu(row, cpu0, ms)
    return path


def _find_preamble_pch(args: List[str], options: int, rebuild: bool,
                       lean_only: bool) -> Tuple[Optional[str], str]:
    """:func:`_preamble_pch`'s PCH, and ``release``, ``held`` or ``disk`` for where it came from."""
    args = list(args)
    lean, stripped = _strip_user_dirs(args)
    released = _release_pch(lean, options, stripped)
    if released is not None and not rebuild:
        return released, "release"
    if released is not None:
        # clang refused it, and nothing rebuilds there: this process's own PCH is the rebuild
        _SET_REFUSED.add(released)
        rebuild = False
    d = _pch_dir()
    if d is None:
        return None, "disk"
    held = _held_pch(lean, options, stripped)
    if held is not None and rebuild:
        # clang refused it: this process builds its own from now on
        _HELD_PUBLIC.pop(_pch_identity(lean, options), None)
    elif held is not None:
        return held, "held"
    # The toolkit PCH holds nothing of any kernel's, so a serve owner keeps it in the process-wide
    # directory too, built once for every kernel; a PCH of a user's own directories stays in the
    # owner's directory, which the kernel's delete erases.
    shared = (_pch_dir(public=True) if serve_mode.owned_memos() and _public_pch(lean) else None) or d
    if stripped:
        path = _lean_pch(shared, lean, options, stripped)
        if path is not None and rebuild:
            _keyed_pch(shared, lean, options, True)
            # the new build's preamble may spell other names: it is judged by its own sidecar
            path, rebuild = _lean_pch(shared, lean, options, stripped), False
        if path is not None or lean_only:
            return path, "disk"
        return _keyed_pch(d, args, options, rebuild), "disk"
    return _keyed_pch(shared, args, options, rebuild), "disk"


_GPU_ARCH_RE = re.compile(r"--cuda-gpu-arch=sm_(\d+)\Z")
_ARCH_DEFINE_RE = re.compile(r"-D__CUDA_ARCH__=(\d+)\Z")


def _public_pch(lean: List[str]) -> bool:
    """Whether the PCH of ``lean`` (arguments with no user include directory) holds nothing a user
    chose: ``lean`` is exactly what :func:`cuda_clang_args` passes for the arch it names with no
    include directory and no define, and no search-path variable adds directories the arguments
    do not show (``parse_inputs.INCLUDE_PATH_ENV`` and ``NVCC_FLAGS_ENV``). Any other token, such as
    a kernel's define, a forced include, an overlay or a response file, keeps the PCH in the
    kernel's directory."""
    if parse_inputs.cache_bypassed(nvcc=True):
        return False
    for i, token in enumerate(lean):
        named = _GPU_ARCH_RE.match(token)
        if named:
            # the __CUDA_ARCH__ that gpu_arch_args adds when it stands in a lower arch
            stand_in = _ARCH_DEFINE_RE.match(lean[i + 1]) if i + 1 < len(lean) else None
            arch = int(stand_in.group(1)) if stand_in else int(named.group(1)) * 10
            break
    else:
        return False
    try:
        return lean == cuda_clang_args(arch)
    except Exception:  # noqa: BLE001 — unknown toolkit state: the PCH stays the owner's
        return False


def _keyed_pch(d: str, args: List[str], options: int, rebuild: bool, keep: Optional[int] = None) -> Optional[str]:
    """The PCH keyed on exactly ``args``, built on first use; a build prunes ``d`` to ``keep`` (:func:`_pch_prune`)."""
    key = _pch_identity(args, options)
    memo = serve_mode.memo(("clang.pch", d), _PCH_MEMO)
    with _PCH_LOCK:
        if rebuild:
            if memo is not None:
                memo.pop(key, None)
            for name in (key + ".pch", key + ".pch" + _PCH_NAMES_EXT):
                try:
                    os.unlink(os.path.join(d, name))
                except OSError:
                    pass
        elif memo is not None and key in memo:
            kept = memo[key]
            if kept is None:
                return None             # known bad / unbuildable
            if os.path.isfile(kept):
                _pch_touch(kept)        # a hot PCH must survive pruning
                return kept
            memo.pop(key, None)
        path = os.path.join(d, key + ".pch")
        if os.path.isfile(path):
            _pch_touch(path)
        else:
            path = _pch_build(key, d, args, options, replace=rebuild)
            if path is not None:
                _pch_prune(d, keep)
        if memo is not None:
            memo[key] = path
        return path


def _pch_mark_bad(pch: str) -> None:
    """Retire this process's actual PCH, which may use the lean argument key."""
    memo = serve_mode.memo(("clang.pch", os.path.dirname(pch)), _PCH_MEMO)
    with _PCH_LOCK:
        if memo is not None:
            memo[os.path.basename(pch)[:-len(".pch")]] = None


def pch_clear() -> None:
    with _PCH_LOCK:
        _PCH_MEMO.clear()


def _index_parse(index: "cindex.Index", path: str, args: List[str],
                 unsaved_files, options, shim: bool = False):
    """``index.parse`` with the toolkit PCH when one applies; a PCH clang refuses is rebuilt
    once, then retired (a retired lean PCH leaves the next parse the full arguments' PCH). A
    unit of :func:`get_local_index` also carries the PCH's facts (:func:`tu_pch_facts`).
    ``shim``: a shim-mode parse takes the shim's lean PCH (:func:`shim_pch`); without it, none."""
    get = shim_pch if shim else toolkit_pch
    pch = get(args, options)
    tu = loaded = None
    if pch is not None:
        for attempt in range(2):
            # before the parse opens the file: its facts must come from this same version
            loaded = _pch_version_or_none(pch, _pch_built_args(pch, args, options), options)
            try:
                tu = index.parse(path, args=list(args) + ["-include-pch", pch],
                                 unsaved_files=unsaved_files, options=options)
                break
            except cindex.TranslationUnitLoadError:
                refused = pch
                pch = get(args, options, rebuild=True) if attempt == 0 else None
                if pch is None:
                    _pch_mark_bad(refused)
                    break
    if tu is None:
        pch = None
        tu = index.parse(path, args=args, unsaved_files=unsaved_files,
                         options=options)
    if index_is_local(index):
        tu._lis_local = True
        tu._lis_pch = pch
        _refresh_pch_facts(tu, args, options, loaded)
    return tu


def _pch_version_or_none(pch: Optional[str], args: List[str], options) -> Optional[tuple]:
    try:
        return None if pch is None else _pch_version(pch, args, options)
    except OSError:
        return None


def _refresh_pch_facts(tu, args: List[str], options, loaded: Optional[tuple]) -> None:
    """Read the facts of the PCH a local unit loads, again after a reparse (it reloads the file,
    which another build may have replaced). ``loaded`` is the PCH's version from just before the
    parse or reparse: a build that replaces the file in between would hand this unit another
    PCH's facts, so the unit is left unread (None: the file could not be read then)."""
    pch = getattr(tu, "_lis_pch", None)
    tu._lis_pch_facts, tu._lis_pch_unread = None, False
    if pch is not None:
        try:
            if loaded is None:
                raise OSError(f"{pch} could not be read before the parse")
            tu._lis_pch_facts = pch_facts(pch, _pch_built_args(pch, args, options), options,
                                          loaded=loaded)
        except Exception:  # noqa: BLE001 — the split then parses with the full index
            tu._lis_pch_unread = True


# Preamble reuse needs fresh dependencies and search names and sole ownership of the TU.
_PARSE_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_PARSE_CACHE_LOCK = __import__("threading").Lock()
# Registered TU cursor memos are dropped before the ownership gate; other holders still block reparse.
_TU_CACHE_ATTRS: set = set()


def register_tu_cache_attr(name: str) -> None:
    with _PARSE_CACHE_LOCK:
        _TU_CACHE_ATTRS.add(name)


# the include listing and the realpath memo hold names only, but a reparse changes them
_TU_CACHE_ATTRS.update(("_lis_includes", "_lis_realpaths", "_lis_listed_as_full",
                        "_lis_local_start"))


def drop_tu_caches(tu) -> None:
    for a in tuple(_TU_CACHE_ATTRS):
        try:
            delattr(tu, a)
        except AttributeError:
            pass


def cached_tus() -> list:
    """A snapshot of the cached translation units, taken under the lock."""
    with _PARSE_CACHE_LOCK:
        return [e["tu"] for e in _PARSE_CACHE.values() if e.get("tu")]
#: CXTranslationUnit_CreatePreambleOnFirstParse — not named by every binding
_PARSE_PREAMBLE_FIRST = getattr(
    cindex.TranslationUnit, "PARSE_CREATE_PREAMBLE_ON_FIRST_PARSE", 0x100)


def _parse_cache_max() -> int:
    """How many translation units to keep for reuse (default 1)."""
    try:
        return max(0, int(os.environ.get("KSCOPE_PARSE_CACHE", "1")))
    except ValueError:
        return 0


class _RefProbe:
    """Stands in for a cached TU to measure the refcount an unshared entry shows, read through
    the same expression shape as :func:`_tu_is_unshared`."""
    __slots__ = ()


_REF_PROBE_ENTRY = {"tu": _RefProbe()}
#: getrefcount() of a TU held by its cache entry and by nothing else.
_TU_UNSHARED_REFS = sys.getrefcount(_REF_PROBE_ENTRY["tu"])


def _calibrate_unshared_refs() -> int:
    """Positive control: one extra holder (a retained cursor) must read above the unshared
    count, or the gate is made unsatisfiable."""
    # Free-threaded interpreters promise no exact refcount, and an undercount would admit a
    # reparse under a live cursor.
    if not getattr(sys, "_is_gil_enabled", lambda: True)():
        return -1
    held = _REF_PROBE_ENTRY["tu"]                  # stands in for a cursor
    ok = sys.getrefcount(_REF_PROBE_ENTRY["tu"]) > _TU_UNSHARED_REFS
    del held
    return _TU_UNSHARED_REFS if ok else -1


_TU_UNSHARED_REFS = _calibrate_unshared_refs()


def _tu_is_unshared(entry: dict) -> bool:
    """Admit reparse only when the cache owns the TU outright; any doubt parses fresh."""
    if sys.getrefcount(entry["tu"]) <= _TU_UNSHARED_REFS:
        return True
    gc.collect()
    return sys.getrefcount(entry["tu"]) <= _TU_UNSHARED_REFS


class _IncludeNameError(ValueError):
    """An inclusion whose file name could not be read, raised where the name is used. The
    listing keeps only the message: an exception it kept would hold the traceback of its
    frames, and they the listing and the translation unit, in a cycle only a gc pass frees
    (which the reparse gate reads as the unit still being shared)."""


def tu_includes(tu) -> List[Tuple[object, object]]:
    """``(included file name, including file name or None)`` for every inclusion of ``tu``, in
    ``get_includes`` order, listed once per translation unit (a registered TU memo, so a reparse
    drops it). Each listing walks every inclusion event with a Python callback, and the first one
    after a reparse also loads the preamble's source entries, so the deps record, the project file
    list and the include graph share this one. A name that could not be read is held as the
    exception it raised, for the caller to meet where it reads that name."""
    return [(name, src) for name, src, _off in tu_includes_at(tu)]


def tu_includes_at(tu) -> List[Tuple[object, object, Optional[int]]]:
    """:func:`tu_includes` with the byte offset of each inclusion in its including file (where the
    directive names the file), or None when it could not be read. It also notes where the main
    file's own entry fell among them (``_lis_local_start``): in a unit with a precompiled
    preamble, the inclusions the preamble made come before it and the rest after it."""
    got = getattr(tu, "_lis_includes", None)
    if got is not None:
        return got
    out: List[Tuple[object, object, Optional[int]]] = []
    starts: list = []
    raised: list = []
    main = os.path.realpath(tu.spelling)

    def visit(fobj, stack, depth, _data):
        # ctypes reports what a callback raises as unraisable and goes on, so an interrupt
        # would leave a listing short of an inclusion: carry it out instead
        if raised:
            return
        try:
            note(fobj, stack, depth)
        except BaseException as e:  # noqa: BLE001
            raised.append(e)

    def note(fobj, stack, depth):
        if depth == 0:
            # a file nothing includes: the main file, or one the arguments include (-include)
            try:
                if os.path.realpath(cindex.File(fobj).name) == main:
                    starts.append(len(out))
            except Exception:  # noqa: BLE001
                pass
            return
        try:
            name = cindex.File(fobj).name
        except Exception as e:  # noqa: BLE001 — kept for the caller
            name = _IncludeNameError(f"{type(e).__name__}: {e}")
        loc = stack[0]
        try:
            src = loc.file
            src = src.name if src is not None else None
        except Exception as e:  # noqa: BLE001
            src = _IncludeNameError(f"{type(e).__name__}: {e}")
        try:
            off = int(loc.offset)
        except Exception:  # noqa: BLE001
            off = None
        out.append((name, src, off))

    cindex.conf.lib.clang_getInclusions(
        tu, cindex.callbacks["translation_unit_includes"](visit), out)
    if raised:
        e = raised.pop()
        try:
            raise e
        finally:
            del e                        # no cycle through this frame keeps the unit alive
    try:
        tu._lis_includes = out
        tu._lis_local_start = starts[0] if len(starts) == 1 else None
    except Exception:
        pass
    return out


def tu_list_as_full(tu, main_abs: str, stop: int, after: List[Tuple[int, object, list]]) -> None:
    """Make ``tu``'s inclusion listing the one both kinds of unit share when a precompiled
    preamble ends at byte ``stop`` of the main file ``main_abs`` (0: no preamble, and the
    listings already agree). It is libclang's listing of a full unit, which holds the preamble's
    inclusions (the main file's before ``stop`` and their own) first and last first, as it reads
    them from the preamble's loaded source entries, then the later ones. libclang also cuts the
    outermost level off every inclusion stack, which for a preamble entry is the preamble's own
    inclusion but for a later one is the main file's directive, so it leaves out each inclusion
    the main file makes after its preamble. ``after`` gives those back, as ``(offset, included
    file name, inner)`` of each of the main file's inclusion directives at or after ``stop``, in
    order: each comes right before the inclusions its file makes, which ``inner`` names as
    ``(including file name, included file name)`` of each directive the preprocessor read before
    the main file's next (a header entered twice can include other files each time, so a file
    alone cannot tell whose an inclusion is). A directive that an include guard
    skipped is listed too, as a unit cannot tell it from one that entered its file. A local unit
    (:func:`get_local_index`) has no preamble, so its preamble inclusions are turned last first
    and its own inclusions after the preamble give way to ``after`` too. The parse cache's deps
    record read the listing before."""
    if stop <= 0 or getattr(tu, "_lis_listed_as_full", False):
        return
    real = tu_realpaths(tu)

    def rp(name):
        name = tu_include_name(name)
        if name is None:
            return None
        got = real.get(name)
        if got is None:
            got = real[name] = os.path.realpath(name)
        return got

    def from_main(event) -> bool:
        try:
            return rp(event[1]) == main_abs
        except Exception:
            return False

    events = tu_includes_at(tu)
    if tu_is_local(tu):
        pre: list = []
        post: list = []
        in_pre = True
        for event in events:
            if from_main(event):
                in_pre = event[2] is not None and event[2] < stop
                if not in_pre:
                    continue
            (pre if in_pre else post).append(event)
        pre.reverse()
    else:
        start = getattr(tu, "_lis_local_start", None)
        if start is None:
            return                           # no telling where the preamble's entries end
        pre = events[:start]
        post = [e for e in events[start:] if not (from_main(e) and e[2] is not None
                                                  and e[2] >= stop)]
    # each later inclusion comes after its includer's own entry: the next one a directive's run
    # names, or failing that one of a directive's subtree until an inclusion from a file outside
    # it starts the next directive's
    def pairs(inner) -> list:
        got = []
        for src, name in inner:
            try:
                got.append((rp(src), rp(name)))
            except Exception:
                continue
        return got

    listed: list = []
    todo = [(off, name, pairs(inner)) for off, name, inner in after]
    run: list = []
    subtree: set = set()
    main_name = tu.spelling

    def start_next() -> None:
        nonlocal run, subtree
        off, name, run = todo.pop(0)
        listed.append((name, main_name, off))
        try:
            subtree = {rp(name)}
        except Exception:
            subtree = set()

    for event in post:
        if from_main(event):                 # one of the preamble's, in a unit without one
            listed.append(event)
            run = []
            try:
                subtree = {rp(event[0])}
            except Exception:
                subtree = set()
            continue
        try:
            src = rp(event[1])
        except Exception:
            src = None
        try:
            key = (src, rp(event[0]))
        except Exception:
            key = None
        if key is not None and key not in run:
            ahead = next((j for j, d in enumerate(todo) if key in d[2]), None)
            for _ in range(ahead + 1 if ahead is not None else 0):
                start_next()
        if key is not None and key in run:
            del run[:run.index(key) + 1]
        else:
            while src not in subtree and todo:
                start_next()
        listed.append(event)
        try:
            subtree.add(rp(event[0]))
        except Exception:
            pass
    listed += [(name, main_name, off) for off, name, _inner in todo]
    tu._lis_includes = pre + listed
    tu._lis_listed_as_full = True


def tu_include_name(name):
    """A name from :func:`tu_includes`, raising the error it was listed with (a new one each
    time, so that no traceback stays reachable from the listing)."""
    if isinstance(name, _IncludeNameError):
        raise _IncludeNameError(*name.args)
    return name


def tu_realpaths(tu) -> dict:
    """``{file name: os.path.realpath(name)}`` for one translation unit's build, a registered TU
    memo (a reparse drops it). The deps record fills it and the tree split's walk reads it, so a
    build resolves each header name once."""
    memo = getattr(tu, "_lis_realpaths", None)
    if memo is None:
        memo = {}
        try:
            tu._lis_realpaths = memo
        except Exception:
            pass
    return memo


def _is_pch_stub(path: str) -> bool:
    """Is ``path`` a PCH's stub, ``<key>.stub.cu`` beside its ``<key>.pch``? A unit's inclusion
    listing names it, but the PCH carries its text (:data:`_PCH_STUB_TEXT`), so no unit reads it,
    and its absence says nothing about the unit."""
    return path.endswith(".stub.cu") and os.path.isfile(path[:-len(".stub.cu")] + ".pch")


def _parse_deps(tu) -> Optional[List[Tuple[str, str]]]:
    """(path, sha256) of every non-system file the TU read, or None (then it is not cached). A
    PCH's stub is left out (:func:`_is_pch_stub`): a stub another process removed made every
    unit through that PCH uncacheable, in every process, until the PCH itself went."""
    import hashlib
    from .parse_inputs import SKIP_PREFIXES
    out: List[Tuple[str, str]] = []
    seen = set()
    raw_seen = set()          # one realpath per distinct spelling, not per event
    real = tu_realpaths(tu)
    try:
        for raw, _src in tu_includes(tu):
            raw = tu_include_name(raw)
            if raw in raw_seen:
                continue
            raw_seen.add(raw)
            p = real.get(raw)
            if p is None:
                p = real[raw] = os.path.realpath(raw)
            if p in seen or p.startswith(SKIP_PREFIXES):
                continue
            seen.add(p)
            if _is_pch_stub(p):
                continue
            with open(p, "rb") as f:
                out.append((p, hashlib.sha256(f.read()).hexdigest()))
    except (OSError, ValueError, UnicodeError):
        return None
    return out


def _parse_deps_fresh(deps) -> bool:
    import hashlib
    for p, sha in deps:
        try:
            with open(p, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != sha:
                    return False
        except OSError:
            return False
    return True


def _search_path_args(args):
    for i, arg in enumerate(args):
        if arg in ("-I", "-isystem", "-include") and i + 1 < len(args):
            yield arg, args[i + 1]
        elif arg.startswith("-I") and len(arg) > 2:
            yield "-I", arg[2:]


def _include_dirs(args: List[str]) -> List[str]:
    """The ``-I``/``-isystem`` dirs in ``args`` that can change."""
    from .parse_inputs import SKIP_PREFIXES
    return [path for option, path in _search_path_args(args)
            if option != "-include" and not os.path.realpath(path).startswith(
                SKIP_PREFIXES)]


# The scratch a build and its run write into the artifact directory, which is also the source's,
# each under a token the serve mints at run time: serve/phase_a_runs.py's verdict per build token
# (secrets.token_urlsafe(12), 16 characters) and held record per run id (rn_ and 24 hex digits),
# serve/early_run.py's result and snapshot per build token, serve/run_h5.py's runs/<run id>.h5,
# and the temporary files their atomic writes rename into place (rsi_core.io.is_temp_name, plus
# the 8 characters from mkstemp's alphabet that older writers used), and serve/patches.py's cubin of
# each inline SASS patch, <kernel>.p<patch id>.cubin, or <kernel>.p<patch id>.shard.cubin for a shard
# patch (patches.SHARD_CUBIN_SUFFIX), whose <kernel> takes items/family.py's kernel-name characters,
# dots included. Only names of exactly these shapes are left out; any other shape costs a fresh parse.
# No include names a temp file or a cubin.
_TOK = r"[A-Za-z0-9_-]{16}"
_RUN = r"rn_[0-9a-f]{24}"
_TMP = r"[a-z0-9_]{8}"
_SCRATCH_RE = re.compile(
    rf"(?:\.phase_a_(?:verdict\.{_TOK}|run\.{_RUN})\.json(?:\.{_TMP}\.tmp)?"
    rf"|\.early_run\.(?:{_TOK}\.json|{_TMP})|\.early\.(?:{_TOK}\.cubin|{_TMP})"
    rf"|{_RUN}\.h5|\.run\.{_TMP}\.tmp|[A-Za-z0-9_.-]+\.p[1-9][0-9]*(?:\.shard)?\.cubin)\Z")


def _serve_name(name: str) -> bool:
    """Is ``name`` one the serve writes beside a kernel's source at every build, which no include
    search finds: the kernel's derivative store (``product_cache.DIRNAME``), its build memo's
    dependency records (``product_cache.DEPS_DIR``, whose folder the names fingerprint walks, leaving
    out only the plain files :func:`_memo_files` names), a compile's or a trace's own scratch directory
    (``nvtools.SCRATCH_PREFIXES`` and mkdtemp's 8 characters), which nvcc fills while the parse runs
    beside it, or what a proof build writes beside it (``beside_source.NAME_RE``: its link, whose
    target moves from tree to tree during every build, is skipped, and where it points is never
    recorded). Each name comes
    from its writer's own constant. Keying the cache on the read set's absent places (rsi_core.identity)
    instead would retire this list."""
    return _serve_name_re().fullmatch(name) is not None


@lru_cache(maxsize=None)
def _serve_name_re():
    # imported on first use, as before: a process that builds has loaded nvtools already
    from .beside_source import NAME_RE as beside_source_names
    from .nvtools import SCRATCH_PREFIXES
    from .product_cache import DEPS_DIR, DIRNAME
    scratch = "|".join(re.escape(p) for p in SCRATCH_PREFIXES)
    return re.compile(rf"{re.escape(DIRNAME)}|{re.escape(DEPS_DIR)}|(?:{scratch}){_TMP}|{beside_source_names.pattern}")


# What the build memo writes in its folder beside a single-file source: a scan record per sources
# fingerprint, so one per edited version (serve/buildmemo.py, <32 hex digits>.json, the newest 128
# kept), and, in its code_identity.DIRNAME folder, a code map per module set (<sha256>.json, the newest
# 32 kept) and the stamp rsi_core.identity.sweep makes there at the first map (_swept, a private name
# of identity's, which the fingerprint test's real writer holds to this). Hex names of any length
# match, as test_the_scratch_a_build_writes_beside_the_source_keeps_the_entry names them. The names
# fingerprint walks both folders and leaves out only plain files of these names in them, so a header a
# preamble probes there with __has_include, or a #pragma once alias in it, still counts.
_MEMO_RECORDS_RE = re.compile(r"[0-9a-f]+\.json\Z")
_MEMO_MAPS_RE = re.compile(r"(?:[0-9a-f]+\.json|_swept)\Z")


def _memo_files(name: str, parent: Optional[re.Pattern]) -> Optional[re.Pattern]:
    """The pattern of the names the build memo gives its own files in the folder the walk reached by
    ``name``, below a folder whose pattern is ``parent``: the scan records' in the memo's folder
    (``product_cache.DEPS_DIR``), the code maps' in its ``code_identity.DIRNAME``, and None anywhere
    else. Judged by the entry name and not by the real path, so a link named like the memo's folder
    keeps such files out wherever it points, as the skip by name did before the reported case. Where the walk also
    reaches that folder by a route that names it as neither, which gives it None, it walks the folder
    again, and there they count."""
    from .product_cache import DEPS_DIR
    if name == DEPS_DIR:
        return _MEMO_RECORDS_RE
    if parent is not _MEMO_RECORDS_RE:
        return None
    from .code_identity import DIRNAME    # imported only once a memo's subfolder is walked
    return _MEMO_MAPS_RE if name == DIRNAME else None


def _names_fingerprint(dirs, budget: int = 2048) -> Optional[tuple]:
    """Fingerprint include-search names and link targets (content hashes miss a newly
    shadowing header), or None when unreadable or over budget. The scratch files a phase-A
    build writes beside the source under a token the serve mints (:data:`_SCRATCH_RE`) are left
    out, or each build's new verdict file would make the next one parse afresh; a unit that
    read such a file is never kept (:func:`_reads_scratch`). So are the directories and links the
    serve adds beside the source at every build (:func:`_serve_name`), which would make every parse
    start afresh; a unit that read a file by a path through one of those names is never kept either.
    The build memo's folder is the one such name the walk enters, leaving out only the plain files
    :func:`_memo_files` names in it and in its code maps' folder."""
    from .product_cache import DEPS_DIR
    names = set()
    seen = set()
    # each folder with the pattern of the memo's own files in it, an include root's by its real path's
    # names; a folder reached both as the memo's and as another is walked as each, so the memo's
    # route never hides a name the other counts
    stack = [(r, _memo_files(os.path.basename(r), _memo_files(os.path.basename(os.path.dirname(r)), None)))
             for r in map(os.path.realpath, dirs)]
    while stack:
        d, own = stack.pop()
        if (d, own) in seen or not os.path.isdir(d):
            continue
        seen.add((d, own))
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=True):
                        if _serve_name(e.name) and e.name != DEPS_DIR:
                            continue
                        real = os.path.realpath(e.path)
                        if e.is_symlink():
                            # where a directory link points: retargeted, it changes which
                            # header a path through it names
                            names.add(e.path + "\0" + os.readlink(e.path) + "\0" + real)
                        stack.append((real, _memo_files(e.name, own)))
                        continue
                    if (_SCRATCH_RE.match(e.name) or _rio.is_temp_name(e.name) or _serve_name(e.name)
                            or (own is not None and not e.is_symlink() and own.match(e.name))):
                        continue
                    names.add(e.path)
                    if e.is_symlink():
                        # and where the whole chain lands: a link through a name the fingerprint
                        # leaves out can be retargeted or replaced under it, and a dangling
                        # link's target can appear
                        try:
                            st = os.stat(e.path)
                            target = "%s\0%d:%d" % (os.path.realpath(e.path), st.st_dev, st.st_ino)
                        except OSError:
                            target = "dangling"
                        names.add(e.path + "\0" + os.readlink(e.path) + "\0" + target)
                    if len(names) > budget:
                        return None
        except OSError:
            return None
    return tuple(sorted(names))


def _reads_scratch(tu) -> bool:
    """The unit read a file, by the name its inclusion resolved to or by its real path, that the
    names fingerprint leaves out (a scratch file, or one by a path through a name of
    :func:`_serve_name` other than a PCH's own stub, which no include search finds, in a kernel's
    ``.products/clang-pch``), so it is not kept for reuse."""
    try:
        real = tu_realpaths(tu)
        for raw, _src in tu_includes(tu):
            raw = tu_include_name(raw)
            for name in (raw, real.get(raw) or os.path.realpath(raw)):
                if (_SCRATCH_RE.match(os.path.basename(name))
                        or _rio.is_temp_name(os.path.basename(name))) or (
                        any(map(_serve_name, name.split(os.sep))) and not _is_pch_stub(name)):
                    return True
    except (OSError, ValueError, UnicodeError):
        return True
    return False


def _wants_stand_in(tu) -> bool:
    """This parse hit a missing header we would stand in for; the cached args lack the
    stand-in ``-I``, so take the full path."""
    try:
        for diag in tu.diagnostics:
            if diag.severity < cindex.Diagnostic.Error:
                continue
            m = _MISSING_INCLUDE_RE.match(diag.spelling)
            if m and _standable_header_name(m.group(1)):
                return True
    except Exception:
        return True
    return False


def _reparse(tu, unsaved_files, options) -> int:
    """``tu.reparse`` keeping clang_reparseTranslationUnit's return code."""
    arr = 0
    if unsaved_files:
        arr = (cindex._CXUnsavedFile * len(unsaved_files))()
        for i, (name, contents) in enumerate(unsaved_files):
            if hasattr(contents, "read"):
                contents = contents.read()
            contents = cindex.b(contents)
            arr[i].name = cindex.b(os.fspath(name))
            arr[i].contents = contents
            arr[i].length = len(contents)
    return int(cindex.conf.lib.clang_reparseTranslationUnit(
        tu, len(unsaved_files or ()), arr, options))


def tu_store(tu) -> Optional[dict]:
    """A dict that lives as long as ``tu``'s parse-cache entry, across its reparses, for facts a
    later build of the same file and arguments may reuse. Every reparse of the entry changes the
    main file's bytes only: an edited dependency, a new shadowing header or another argument list
    parses afresh into a new entry with an empty store. It holds plain data, never a clang
    handle, or the reparse gate would read the unit as shared. None for a unit parsed some other
    way."""
    return getattr(tu, "_lis_store", None)


def _cache_key(path: str, args: List[str], options, local: bool) -> tuple:
    return (os.path.realpath(path), tuple(args), int(options), bool(local))


def cached_store(path: str, args: List[str], options, local: bool = False) -> Optional[dict]:
    """The store of the cached unit that :func:`parse_cached` with these arguments would reparse,
    or None: read before the parse, so a caller can see what the previous build recorded.
    ``local``: of a unit of :func:`get_local_index`."""
    key = _cache_key(path, args, options, local)
    with _PARSE_CACHE_LOCK:
        entry = _PARSE_CACHE.get(key)
        return entry.get("store") if entry is not None else None


def _set_lex_key(tu, args) -> None:
    """Mark ``tu`` with the parse arguments its lexer options come from, so memos of what clang's
    raw lexer makes of some bytes (``lex_key``) can be shared across the translation units of one
    argument list. Raw lexing reads only the bytes and the language options."""
    try:
        tu._lis_lex_key = tuple(args)
    except Exception:
        pass


def lex_key(tu):
    """The key :func:`_set_lex_key` gave ``tu``, or None (a TU parsed some other way)."""
    return getattr(tu, "_lis_lex_key", None)


def parse_cached(index, path: str, args: List[str], unsaved_files, options
                 ) -> Tuple["cindex.TranslationUnit", List[str]]:
    """:func:`parse_with_missing_header_stand_ins` reusing a precompiled preamble across edits
    of one file; same return shape and TU content. A unit of :func:`get_local_index` is cached
    apart and reparsed without a preamble (the toolkit PCH still spares it the toolkit)."""
    if _parse_cache_max() <= 0 or parse_inputs.cache_bypassed():
        return parse_with_missing_header_stand_ins(
            index, path, args, unsaved_files, options)
    local = index_is_local(index)
    key = _cache_key(path, args, options, local)
    want = options if local else options | cindex.TranslationUnit.PARSE_PRECOMPILED_PREAMBLE
    first = want if local else want | _PARSE_PREAMBLE_FIRST
    with _spans.span("parse:names"):
        names = _names_fingerprint(_include_dirs(args)
                                   + [os.path.dirname(os.path.realpath(path))])
    # how many names the walk counted, -1 past its budget or for a folder it could not read: a slower
    # parse:names then says on the release's STAGE lines whether its folders grew
    from . import stages
    stages.note_first(parse_names=-1 if names is None else len(names))
    if names is None:
        return parse_with_missing_header_stand_ins(
            index, path, args, unsaved_files, options)
    with _PARSE_CACHE_LOCK:
        entry = _PARSE_CACHE.pop(key, None)
        if entry is not None:
            # Drop TU-attached caches before the gate: their cursors would go stale and pin
            # the refcount (a live prep holding them still makes the gate refuse).
            drop_tu_caches(entry["tu"])
        # _tu_is_unshared first, always: reparsing under a live cursor is a use-after-free.
        if (entry is not None and entry["names"] == names
                and _tu_is_unshared(entry)
                and _parse_deps_fresh(entry["deps"])):
            try:
                # the PCH's version before the reparse reloads it (_refresh_pch_facts)
                held = getattr(entry["tu"], "_lis_pch", None)
                loaded = (_pch_version_or_none(held, _pch_built_args(held, args, want), want)
                          if local else None)
                # a failed reparse leaves the popped entry out of the cache
                with _spans.span("parse:reparse"):
                    reparsed = _reparse(entry["tu"], unsaved_files, want) == 0
                if reparsed and not _wants_stand_in(entry["tu"]):
                    with _spans.span("parse:deps"):
                        deps = _parse_deps(entry["tu"])
                    if deps is not None and not _reads_scratch(entry["tu"]):
                        entry["deps"] = deps
                        _PARSE_CACHE[key] = entry      # re-insert: MRU last
                        _set_lex_key(entry["tu"], args)
                        entry["tu"]._lis_store = entry.setdefault("store", {})
                        if local:
                            _refresh_pch_facts(entry["tu"], args, want, loaded)
                        entry["tu"]._lis_full_preamble = True
                        return entry["tu"], []
            except Exception:
                pass                                   # fall through: fresh
        # its :cpu row beside the wall says whether a first build's slow parse computed or waited
        with _spans.span("parse:fresh", cpu=True):
            tu, stand_ins = parse_with_missing_header_stand_ins(
                index, path, args, unsaved_files, first)
        _set_lex_key(tu, args)
        # a full unit parsed here has a precompiled preamble (tu_full_preamble)
        tu._lis_full_preamble = True
        if not stand_ins:
            with _spans.span("parse:deps"):
                deps = _parse_deps(tu)
            if deps is not None and not _reads_scratch(tu):
                _PARSE_CACHE[key] = {"tu": tu, "deps": deps, "names": names, "store": {}}
                tu._lis_store = _PARSE_CACHE[key]["store"]
                while len(_PARSE_CACHE) > _parse_cache_max():
                    _PARSE_CACHE.popitem(last=False)
        return tu, stand_ins


def parse_cache_clear() -> None:
    with _PARSE_CACHE_LOCK:
        _PARSE_CACHE.clear()


def parse_cache_forget(path: str, *, local_only: bool = False) -> None:
    """Drop the cached units for main file ``path``; with ``local_only``, only those of
    :func:`get_local_index` (its builds now take the full index, so they would only hold a cache
    slot)."""
    real = os.path.realpath(path)
    with _PARSE_CACHE_LOCK:
        for key in [k for k in _PARSE_CACHE if k[0] == real and (k[3] or not local_only)]:
            del _PARSE_CACHE[key]


def _fast_visitor(tu, out: list, advance: int):
    box: list = []

    def visit(child, _parent, _client):
        try:
            if not any(child.data):
                box.append(RuntimeError(
                    "libclang handed the child visitor a null cursor"))
                return 0              # break; the caller raises
            child._tu = tu
            out.append(child)
            return advance
        except BaseException as e:    # noqa: BLE001 — must not be unraisable
            box.append(e)
            return 0
    return visit, box


def _fast_visit(cursor, out: list, advance: int) -> list:
    tu = getattr(cursor, "_tu", None)   # a raw null cursor has no _tu (#3)
    visit, box = _fast_visitor(tu, out, advance)
    cindex.conf.lib.clang_visitChildren(
        cursor, cindex.callbacks["cursor_visit"](visit), None)
    if box:
        raise box[0]
    return out


def visit_function_definitions(tu, accept):
    """Visit FUNCTION_DECL definitions in pre-order, stopping at the first one
    accepted by ``accept(cursor, parent)``. A function definition can appear in
    a namespace or linkage block, or as a friend inside a class, including an
    unnamed class in a typedef. Skip function bodies and template patterns."""
    function = cindex.CursorKind.FUNCTION_DECL.value
    K = cindex.CursorKind
    scopes = frozenset(k.value for k in (
        K.NAMESPACE, K.LINKAGE_SPEC, K.UNEXPOSED_DECL, K.STRUCT_DECL, K.CLASS_DECL,
        K.UNION_DECL, K.CLASS_TEMPLATE, K.CLASS_TEMPLATE_PARTIAL_SPECIALIZATION, K.FRIEND_DECL,
        K.TYPEDEF_DECL))
    found: list = []

    def visit(child, _parent, _client):
        try:
            k = child._kind_id
            if k == function:
                if child.is_definition():
                    child._tu = tu
                    if accept(child, _parent):
                        found.append(child)
                        return 0                # break
                return 1                        # continue past its body
            return 2 if k in scopes else 1      # recurse, or continue
        except BaseException as e:  # noqa: BLE001 — raised below, never unraisable
            found.append(e)
            return 0
    cindex.conf.lib.clang_visitChildren(tu.cursor, cindex.callbacks["cursor_visit"](visit), None)
    if found and isinstance(found[0], BaseException):
        raise found[0]
    return found[0] if found else None


def fast_children(cursor) -> list:
    """Direct children in ``Cursor.get_children`` order."""
    return _fast_visit(cursor, [], 1)


def fast_walk_preorder(cursor) -> list:
    """``cursor`` and every descendant in ``Cursor.walk_preorder`` order."""
    return _fast_visit(cursor, [cursor], 2)


def _standable_header_name(name: str) -> bool:
    if not name or os.path.isabs(name):
        return False
    parts = name.replace(os.sep, "/").split("/")
    if any(seg in ("", ".", "..") for seg in parts[:-1]):
        return False
    return parts[-1] not in ("", ".", "..")


def missing_header_note(stand_ins: List[str]) -> str:
    return (f"{len(stand_ins)} missing header(s) replaced by empty stand-ins so the "
            f"parse could continue: {', '.join(stand_ins)} (their symbols are unknown "
            "to the parse; statements that use them are tracked verbatim)")


def loaded_clang_version() -> str:
    """Version string of the loaded libclang (e.g. 'Ubuntu clang version 21.1.2')."""
    from clang.cindex import _CXString, conf  # after configure(); private but stable
    fn = conf.lib.clang_getClangVersion
    fn.restype = _CXString
    s = fn()                                  # _CXString.__del__ disposes it
    out = conf.lib.clang_getCString(s)
    return out.decode() if isinstance(out, bytes) else str(out)


@dataclass(frozen=True)
class CudaParseConfig:
    """The validated (libclang, resource dir, cuda path) triple for cuda mode."""
    libclang: str
    resource_dir: str
    cuda_path: str


@lru_cache(maxsize=1)
def _cuda_probe() -> Tuple[Optional[CudaParseConfig], str]:
    """(config, reason if unavailable) for cuda parse mode, resolved once."""
    lib = configure()
    ver = _lib_major_version(lib)
    if ver is None:
        return None, (f"pinned libclang ({lib}) has no identifiable major version "
                      "(e.g. the pip wheel); cuda parse mode needs a system libclang-N "
                      "with matching /usr/lib/llvm-N/lib/clang/N resource headers "
                      "(set LINEINFO_SPLIT_LIBCLANG to select one)")
    rd = _resource_dir_for(ver, lib)
    if rd is None:
        return None, (f"no clang resource dir matching libclang major version {ver} "
                      f"(looked for /usr/lib/llvm-{ver}/lib/clang/{ver} with "
                      "include/__clang_cuda_runtime_wrapper.h; "
                      "set LINEINFO_SPLIT_RESOURCE_DIR to override)")
    cp = _find_cuda_path()
    if cp is None:
        return None, ("no CUDA toolkit found (looked for /usr/local/cuda*/include/"
                      "cuda_runtime.h; set LINEINFO_SPLIT_CUDA_PATH to override)")
    # The loaded library must really be major `ver`: a resource-header mismatch breaks -x cuda.
    get_index()  # force the library to load
    try:
        version_str = loaded_clang_version()
    except Exception as ex:  # pragma: no cover - defensive
        return None, f"could not query clang version from {lib}: {ex}"
    if not re.search(rf"clang version {ver}\.", version_str):
        return None, (f"loaded libclang reports '{version_str}' which does not match "
                      f"major version {ver} inferred from its path ({lib}); refusing "
                      "cuda parse mode (resource headers must match the .so version)")
    return CudaParseConfig(libclang=lib, resource_dir=rd, cuda_path=cp), ""


def cuda_parse_config() -> Optional[CudaParseConfig]:
    return _cuda_probe()[0]


def resolve_parse_mode(mode: str = "auto") -> str:
    """'auto' / 'cuda' / 'shim' -> 'cuda' or 'shim'."""
    if mode not in _PARSE_MODES:
        raise ValueError(f"parse_mode must be one of {_PARSE_MODES}, got {mode!r}")
    if mode == "auto":
        env = os.environ.get("LINEINFO_SPLIT_PARSE_MODE", "auto")
        if env not in _PARSE_MODES:
            raise RuntimeError(
                f"LINEINFO_SPLIT_PARSE_MODE={env!r} invalid; use one of {_PARSE_MODES}")
        mode = env
    if mode == "shim":
        return "shim"
    cfg, reason = _cuda_probe()
    if cfg is not None:
        return "cuda"
    if mode == "cuda":
        raise RuntimeError(f"cuda parse mode unavailable: {reason}")
    return "shim"


# Archs probed for clang support (numeric __CUDA_ARCH__ / 10); the requested arch is probed too.
_GPU_PROBE_CANDIDATES = (75, 80, 86, 87, 89, 90, 100, 101, 103, 120, 121)


class _GpuArchProbeError(RuntimeError):
    """libclang could not parse an arch probe at all, which says nothing about the arch."""


@lru_cache(maxsize=None)
def _clang_accepts_gpu_arch(sm: int) -> bool:
    configure()
    idx = cindex.Index.create()
    args = ["-x", "cuda", "--cuda-device-only", f"--cuda-gpu-arch=sm_{sm}",
            "-nocudainc", "-nocudalib", "-Wno-unknown-cuda-version",
            "-Wno-everything"]
    try:
        tu = idx.parse("lis_gpu_probe.cu", args=args,
                       unsaved_files=[("lis_gpu_probe.cu", "int lis_probe;\n")])
    except Exception as exc:
        # Raised, not returned as False, because lru_cache keeps no exception, so the next call
        # probes again (a failure is never stored).
        raise _GpuArchProbeError(f"libclang could not parse the sm_{sm} probe: {exc}") from exc
    return not any("unsupported CUDA gpu architecture" in d.spelling
                   for d in tu.diagnostics)


def _probe_accepts(sm: int) -> bool:
    """Whether libclang accepts ``sm``. A probe that failed counts as no for this call only."""
    try:
        return _clang_accepts_gpu_arch(sm)
    except _GpuArchProbeError:
        return False


def gpu_arch_args(arch: int) -> List[str]:
    """``--cuda-gpu-arch`` for ``arch`` (890 -> sm_89), or the nearest lower arch this libclang
    knows plus ``-D__CUDA_ARCH__=<requested>`` (then only __CUDA_ARCH_FEAT_* reflect the
    substitute). Raises when no lower arch is accepted."""
    sm = arch // 10
    if _probe_accepts(sm):
        return [f"--cuda-gpu-arch=sm_{sm}"]
    lower = sorted({c for c in _GPU_PROBE_CANDIDATES if c < sm}, reverse=True)
    for c in lower:
        if _probe_accepts(c):
            return [f"--cuda-gpu-arch=sm_{c}", f"-D__CUDA_ARCH__={arch}"]
    raise RuntimeError(f"libclang accepts no CUDA gpu arch at or below sm_{sm}")


_DEFINE_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def validate_define(d: str) -> str:
    """Floor-check one internal define (``"NAME"`` or ``"NAME=VALUE"``)."""
    if not isinstance(d, str) or not d:
        raise ValueError(f"define must be a non-empty string, got {d!r}")
    if any(c.isspace() for c in d):
        raise ValueError(f"define contains whitespace, cannot be one token: {d!r}")
    if "," in d:
        # nvcc splits a -D value on commas; clang keeps one replacement text
        raise ValueError(f"define contains a comma, which nvcc and clang read "
                         f"differently: {d!r}")
    name, eq, value = d.partition("=")
    if not _DEFINE_NAME_RE.match(name):
        raise ValueError(f"bad define name {name!r} in {d!r}")
    # The value reaches nvcc -D, and nvcc reshells its internal steps, so it must be one safe argv
    # token with no shell metacharacter. This is the same check the public ``defines`` sugar
    # applies, shared so the two layers cannot diverge: a stored or internal token is re-checked
    # here, not trusted as "a string".
    if eq and value:
        err = _defines_value_error(value, f"define {d!r}")
        if err is not None:
            raise ValueError(err)
    return d


def defines_to_flags(defines: Optional[List[str]]) -> List[str]:
    """``["X=2", "Y"] -> ["-DX=2", "-DY"]``, each floor-checked."""
    return ["-D" + validate_define(d) for d in (defines or [])]


# Public define sugar admits one safe -D token per entry, shared by parse and nvcc.
_DEFINES_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
#: an identifier value (``__`` names are allowed as values, only names are reserved-checked)
_DEFINES_VALUE_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_DEFINES_INT_RE = re.compile(r"[+-]?[0-9]+[uUlL]{0,3}\Z")
_DEFINES_FLOAT_RE = re.compile(
    r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?[fF]?\Z")
#: characters a value never contains (whitespace re-tokenizes; the rest exceed a literal, and '$'
#: and the backtick are the shell's own substitution characters, which nvcc's reshelled steps act on)
_DEFINES_FORBIDDEN = frozenset(" \t\n\r\f\v\"'#\\(),$`")
_DEFINES_KEYWORDS = frozenset({
    "int", "float", "double", "char", "void", "bool", "short", "long",
    "signed", "unsigned", "restrict", "if", "else", "for", "while", "do", "switch",
    "case", "default", "break", "continue", "return", "goto", "struct",
    "class", "union", "enum", "template", "typename", "const", "constexpr",
    "consteval", "constinit", "static", "extern", "register", "volatile",
    "mutable", "inline", "virtual", "explicit", "friend", "operator",
    "public", "private", "protected", "auto", "namespace", "using", "new",
    "delete", "this", "true", "false", "nullptr", "sizeof", "typedef",
    "typeid", "decltype", "noexcept", "static_assert", "thread_local",
    "throw", "try", "catch", "wchar_t", "char8_t", "char16_t", "char32_t",
    "alignas", "alignof", "asm", "dynamic_cast", "static_cast", "const_cast",
    "reinterpret_cast", "concept", "requires", "co_await", "co_return",
    "co_yield", "export", "and", "or", "not", "xor", "bitand", "bitor",
    "compl", "and_eq", "or_eq", "xor_eq", "not_eq",
})
#: the most defines one request, and one build from every layer together, takes (docs/PLAN_DEFINES.md)
DEFINES_MAX_ENTRIES = 64
_DEFINES_MAX_VALUE_LEN = 64


def _defines_reserved_reason(name: str) -> Optional[str]:
    """Why ``name`` may not be a user define name, or None."""
    if name.startswith("__"):
        return "names starting '__' are reserved to the implementation"
    if len(name) >= 2 and name[0] == "_" and name[1].isupper():
        return ("names starting '_' + an uppercase letter are reserved to "
                "the implementation")
    if name == "__CUDA_ARCH__":
        return "'__CUDA_ARCH__' is set by the compiler and may not be redefined"
    if name.startswith("CUDA"):
        return "the 'CUDA' prefix is the CUDA toolkit namespace"
    if name.startswith("NV"):
        return "the 'NV' prefix is the NVIDIA toolkit namespace"
    if name in _DEFINES_KEYWORDS:
        return "it is a C/C++ keyword"
    return None


def _defines_value_error(value: str, label: str) -> Optional[str]:
    """Why a string define VALUE is not one safe argv token, or None. Shared by the public
    ``defines`` sugar and :func:`validate_define`, so the two layers apply the same rule: a value
    reaching nvcc ``-D`` must carry no shell metacharacter, because nvcc reshells its own steps."""
    if len(value) > _DEFINES_MAX_VALUE_LEN:
        return f"{label} value is {len(value)} chars; at most {_DEFINES_MAX_VALUE_LEN}"
    bad = sorted(set(value) & _DEFINES_FORBIDDEN)
    if bad:
        return (f"{label} value {value!r} contains forbidden character(s) {bad}; a value is one "
                "argv token with no whitespace, quotes, '#', backslash, parentheses, '$' or backtick")
    if not (value in ("true", "false")
            or _DEFINES_INT_RE.match(value)
            or _DEFINES_FLOAT_RE.match(value)
            or _DEFINES_VALUE_IDENT_RE.match(value)):
        return (f"{label} value {value!r} is not an allowed form: an integer or float literal, "
                "true/false, or a single identifier such as a type name (no operators, no "
                "function-like form)")
    return None


#: the numbers C++ and the SASS assembler read alike: a decimal integer with no leading zero (C++ reads
#: ``010`` as octal 8), a hex integer, and a plain decimal float, each with no suffix and no ``+`` sign
_SASS_NUMBER_RE = re.compile(
    r"-?(?:0|[1-9][0-9]*|0x[0-9a-fA-F]+|[0-9]+\.[0-9]+(?:[eE][+-]?[0-9]+)?)\Z")


def define_value_is_number(value) -> bool:
    """Whether a define's value text is a number that C++ and the SASS assembler both read as the same
    value, so it may become an immediate (a plan's ``[sass_defines]``, or a ``[defines]`` value read as
    ``#NAME``; docs/PLAN_DEFINES.md §2)."""
    return isinstance(value, str) and bool(_SASS_NUMBER_RE.match(value))


def _defines_one_token(name: str, value) -> Tuple[Optional[str], Optional[str]]:
    """One ``NAME: value`` entry -> (token, error)."""
    label = f"defines[{name!r}]"
    if value is None or value == "":
        return name, None
    # bool before int (a bool is an int); emit the C spelling
    if isinstance(value, bool):
        return f"{name}={'true' if value else 'false'}", None
    if isinstance(value, int):
        text = str(value)
        if len(text) > _DEFINES_MAX_VALUE_LEN:
            return None, (f"{label} integer value is {len(text)} digits; at "
                          f"most {_DEFINES_MAX_VALUE_LEN}")
        return f"{name}={text}", None
    if not isinstance(value, str):
        return None, (f"{label} value must be a string, integer, boolean or "
                      f"null, not {type(value).__name__}")
    err = _defines_value_error(value, label)
    if err is not None:
        return None, err
    return f"{name}={value}", None


def validate_defines(obj) -> Tuple[Optional[List[str]], Optional[str]]:
    """The public ``defines: {NAME: value}`` sugar -> ``(tokens, error)``."""
    if obj is None:
        return None, None
    if not isinstance(obj, dict):
        return None, "'defines' must be an object {NAME: value}"
    if len(obj) > DEFINES_MAX_ENTRIES:
        return None, (f"'defines' has {len(obj)} entries; at most "
                      f"{DEFINES_MAX_ENTRIES}")
    tokens: List[str] = []
    for name, value in obj.items():
        if not isinstance(name, str) or not _DEFINES_NAME_RE.match(name):
            return None, (f"'defines' name {name!r} must match "
                          "[A-Za-z_][A-Za-z0-9_]*")
        reason = _defines_reserved_reason(name)
        if reason is not None:
            return None, f"'defines' name {name!r} is reserved: {reason}"
        tok, err = _defines_one_token(name, value)
        if err is not None:
            return None, err
        tokens.append(tok)
    return tokens, None


def cuda_clang_args(arch: int = 890,
                    extra_include_dirs: Optional[List[str]] = None,
                    defines: Optional[List[str]] = None) -> List[str]:
    """Clang args to parse a ``.cu`` file as real CUDA (device-side AST)."""
    cfg = cuda_parse_config()
    if cfg is None:
        raise RuntimeError(f"cuda parse mode unavailable: {_cuda_probe()[1]}")
    args = _cuda_base_args(arch, cfg)
    args += _toolkit_compat_args(cfg.cuda_path, cfg.resource_dir, _release_set_for(arch))
    for extra in (extra_include_dirs or []):
        args += ["-I", extra]
    args += defines_to_flags(defines)
    return args


def _cuda_base_args(arch: int, cfg: CudaParseConfig) -> List[str]:
    """:func:`cuda_clang_args` up to the toolkit's compat files."""
    return [
        "-x", "cuda",
        *gpu_arch_args(arch),
        f"--cuda-path={cfg.cuda_path}",
        "-resource-dir", cfg.resource_dir,
        "-std=c++17",
        "-Wno-unknown-cuda-version",   # CUDA toolkit may be newer than clang knows
        "-nocudalib",                  # parse only; no libdevice needed
        "--cuda-device-only",          # the DEVICE pass: __CUDA_ARCH__ branches taken
        "-Wno-everything",
        "-ferror-limit=0",
    ]


def _toolkit_compat_args(cuda_path: str, resource_dir: str = "", release: Optional[str] = None) -> List[str]:
    """Compatibility declarations and wrappers for the selected CUDA toolkit; unknown toolkit
    state never silently selects an incompatible set. The compat files are the release set's when
    ``release`` names it, which only :func:`_release_set_for` decides (it has checked them): their
    paths key every PCH, so a PCH there is found only by arguments that name its own."""
    out: List[str] = []
    inc = os.path.join(cuda_path, "include")
    cccl = os.path.join(inc, "cccl")
    if os.path.isdir(cccl):
        out += ["-I", cccl]
    out += libraries.system_flags()
    if not os.path.exists(os.path.join(inc, "texture_fetch_functions.h")):
        out += ["-I", os.path.join(release, _SET_COMPAT) if release else _compat_stub_dir()]
    if os.path.exists(os.path.join(inc, "crt", "math_functions.h")):
        out += ["-D_NV_RSQRT_SPECIFIER="]
    sm32 = os.path.join(inc, "sm_32_intrinsics.h")
    if resource_dir and os.path.exists(sm32):
        hdr = _sm32_missing_decls_header(sm32, resource_dir, release)
        if hdr:
            out += ["-include", hdr]
    return out


_SM32_DECL_RE = re.compile(
    r"^__SM_32_INTRINSICS_DECL__\s+(?P<decl>[A-Za-z_][\w\s\*]*?\b(?P<name>__\w+)\s*\([^)]*\))"
    r"\s+__DEF_IF_HOST\s*$", re.M)


def _readable(path: str) -> bool:
    try:
        with open(path, "rb"):
            return True
    except OSError:
        return False


def _sm32_missing_decls_header(sm32_path: str, resource_dir: str, release: Optional[str] = None) -> str:
    """The release set's copy of the header when ``release`` names the set (:func:`_release_set_for`
    checked it), else :func:`_sm32_header_built`, its directory checked again on every use
    (:func:`_compat_stub_dir`): gone (a temp cleaner), or made again elsewhere, the header is written
    again into the directory in use; there but not ours, it is refused."""
    if release:
        name = _sm32_header_name(sm32_path, resource_dir)
        return os.path.join(release, _SET_COMPAT, name) if name else ""
    p = _sm32_header_built(sm32_path, resource_dir)
    if p and not (os.path.dirname(p) == _compat_stub_dir() and _readable(p)):
        _sm32_header_built.cache_clear()
        p = _sm32_header_built(sm32_path, resource_dir)
    return p


@lru_cache(maxsize=4)
def _sm32_header_built(sm32_path: str, resource_dir: str) -> str:
    """Write once :func:`_sm32_header_text` into the compat dir; its path, or "" when nothing to
    add or a file is unreadable."""
    name = _sm32_header_name(sm32_path, resource_dir)
    if not name:
        return ""
    p = os.path.join(_compat_stub_dir(), name)
    if not os.path.isfile(p):
        _rio.atomic_write_text(p, _sm32_header_text(sm32_path, resource_dir), fsync=False,
                               create_mode=0o600)
    return p


@lru_cache(maxsize=4)
def _sm32_header_name(sm32_path: str, resource_dir: str) -> str:
    """The file name of :func:`_sm32_header_text`, or "" when it has none. Content-addressed: a
    shared fixed name let another (toolkit, resource dir) pair rewrite it under a concurrent parse."""
    import hashlib
    body = _sm32_header_text(sm32_path, resource_dir)
    return f"lis_sm32_missing_{hashlib.sha256(body.encode()).hexdigest()[:12]}.h" if body else ""


def _sm32_header_text(sm32_path: str, resource_dir: str) -> str:
    """A header declaring the ``sm_32_intrinsics.h`` functions clang's intrinsics header lacks, or
    "" when nothing to add or a file is unreadable."""
    try:
        with open(sm32_path, encoding="utf-8", errors="replace") as f:
            src = f.read()
        with open(os.path.join(resource_dir, "include", "__clang_cuda_intrinsics.h"),
                  encoding="utf-8", errors="replace") as f:
            clang_src = f.read()
    except OSError:
        return ""
    decls = []
    for m in _SM32_DECL_RE.finditer(src):
        name = m.group("name")
        if re.search(r"\b" + re.escape(name) + r"\b", clang_src):
            continue                       # clang declares this family itself
        decls.append("__device__ " + " ".join(m.group("decl").split()) + ";")
    if not decls:
        return ""
    return ("// lineinfo_split (cuda parse mode): cache-hint loads/stores from the\n"
            "// toolkit's sm_32_intrinsics.h that clang's __clang_cuda_intrinsics.h\n"
            "// blocks but does not re-declare. Signatures copied verbatim; bodies are\n"
            "// not needed for the parse. Generated from:\n"
            f"//   {sm32_path}\n//   {resource_dir}\n"
            "#pragma once\n#if defined(__clang__) && defined(__CUDA_ARCH__)\n"
            + "\n".join(decls) + "\n#endif\n")


_COMPAT_STUB_TEXT = ("// lineinfo_split: empty stand-in — CUDA 13 removed texture "
                     "references; clang's CUDA wrapper still includes this header\n")


@lru_cache(maxsize=1)
def _compat_stub_built() -> str:
    # private to this user: a stub found here is trusted as is
    from rsi_core.private_tmp import private_tmp_dir
    d = private_tmp_dir("lineinfo_split_cuda_compat")
    p = os.path.join(d, "texture_fetch_functions.h")
    if not os.path.exists(p):
        with open(p, "w") as f:
            f.write(_COMPAT_STUB_TEXT)
    return d


def _compat_dir_still_private() -> bool:
    """The built compat dir is still this user's private one and this process can read its stub (False:
    gone, unreadable or refused). A person's process inherits the dir its warm template made
    (warm_public_pch) and may read only that inode: once a temp cleaner removed it and another process
    made it again under the same name, the stat still passed but every parse failed to read it, so an
    unreadable one is made again in this process's own temp dir. In a person's
    view of the filesystem the template's dir is refused, because its parent, root's /tmp, reads as
    uid 65534 there, so it too is made again in this process's own temp dir."""
    from rsi_core.private_tmp import PrivateDirRefused, still_private
    d = _compat_stub_built()
    try:
        if not still_private(d):
            return False
    except PrivateDirRefused:
        return False        # private_tmp_dir checks the one made again, and refuses one not ours there
    return _readable(os.path.join(d, "texture_fetch_functions.h"))


def _compat_stub_dir() -> str:
    """The compat stubs' private directory, checked again on every use, as cuda_shim._shim_dir
    is: gone, unreadable or refused, it is made again where this process's temp dir is now, and
    refused there if a directory there is not private."""
    if not _compat_dir_still_private():
        _compat_stub_built.cache_clear()
    return _compat_stub_built()


def _sm32_caches_clear() -> None:
    _sm32_header_built.cache_clear()
    _sm32_header_name.cache_clear()


_compat_stub_dir.cache_clear = _compat_stub_built.cache_clear      # type: ignore[attr-defined]
_sm32_missing_decls_header.cache_clear = _sm32_caches_clear      # type: ignore[attr-defined]
