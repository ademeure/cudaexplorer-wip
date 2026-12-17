"""The ``nvcc -M`` answer, reused across an edit loop.

Each build asks the preprocessor for the TU's include closure, ~490 ms of ``nvcc -M`` on a
609-header TU (measured), and a body edit never changes it. The closure feeds
``pipeline.UnsplitOriginal``'s proof that phase B may adopt phase A's compiled original, so a
closure short by one header is a wrong proof: every rule fails toward re-scanning (a miss costs
490 ms, never a wrong answer).

Keyed on the main source's preprocessor-relevant text (:func:`preprocessor_digest`; body edits
leave it identical), the exact invocation (path, arch, opt, extra flags) and the compiler identity
the build memo keys on (toolchain_identity.py:nvcc_release, which covers nvcc.profile, the dry run's
PATH and the host compiler), so a compiler change drops these entries when it drops memo entries.
Validated on every hit by reading: where each spelled directory the search looked in now leads,
the sha256 of every reported file but the main one (~10 ms for 609 headers), and a names
fingerprint of every non-system search dir, so a new shadowing file invalidates (as in
clang_setup and entries). ``CPATH``-style variables, ``NVCC_PREPEND/APPEND_FLAGS`` and any
include-like flag :func:`_include_dirs` cannot parse exactly disable the cache outright.
``KSCOPE_DEPS_CACHE`` sets the entry count (0: off).

Residue: system prefixes (/usr, sys.prefix, the CUDA root) are not walked (cccl alone blows the
budget), though their files are hashed; a new file there can only shadow a resolution that
already succeeded from a later dir (a package upgrade, which redeploys the serve). It never
shadows a header found in a project's ``-I`` dir, since those come first, unless that ``-I`` dir
itself lies under a system prefix (``/usr/local/include/<lib>``), which is not walked either.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import threading
from collections import OrderedDict
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from . import parse_inputs

#: names a search-path fingerprint may cover; over budget the cache is not used
NAMES_BUDGET = 2048

#: build-artefact noise beside the source, ignored by the names fingerprint (the serve writes it
#: every run); sound because :func:`_store` refuses any scan whose dependencies match these
_NOISE_RE = re.compile(
    r"(\.(h5|json|lock|log|cubin|bin|ptx|sass|ncu-rep|nvvp|sqlite)$)|(^rn_)")

_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_LOCK = threading.Lock()
_STATS = {"hits": 0, "misses": 0, "bypasses": 0, "stores": 0}


def max_entries() -> int:
    try:
        return max(0, int(os.environ.get("KSCOPE_DEPS_CACHE", "32")))
    except ValueError:
        return 0


def stats() -> Dict[str, int]:
    with _LOCK:
        return dict(_STATS)


def clear() -> None:
    with _LOCK:
        _CACHE.clear()
        for k in _STATS:
            _STATS[k] = 0


def _bump(name: str) -> None:
    with _LOCK:
        _STATS[name] += 1


# A directive is a `#` starting a logical line, which needs the file's comment and string
# structure (`"a/*b"`; `/* c */ #include <x>`), so the file is tokenised that far. The whole
# logical line around every `#`, trigraph and `_Pragma` is captured across backslash
# continuations, so a splice change (`int x; \` before `#define FOO`) is visible. Over-capture
# costs a miss, under-capture a wrong answer; anything unaccounted refuses a digest.
_PP_SCAN = re.compile(r"""
      (?P<comment> //[^\n]* | /\*[\s\S]*?\*/ )
    | (?P<raw>     (?:u8|u|U|L)?R"(?P<delim>[^ ()\\\t\v\f\n]{0,16})
                   \([\s\S]*?\)(?P=delim)" )
    | (?P<txt>     (?:u8|u|U|L)?"(?:\\[\s\S]|[^"\\\n])*" )
    | (?P<chr>     (?:u8|u|U|L)?'(?:\\[\s\S]|[^'\\\n])*' )
    | (?P<num>     \.?\d(?:'[\w.]|[eEpP][+-]|[\w.])* )
    | (?P<mark>    \# | \?\?[=/'()!<>-] | \b_Pragma\b )
    | (?P<skip>    [A-Za-z_]\w* | \s+ )
""", re.X)

#: left in the gaps, these mean the file is not the shape this scanner models: no digest
_UNACCOUNTED = ("/*", "*/", '"', "'")


def _splices(line: str) -> bool:
    """This physical line continues onto the next; trailing whitespace after the backslash
    counts, as gcc splices it."""
    stripped = line.rstrip(" \t\r\v\f")
    return stripped.endswith("\\") or stripped.endswith("??/")


def preprocessor_digest(text: str) -> Optional[str]:
    """sha256 over every preprocessor-relevant logical line, or None when the text cannot be
    tokenised with confidence (callers must not cache, never read it as "no directives")."""
    lines = text.split("\n")
    starts: List[int] = []
    off = 0
    for ln in lines:
        starts.append(off)
        off += len(ln) + 1

    marks: List[int] = []
    pos = 0

    def _accounted(gap: str) -> bool:
        # One gap at a time: joined gaps invent adjacencies (`a * b`, `x / y` -> `*/`), which
        # once refused 12% of real sources; a real stray `/*` always lies within one gap.
        return not any(bad in gap for bad in _UNACCOUNTED)

    for m in _PP_SCAN.finditer(text):
        if m.start() > pos and not _accounted(text[pos:m.start()]):
            return None
        pos = m.end()
        if m.group("mark") is not None:
            marks.append(m.start())
    if not _accounted(text[pos:]):
        return None

    import bisect
    keep: set = set()
    for at in marks:
        i = bisect.bisect_right(starts, at) - 1
        lo = i
        while lo > 0 and _splices(lines[lo - 1]):
            lo -= 1
        hi = i
        while hi + 1 < len(lines) and _splices(lines[hi]):
            hi += 1
        keep.update(range(lo, hi + 1))

    h = hashlib.sha256()
    for i in sorted(keep):
        h.update(lines[i].encode("utf-8", "surrogateescape"))
        h.update(b"\n")
    return h.hexdigest()


def _system_prefixes() -> Tuple[str, ...]:
    """Roots the names fingerprint skips: /usr, the interpreter prefix (as
    parse_inputs.SKIP_PREFIXES) and the CUDA root from nvtools' ``CUDA_BIN``."""
    roots = ["/usr", sys.prefix]
    from . import nvtools
    roots.append(os.path.dirname(nvtools.CUDA_BIN))
    out = []
    for p in roots:
        try:
            out.append(os.path.realpath(p) + os.sep)
        except OSError:
            pass
    return tuple(out)


#: nvcc's search-dir options. Each takes a comma list, spaced or after "=", and -I also attached.
_DIR_OPTS = ("-I", "--include-path", "-isystem", "--system-include")
#: nvcc's options that hand the host compiler a comma list of its own options
_HOST_OPTS = ("-Xcompiler", "--compiler-options")
#: an argument that starts with one of these and is not a _DIR_OPTS or _HOST_OPTS form may add a
#: search dir (-iquote and the rest through -forward-unknown), look for a pre-included header in
#: the working directory first, name a host compiler nvcc_release does not identify, or hold more
#: flags (nvcc refuses the attached forms of the options above, so a scan with one fails)
_INCLUDEISH = ("-i", "--include", "--pre-include", "-ccbin", "--compiler-bindir", "-optf",
               "--options-file", "-forward-unknown", "--forward-unknown")
#: a host compiler option starting with one of these can change gcc's header search (search dirs,
#: pre-includes, the sysroot, the standard dirs, its own programs, the preprocessor's options), so
#: a build that hands one through -Xcompiler is not cached; -Wall, -fPIC and -fopenmp are
_HOST_SEARCH = ("-I", "-i", "--include", "--imacros", "--sysroot", "--no-standard-includes",
                "-nostdinc", "-B", "--prefix", "-specs", "--specs", "-Xpreprocessor")
#: one host option that nvcc's sh command line passes on as one word, unchanged: nvcc pastes an
#: -Xcompiler value in unquoted, so a blank would split "-Wall -I/x" into a second option and the
#: shell would strip quotes from '-I/x'
_HOST_WORD = re.compile(r"-[\w+=.:/-]*")


def _plain_dir(d: str) -> bool:
    """Whether nvcc hands gcc the search dir ``d`` as it is: not blank or blank-padded (nvcc trims
    it), not led by "=" (gcc's sysroot prefix) or "-", and free of what nvcc's shell quoting
    changes (it renders ``it's`` as ``it\\'s``, which gcc reads with the backslash)."""
    return (bool(d) and d == d.strip() and not d.startswith(("=", "-"))
            and not any(c in d for c in '"\'\\$`\n'))


def nvcc_options(args, names: Sequence[str], attached: Sequence[str] = ("-I",),
                 lenient: bool = False) -> Iterator[tuple]:
    """``args`` read as nvcc reads the options ``names``: one ``(option, value, form)`` per option,
    where ``form`` is "spaced" (the value is the next argument, or None at the end), "=" (after the
    option and an "=") or "attached" (right after one of ``attached``; nvcc refuses the attached form
    of its long options and of ``-isystem``), and ``(None, arg, "")`` for any other argument. The
    first of ``names`` that matches wins, so a caller lists a name before any shorter attached name
    it starts with. A non-string argument, or a non-string spaced value, raises TypeError when it is
    reached unless ``lenient``, which passes it through as it is. The options come lazily, in order,
    so a caller that gives up early (an option it cannot cache) never reaches a later bad argument,
    as before the tokenizer. Each caller keeps its own policy over the values (what it refuses, what
    it maps, what it collects)."""
    i = 0
    while i < len(args):
        a = args[i]
        i += 1
        if not isinstance(a, str):
            if not lenient:
                raise TypeError(f"nvcc argument {a!r} is not a string")
            yield (None, a, "")
            continue
        for o in names:
            if a == o:
                v = args[i] if i < len(args) else None
                if i < len(args) and not isinstance(v, str) and not lenient:
                    raise TypeError(f"value {v!r} of nvcc option {o} is not a string")
                yield (o, v, "spaced")
                i += 1
                break
            if a.startswith(o + "="):
                yield (o, a[len(o) + 1:], "=")
                break
            if o in attached and a.startswith(o) and len(a) > len(o):
                yield (o, a[len(o):], "attached")
                break
        else:
            yield (None, a, "")


def _include_dirs(extra: Optional[Sequence[str]]) -> Optional[List[str]]:
    """Each search dir ``extra`` names, as spelled and in order, read as nvcc reads it: ``-I``,
    ``--include-path``, ``-isystem`` and ``--system-include`` with a comma list spaced or after
    "=", and ``-I`` attached (the proof's linked_include_flags reads the same forms). The
    host compiler's options from ``-Xcompiler`` are split at commas too, as nvcc
    splits them. None when an include-like argument cannot be parsed exactly (:data:`_INCLUDEISH`,
    a host option that is not one :data:`_HOST_WORD` or is in :data:`_HOST_SEARCH`, a dir
    :func:`_plain_dir` refuses), since a search dir the entry does not watch can shadow a header
    unseen."""
    out: List[str] = []
    for opt, value, _form in nvcc_options(list(extra or ()), _DIR_OPTS + _HOST_OPTS):
        if opt is None:
            if isinstance(value, str) and value.startswith(_INCLUDEISH):
                return None
            continue
        if value is None:
            return None
        if opt in _HOST_OPTS:
            if any(not _HOST_WORD.fullmatch(o) or o.startswith(_HOST_SEARCH)
                   for o in value.split(",")):
                return None
            continue
        for d in value.split(","):
            if not _plain_dir(d):
                return None
            out.append(d)
    return out


def _names_fingerprint(dirs: Sequence[str], budget: int = NAMES_BUDGET,
                       memo: Optional[dict] = None) -> Optional[tuple]:
    """Every non-noise file name under ``dirs``, or None (over budget, unreadable): content
    hashes cannot see a new ``first/pick.h`` shadowing ``second/pick.h``, so the set of names
    is part of the entry's validity.

    A link is recorded with its target as written, where it leads now and what is there (a file,
    a directory, nothing, or "hidden"), all through toolbox.visible_path, so nothing outside a
    person's read jail is looked at or recorded. So a dangling header link whose target is created
    later, or a link retargeted through a second link elsewhere, changes the names. A directory
    link is walked only when it leads inside the roots. A hidden link stays hidden when its target
    appears outside the roots: gcc then fails on the file it may not open, so the real scan and
    the compile after a hit fail alike, and nothing about the outside path shows.

    A kernel's derivative directory (``product_cache.DIRNAME``,
    beside the source) is left out, because every operation adds to it, and :func:`_store`
    keeps no scan with a dependency under a directory of that name. The name decides, not the
    current owner, because the scan also runs on a daemon thread of no owner
    (serve/buildmemo.py:AsyncDepScan). ``memo`` is toolbox.visible_path's, shared with the
    caller's."""
    from .product_cache import DIRNAME
    from .toolbox import visible_path
    memo = {} if memo is None else memo
    names: set = set()
    seen: set = set()
    stack = [d for d in dirs]
    while stack:
        d = visible_path(stack.pop(), memo)
        if d is None:
            return None
        if d in seen:
            continue
        seen.add(d)
        if not os.path.isdir(d):
            continue
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.name == DIRNAME:
                        continue
                    if e.is_symlink():
                        real = visible_path(e.path, memo)
                        what = ("hidden" if real is None else "dir" if os.path.isdir(real)
                                else "file" if os.path.exists(real) else "missing")
                        if what == "dir":
                            stack.append(real)
                        elif _NOISE_RE.search(e.name):
                            continue
                        names.add((e.path, os.readlink(e.path), what, real))
                    elif e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif not _NOISE_RE.search(e.name):
                        names.add((e.path,))
                    if len(names) > budget:
                        return None
        except OSError:
            return None
    return tuple(sorted(names))


def _sha_file(path: str) -> Optional[str]:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _compiler_identity() -> Optional[str]:
    """The compiler identity the build memo keys on (toolchain_identity.py:nvcc_release), or None
    when it cannot be read. nvcc.profile's INCLUDES, the dry run's PATH and the host compiler all
    decide the search, so a change to any of them must miss here exactly when the memo misses,
    or the memo would file the old closure under the new compiler."""
    from . import libraries, toolchain_identity
    ident = toolchain_identity.nvcc_release()
    if toolchain_identity.UNREADABLE in ident:
        return None
    # and the shipped header libraries every scan searches: one laid down or re-pinned while this
    # process runs changes what an include, or a __has_include, finds
    return "%s libraries=%r" % (ident, libraries.identity())


def _key(src_path: str, arch: str, opt: str,
         extra: Optional[Sequence[str]]) -> Optional[Tuple[tuple, List[str]]]:
    """``(the cache key, the search dirs extra names)``, or None (do not cache)."""
    if max_entries() <= 0:
        return None
    if parse_inputs.cache_bypassed(nvcc=True):
        return None
    inc = _include_dirs(extra)
    if inc is None:
        return None
    try:
        with open(src_path, "rb") as fh:
            text = fh.read().decode("utf-8", "surrogateescape")
    except OSError:
        return None
    digest = preprocessor_digest(text)
    if digest is None:
        return None
    compiler = _compiler_identity()
    if compiler is None:
        return None
    return (os.path.abspath(src_path), arch, opt, tuple(extra or ()),
            compiler, digest), inc


def _fresh(entry: dict) -> bool:
    """Every spelled directory the search looked in still leads where it did, the search dirs
    hold the same names, and every recorded digest still reads back identical from the files as
    they are now. A link repointed to a directory whose header has the same bytes can still
    change which header a quoted include there finds, and neither the old directory's names nor
    any digest would move."""
    from .toolbox import visible_path
    memo: dict = {}
    for spelled, real in entry["leads"]:
        if visible_path(spelled, memo) != real:
            return False
    if _names_fingerprint(entry["dirs"], memo=memo) != entry["names"]:
        return False
    for path, sha in entry["hashes"]:
        if _sha_file(path) != sha:
            return False
    return True


def _store(key: tuple, src_path: str, inc: List[str], deps: List[str]) -> None:
    """File ``deps`` under ``key``, with the search dirs ``inc`` that :func:`_key` read."""
    from .product_cache import DIRNAME
    from .toolbox import spelled_path, visible_path
    if any(_NOISE_RE.search(os.path.basename(p)) or DIRNAME in os.path.abspath(p).split(os.sep)
           for p in deps):
        # a dependency the names fingerprint would ignore: refuse rather than trust
        return
    main = spelled_path(src_path)
    # gcc looks for a quoted include first in the directory of the including file as it was
    # spelled, never where a file link leads, and then in each search dir as spelled, so the entry
    # watches each such directory: the main source's, every dependency's and every -I dir's
    spelled_dirs = [os.path.dirname(main), *inc]
    hashes: List[Tuple[str, str]] = []
    for p in deps:
        ap = spelled_path(p)             # opened as the compiler was given it (toolbox.spelled_path)
        spelled_dirs.append(os.path.dirname(ap))
        if ap == main:
            # the main source's identity is the key's digest; a body edit must hit
            continue
        sha = _sha_file(ap)
        if sha is None:
            return                       # unreadable input: nothing to vouch
        hashes.append((ap, sha))
    # resolved as a person's read jail allows (toolbox.visible_path), so nothing outside it is
    # looked at, and the same way _fresh resolves them, so the two agree
    memo: dict = {}
    leads: Dict[str, str] = {}
    for d in spelled_dirs:
        if d not in leads:
            real = visible_path(d, memo)
            if real is None:
                return                   # a directory the jail hides or that will not resolve
            leads[d] = real
    skip = _system_prefixes()
    dirs_t = tuple(sorted({real for real in leads.values() if not real.startswith(skip)}))
    names = _names_fingerprint(dirs_t, memo=memo)
    if names is None:
        return                           # search path unvouchable: no entry
    entry = {"deps": list(deps), "hashes": hashes, "leads": list(leads.items()),
             "dirs": dirs_t, "names": names}
    with _LOCK:
        _CACHE[key] = entry
        _CACHE.move_to_end(key)
        while len(_CACHE) > max_entries():
            _CACHE.popitem(last=False)
        _STATS["stores"] += 1


def scan_or_reuse(src_path: str, arch: str, opt: str,
                  extra: Optional[Sequence[str]],
                  scan) -> Optional[List[str]]:
    """``scan()`` (the real ``nvcc -M``) unless an identical earlier scan is provably still valid."""
    got = _key(src_path, arch, opt, extra)
    if got is None:
        _bump("bypasses")
        return scan()
    key, inc = got
    with _LOCK:
        entry = _CACHE.get(key)
    if entry is not None and _fresh(entry):
        with _LOCK:
            if _CACHE.get(key) is entry:
                _CACHE.move_to_end(key)
            _STATS["hits"] += 1
        return list(entry["deps"])
    if entry is not None:
        with _LOCK:
            if _CACHE.get(key) is entry:
                del _CACHE[key]
    _bump("misses")
    deps = scan()
    if deps:
        _store(key, src_path, inc, deps)
    return deps
