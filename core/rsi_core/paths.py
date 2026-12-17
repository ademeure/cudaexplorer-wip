"""The one resolver for units and sibling checkouts: the environment override (refused when it does
not prove itself), then a walk up from this package, then Unresolved naming the override. Nothing
resolves at import; successes are memoized, refusals never. RESOLVER_DEBUG=1 prints winners."""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
import threading
from typing import Iterable, Mapping, NamedTuple, Optional, Sequence

__all__ = [
    "Unresolved", "UNITS", "unit_root", "tools_dir", "stall_dir", "cuda_edit",
    "sass_bin", "sass_bin_env", "schema_path", "data_dir", "sched_data_dir",
    "import_tool",
    "clear_cache", "package_root", "child_pythonpath",
]


class Unresolved(FileNotFoundError):
    """A unit or file could not be resolved."""

    def __init__(self, what: str, override: Optional[str], detail: str,
                 expected: Optional[str] = None):
        self.what, self.override, self.expected = what, override, expected
        hint = f"; set ${override}" if override else ""
        super().__init__(f"{what}: {detail}{hint}")


class Unit(NamedTuple):
    env: tuple          # override names, canonical first
    rel: tuple          # candidate paths relative to each walk level
    proof: tuple        # files (or dirs) the directory must hold


#: The unit table. Add a row here; never a second resolver elsewhere.
UNITS = {
    "sass-isa": Unit(("SASS_ISA_ROOT", "NVSP_DIR", "KBOX_SASS_ASSEMBLER_DIR"),
                     ("sass-isa",), ("tools/roundtrip.py", "schema.json")),
    "kernelbox": Unit(("KERNELBOX_DIR",), ("studio/kernelbox",),
                      ("python/kernelbox/cubin_run.py",)),
    "kernelscope-src": Unit(("KSCOPE_SRC",), ("studio/kernelscope/src",),
                            ("lineinfo_split/__init__.py",)),
    "cudaparsers": Unit((), ("cudaparsers",), ("Cargo.toml",)),
}

#: unit_root()'s answers. No lock guards this memo or _SASS_MEMO, because each store or clear is
#: one dict operation and so already atomic. A lock would add a hazard: a child forked while
#: another thread held it inherits it held, and its first lookup hangs (KernelScope's serve forks
#: workers from a threaded process).
_MEMO: dict = {}


def clear_cache() -> None:
    """Forget every memoised answer and the walk-up's start (tests, or after moving a checkout)."""
    global _WALK_START
    _MEMO.clear()
    _SASS_MEMO.clear()
    _WALK_START = None


def _debug(msg: str) -> None:
    if os.environ.get("RESOLVER_DEBUG"):
        print(f"[rsi_core.paths] {msg}", file=sys.stderr)


# The checkout this module was loaded from, resolved on first use and kept until clear_cache(): every
# unit_root() call keys its memo on it, and the SASS editor asks on every word it decodes, so a realpath
# per call was the hottest frame of a big inline-SASS patch op (a sampled profile on 10-28).
_WALK_START: Optional[str] = None


def walk_start() -> str:
    global _WALK_START
    if _WALK_START is None:
        _WALK_START = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    return _WALK_START


def _proves(d: str, proof: Iterable[str]) -> bool:
    return os.path.isdir(d) and all(os.path.exists(os.path.join(d, p)) for p in proof)


def _real(v: str) -> str:
    return os.path.realpath(os.path.expanduser(v))


def _overrides(names: Sequence[str]) -> list:
    out = []
    for n in names:
        v = os.environ.get(n)
        if v is not None and v.strip():
            out.append((n, v.strip()))
    return out


def _walk_candidates(relative: Sequence[str]):
    directory = walk_start()
    while True:
        for rel in relative:
            yield os.path.join(directory, rel)
        parent = os.path.dirname(directory)
        if parent == directory:
            return
        directory = parent


def unit_root(unit: str, *, require: Sequence[str] = (),
              env: Optional[Sequence[str]] = None) -> str:
    """The root directory of ``unit``. ``require`` adds proof files; ``env=()`` means this checkout
    only."""
    spec = UNITS[unit]
    names = tuple(spec.env if env is None else env)
    proof = tuple(spec.proof) + tuple(require)
    set_ = _overrides(names)
    key = (unit, proof, tuple((n, v, _real(v)) for n, v in set_), walk_start())
    hit = _MEMO.get(key)
    if hit is not None:
        return hit
    override = names[0] if names else None
    if set_:
        name, value = set_[0]
        ignored = [f"{n}={v!r}" for n, v in set_[1:] if _real(v) != _real(value)]
        if ignored:
            _debug(f"${name} wins over {', '.join(ignored)}")
        d = _real(value)
        if not _proves(d, proof):
            raise Unresolved(unit, name, f"{name}={value!r} does not hold "
                             + " + ".join(proof), expected=d)
        _debug(f"${name} -> {d}")
        found = d
    else:
        found = next((candidate for candidate in _walk_candidates(spec.rel)
                      if _proves(candidate, proof)), None)
        if found is None:
            expected = os.path.join(os.path.dirname(walk_start()), spec.rel[0])
            raise Unresolved(unit, override, "no parent of %s holds %s/%s"
                             % (walk_start(), "|".join(spec.rel), " + ".join(proof)),
                             expected=expected)
        _debug(f"{unit} walk-up -> {found}")
    _MEMO[key] = found
    return found


def _dir_override(name: str, proof: Sequence[str]) -> Optional[str]:
    v = os.environ.get(name)
    if v is None or not v.strip():
        return None
    d = _real(v.strip())
    if not _proves(d, proof):
        raise Unresolved(name, name, f"{name}={v!r} does not hold " + " + ".join(proof),
                         expected=d)
    return d


def tools_dir() -> str:
    """sass-isa ``tools/``: ``SASS_ISA_TOOLS`` (must hold roundtrip.py), else the resolved sass-isa
    root's ``tools/``."""
    return (_dir_override("SASS_ISA_TOOLS", ("roundtrip.py",))
            or os.path.join(unit_root("sass-isa"), "tools"))


def stall_dir() -> str:
    """sass-isa ``tools/stall/``: ``SASS_ISA_STALL`` (must hold sass_rw.py), else
    ``tools_dir()/stall``."""
    return (_dir_override("SASS_ISA_STALL", ("sass_rw.py",))
            or os.path.join(tools_dir(), "stall"))


def _file_override(name: str) -> Optional[str]:
    v = os.environ.get(name)
    if v is None or not v.strip():
        return None
    p = _real(v.strip())
    if not os.path.isfile(p):
        raise Unresolved(name, name, f"{name}={v!r} is not a file", expected=p)
    return p


def cuda_edit() -> str:
    """The ``cuda-edit`` binary: ``CUDA_EDIT`` (must be a file), else the nearest
    ``cudaparsers/target/{release,debug}/cuda-edit``, release first."""
    p = _file_override("CUDA_EDIT")
    if p:
        return p
    relative = tuple(os.path.join("cudaparsers", "target", profile, "cuda-edit")
                     for profile in ("release", "debug"))
    for candidate in _walk_candidates(relative):
        if os.path.isfile(candidate):
            _debug(f"cuda-edit walk-up -> {candidate}")
            return candidate
    raise Unresolved("cuda-edit", "CUDA_EDIT", "not built (`make cuda-edit`)",
                     expected=os.path.join(os.path.dirname(walk_start()), "cudaparsers",
                                           "target", "release", "cuda-edit"))


def _is_exe(p: str) -> bool:
    return os.path.isfile(p) and os.access(p, os.X_OK)


#: where a sass-isa root holds the sass binary, fastest profile first
_ENGINE_REL = tuple(os.path.join("regen-rs", "target", profile, "sass")
                    for profile in ("fast", "release"))
#: the same files from a checkout's root
SASS_BIN_REL = tuple(os.path.join("sass-isa", rel) for rel in _ENGINE_REL)

#: The environment names that choose the sass binary, the one to set first. They grew up in
#: different tools (the engine client, synthlib's oracle and the gates), so all three are still
#: read, as aliases of one choice: sass_bin() refuses when they name different files. A tool that
#: pins the engine for itself or its children sets all of them (sass_bin_env). SASS_ORACLE_BIN,
#: this resolver's old name, is retired: nothing set it, and sass_bin() refuses it by name.
SASS_BIN_ENV = ("SASS_SERVE_BIN", "SYNTH_SASS_BIN", "SASS_BIN")

#: sass_bin()'s answers: {(the set names, the sass-isa root's overrides with their real paths):
#: (path, its stat key, the builds ahead of it in the walk that were not there)}
_SASS_MEMO: dict = {}


def sass_bin_env(path) -> dict:
    """The environment that pins the engine to ``path``: every name in SASS_BIN_ENV, so no alias a
    process or its children inherit can name another file."""
    return dict.fromkeys(SASS_BIN_ENV, os.fspath(path))


def _engine_stat(p: str) -> tuple:
    st = os.stat(p)
    return st, (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns)


def sass_bin() -> str:
    """The Rust ``sass`` engine binary: the one finder that the engine client, synthlib's oracle,
    the gates and the studio all call.

    When one of SASS_BIN_ENV is set, or several are set and name the same real file, that file
    wins, and it is refused unless it is an executable file. When several name different files,
    that is an unknown state, so it is refused rather than guessed. When none is set, the sass-isa
    root's own regen-rs/target/{fast,release}/sass wins (unit_root("sass-isa"), which honours
    SASS_ISA_ROOT), so a process never pairs one tree's schemas with another tree's engine. A
    refusal is Unresolved, whose message names the setting to fix and whose ``expected`` is the
    file it wanted, or None when there is no one file.

    The answer is cached and re-checked on every call. The cached file is returned while the
    names, the root's overrides and their real paths, and the file itself (its stat, and each set
    name still naming it) are unchanged, and while no faster build ahead of it in the walk has
    appeared. Otherwise the call looks again, so a fast build made later, a root or engine name
    retargeted to another file, or a removed executable bit is seen on the next call.
    clear_cache() forgets it."""
    # Each name is read literally, so api-check and core/tests/gen_env_tsv.py see the read.
    values = (("SASS_SERVE_BIN", os.environ.get("SASS_SERVE_BIN")),
              ("SYNTH_SASS_BIN", os.environ.get("SYNTH_SASS_BIN")),
              ("SASS_BIN", os.environ.get("SASS_BIN")))
    retired = os.environ.get("SASS_ORACLE_BIN")
    if retired is not None and retired.strip():
        raise Unresolved("sass", "SASS_SERVE_BIN", f"SASS_ORACLE_BIN={retired!r} is a retired "
                         "name for the engine; unset it", expected=None)
    given = tuple((n, v.strip()) for n, v in values if v is not None and v.strip())
    # A root override is keyed on its real path as well as its spelling, as in unit_root, so a
    # symlinked root retargeted to another tree is a miss and brings that tree's engine.
    roots = () if given else tuple((n, v, _real(v)) for n, v in _overrides(UNITS["sass-isa"].env))
    key = (given, roots)
    hit = _SASS_MEMO.get(key)
    if hit is not None:
        p, sk, ahead = hit
        try:
            st, now = _engine_stat(p)
            if now == sk and not any(_is_exe(c) for c in ahead) and all(
                    os.path.samestat(os.stat(os.path.expanduser(v)), st) for _n, v in given):
                return p
        except OSError:
            pass
    ahead: tuple = ()
    if given:
        files = {_real(v) for _, v in given}
        if len(files) > 1:
            raise Unresolved("sass", None, "%s name different files; unset all but one, or "
                             "point them at the same file"
                             % " and ".join(f"{n}={v!r}" for n, v in given))
        p = files.pop()
        names = " and ".join(n for n, _ in given)
        if not _is_exe(p):
            raise Unresolved("sass", given[0][0], f"{names}={given[0][1]!r} is not an "
                             "executable file", expected=p)
        _debug(f"{names} -> {p}")
    else:
        try:
            root = unit_root("sass-isa")
        except Unresolved as e:
            raise Unresolved("sass", SASS_BIN_ENV[0], f"no sass-isa root to find it in ({e})",
                             expected=None) from None
        cands = [os.path.join(root, rel) for rel in _ENGINE_REL]
        p = next((c for c in cands if _is_exe(c)), None)
        if p is None:
            raise Unresolved("sass", SASS_BIN_ENV[0], "the sass-isa root %s holds no executable "
                             "%s (`make sass-native`)" % (root, " or ".join(_ENGINE_REL)),
                             expected=cands[0])
        ahead = tuple(cands[:cands.index(p)])
        _debug(f"sass under {root} -> {p}")
    try:
        _SASS_MEMO[key] = (p, _engine_stat(p)[1], ahead)
    except OSError:
        pass        # the build was rewritten since _is_exe (a `make sass-native`): answer, cache nothing
    return p


def schema_path(arch: Optional[str] = None) -> str:
    """The schema file: ``SASS_ISA_SCHEMA`` (must be a file), else ``<sass-
    isa>/schemas/<arch>/schema.json`` for ``arch``, else the root ``schema.json``."""
    p = _file_override("SASS_ISA_SCHEMA")
    if p:
        return p
    root = unit_root("sass-isa")
    if arch:
        cand = os.path.join(root, "schemas", arch, "schema.json")
        if not os.path.isfile(cand):
            raise Unresolved(f"schema {arch}", "SASS_ISA_SCHEMA",
                             f"{cand} is not installed", expected=cand)
        return cand
    return os.path.join(root, "schema.json")


def data_dir(env: str, default: str, *, environ: Optional[Mapping[str, str]] = None) -> str:
    """A machine-local data directory: ``$env`` when set and non-empty (read from ``environ``),
    else ``default`` with ``~`` expanded. Not proved: it may not exist yet."""
    v = (os.environ if environ is None else environ).get(env)
    return os.path.expanduser(v.strip() if v and v.strip() else default)


def default_sched_data_dir() -> str:
    """The bundle folder when SASS_SCHED_DATA is unset: the ``scheduler/`` folder of the checkout
    this package sits in when there is one, else ``~/stall_data``."""
    shipped = os.path.join(os.path.dirname(walk_start()), "scheduler")
    return shipped if os.path.isdir(shipped) else os.path.expanduser("~/stall_data")


def sched_data_dir() -> str:
    """The scheduler bundle's folder: ``$SASS_SCHED_DATA`` when set and non-empty (stripped, with
    ``~`` expanded), else default_sched_data_dir(). Every reader of the
    bundle folder asks here, so a process that sets SASS_SCHED_DATA (a jail whose HOME is empty,
    or the cpu tier's empty folder) is obeyed everywhere. Not proved: readers refuse a missing or
    partial bundle themselves."""
    # The key stays a literal so the env registry, api-check and the stall_fuzz classifier see it.
    v = os.environ.get("SASS_SCHED_DATA")
    return os.path.expanduser(v.strip()) if v and v.strip() else default_sched_data_dir()



def package_root(name: str) -> Optional[str]:
    """The sys.path entry that the top-level package or module ``name`` imports from in this
    process, as a real path, found without importing it. None when it is absent or has no file
    (a namespace package, which is a directory that only looks like the package)."""
    import importlib.util
    try:
        spec = importlib.util.find_spec(name)
    except Exception:                                # noqa: BLE001 (a broken finder: absent)
        return None
    origin = spec.origin if spec is not None else None
    if not origin or not os.path.isfile(origin):
        return None
    d = os.path.dirname(os.path.realpath(origin))
    return os.path.dirname(d) if spec.submodule_search_locations is not None else d


def child_pythonpath(packages: Sequence[str], inherited: str = "") -> str:
    """The PYTHONPATH for a Python child that must import ``packages`` from the same place this
    process does: each package's root (``package_root``) first, in the order given, then the
    non-empty ``inherited`` entries that are not already named. A child that resolved another
    checkout's copy would answer different identity keys and memo digests than its parent. A
    package that is absent is left out, so the child's own import refuses in words."""
    parts: list = []
    for name in packages:
        root = package_root(name)
        if root and root not in parts:
            parts.append(root)
    pinned = set(parts)
    parts += [p for p in (inherited or "").split(os.pathsep) if p and p not in pinned]
    return os.pathsep.join(parts)


@contextlib.contextmanager
def _no_bytecode():
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = prev


def _search_root(mod) -> str:
    f = getattr(mod, "__file__", "") or ""
    if not f:
        return ""
    d = os.path.dirname(f)
    if os.path.basename(f).startswith("__init__."):
        d = os.path.dirname(d)
    return d


def _same(a: str, b: str) -> bool:
    try:
        return bool(a) and os.path.samefile(a, b)
    except OSError:
        return False


IMPORT_LOCK = threading.RLock()


def import_tool(name: str, *, tools: Optional[str] = None,
                unavailable: type = ImportError):
    """Import name from the sass-isa tools/ dir and prove it came from there, else raise
    ``unavailable`` with sys.modules restored."""
    top = name.partition(".")[0]

    def root():
        return _search_root(sys.modules.get(top))

    with IMPORT_LOCK:
        try:
            tools = tools or tools_dir()
        except Unresolved as e:
            raise unavailable(str(e)) from e
        if tools not in sys.path:
            sys.path.insert(0, tools)
        try:
            with _no_bytecode():
                mod = importlib.import_module(name)
        except Exception as e:                       # noqa: BLE001
            raise unavailable(f"could not import {name!r} from {tools}: {e}") from e
        if _same(root(), tools):
            return mod
        other = root()
        saved = {k: v for k, v in sys.modules.items()
                 if k == top or k.startswith(top + ".")
                 or (other and _same(_search_root(v), other))}
        for k in saved:
            del sys.modules[k]
        before = frozenset(sys.modules)
        while tools in sys.path:
            sys.path.remove(tools)
        sys.path.insert(0, tools)

        def rollback():
            for k in [k for k in sys.modules if k not in before]:
                del sys.modules[k]
            sys.modules.update(saved)

        try:
            with _no_bytecode():
                mod = importlib.import_module(name)
        except Exception as e:                       # noqa: BLE001
            rollback()
            raise unavailable(f"could not import {name!r} from {tools}: {e}") from e
        if _same(root(), tools):
            return mod
        rollback()
        raise unavailable(f"module {name!r} resolved to {getattr(mod, '__file__', '?')}, "
                          f"not the requested checkout {tools}")
