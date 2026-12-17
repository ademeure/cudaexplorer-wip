"""The shared loader of the native walks (docs/perf/NATIVE_STALLWALK.md).

Every native twin of a Python walk uses it to find and load its library,
check the library's ABI, source hash and port stamp (REF_SHA: the sha256 of the
ported objects' syntax trees, docstrings left out, with their defaults; a
constant by the text of its value; a whole module by its file's syntax tree),
check at each call that the ported Python objects are still the stamped
ones, read the mode knob ('0', '1',
'auto', 'shadow', 'shadow-strict'; unset is '1') and count shadow runs. Each library keeps
its own ABI, REF_SHA and ``*_NATIVE_LIB`` override. ``Stats.unanswered``
lets a gate fail a walk that silently always refuses.
"""
import ast
import collections
import ctypes
import hashlib
import inspect
import logging
import os
import pickle
import re
import sys
import tempfile
import textwrap
import threading
import types
from pathlib import Path

MODES = ("0", "1", "auto", "shadow", "shadow-strict")


DEFAULT = "1"


def _fresh_lock():
    """Return a fork-safe process lock when rsi_core is importable."""
    lock = threading.Lock()
    try:
        from rsi_core import forksafe
    except ImportError:
        return lock
    return forksafe.fresh(lock)


_LOAD_LOCK = _fresh_lock()
_LOG = logging.getLogger("sass_sched.native_walk")
# a log line, never terminal output: without a handler of the process's own (a serve's, the MCP
# server's root one) Python's last-resort handler would print it on a CLI user's stderr
_LOG.addHandler(logging.NullHandler())
_TOLD = set()
_REBUILD = "After a pull, `make native-libs` rebuilds it, unless an override names another build."
#: refusals that mean the library on disk is older than its sources or the Python it ports, by how
#: each loader's words begin (this module's and cfgwalk's; sassrw_native's own; regflow raises
#: instead), with a short reason that names no path and its remedy. Python then runs the walks 2 to
#: 3 times slower (a warm Inline SASS patch of a 1,645-row kernel took 19 to 23 s instead of 6), so
#: these are said on the process's own stderr too, once per library in a process and the children it
#: forks. sassrw_native's "missing symbol" counts only for the exports it checks before the source
#: hash: after that check one missing is a broken build, which a rebuild does not cure.
_STALE = (("native library built from", "built from other sources", _REBUILD),
          ("stale SRC_HASH in", "built from other sources", _REBUILD),
          ("native library ported from", "ported from another version of the Python",
           _REBUILD + " After an edit of a function it ports, port the edit and stamp it (--write) first."),
          ("stale REF_SHA in", "ported from another version of the Python",
           _REBUILD + " After an edit of a function it ports, port the edit and stamp it (--write) first."),
          ("native library ABI", "built for another ABI", _REBUILD),
          ("ABI mismatch in", "built for another ABI", _REBUILD)) + tuple(
    ("missing symbol %s in" % sym, "built from older sources", _REBUILD)
    for sym in ("srw_abi", "srw_src_hash", "srw_free_buf", "srw_store_open_srw", "srw_classify_into"))
_WARNED = set()


def mode(value):
    """A mode knob's value: unset or empty is DEFAULT; anything unknown reads as '0' (Python)."""
    v = (value or "").strip().lower()
    if not v:
        return DEFAULT
    return v if v in MODES else "0"


def tell_python(lib, why, walks, knob):
    """Say once per process, in the log and never in a reply, that ``walks`` run in Python
    because library ``lib`` cannot (``why``). A test's patch ("patched: ...") is no news. A stale
    library (_STALE) is said on the process's own stderr too, once per library, because a slow
    walk shows no other sign; a missing one is not, since a checkout may run without native
    libraries."""
    if why is None or why.startswith("patched") or (lib, why) in _TOLD:
        return
    _TOLD.add((lib, why))
    _LOG.warning("sass_sched: %s: %s, so Python runs %s, as with %s=0", lib, why, walks, knob)
    stale = next((rest for start, *rest in _STALE if why.startswith(start)), None)
    if stale is not None and lib not in _WARNED:
        _WARNED.add(lib)
        try:
            # news about this process's own libraries, so on its own stderr, not the sys.stderr a
            # caller installed: a `kbox sass` terminal whatever KBOX_VERBOSE says, a serve's or a
            # worker's log, or a parent's capture, which moves it out of a refusal by its prefix
            # (kerneltools.operator_lines), and never a verb's record, a reply or an agent's console
            out = sys.__stderr__
            out.write("sass_sched: WARNING: %s is stale (%s), so Python runs %s, 2 to 3 times "
                      "slower. %s\n" % (lib, stale[0], walks, stale[1]))
            out.flush()
        except (AttributeError, OSError, ValueError):     # no stderr, or a closed one
            pass


def _attr(mod, name, *default):
    """``mod``'s object ``name``, which may name a method as ``Class.method``, so a port can stamp the
    methods it follows one by one instead of a whole class (whose class-level caches, such as the
    ``__slotnames__`` pickling adds, are no change to the code). With ``default``, a missing name gives it."""
    obj = mod
    try:
        for part in name.split("."):
            obj = getattr(obj, part)
    except AttributeError:
        if default:
            return default[0]
        raise
    return obj


def _fns(obj):
    """A ported object's functions: itself, or a class's methods."""
    if isinstance(obj, type):
        return [v for _k, v in sorted(vars(obj).items())
                if getattr(v, "__code__", None) is not None]
    return [obj]


_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _is_docstring(stmt):
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str))


def _canon(node):
    """A syntax tree as text: each node's class name and its fields, with the
    positions, None values and empty lists left out (ast.dump's text changed
    in 3.13, and each version adds fields), and without the docstring of a
    function or class."""
    if isinstance(node, list):
        return "[%s]" % ",".join(_canon(x) for x in node)
    if not isinstance(node, ast.AST):
        return repr(node)
    out = []
    for k in node._fields:
        v = getattr(node, k, None)
        if k == "body" and isinstance(node, _DEFS) and v and _is_docstring(v[0]):
            v = v[1:]
        if v is None or (isinstance(v, list) and not v):
            continue
        out.append("%s=%s" % (k, _canon(v)))
    return "%s(%s)" % (type(node).__name__, ",".join(out))


def canon_source(obj):
    """The text a port stamp hashes for ``obj``: its source's syntax tree, so an
    edit to a comment, a docstring or the line wrapping keeps the stamp, and an
    edit to the code changes it. So ported code must never read ``__doc__``. The
    source is dedented first, so a def nested in an ``if`` parses too. Raises what
    inspect.getsource and ast.parse raise."""
    return _canon(ast.parse(textwrap.dedent(inspect.getsource(obj))))


def canon_module(mod):
    """The text a port stamp hashes for a whole module: its source file's syntax
    tree, without the module's docstring or any function's or class's. Raises
    what reading and ast.parse raise."""
    tree = ast.parse(Path(mod.__file__).read_bytes())
    if tree.body and _is_docstring(tree.body[0]):
        tree.body = tree.body[1:]
    return _canon(tree)


def _is_code(obj):
    """A function or a class, whose source a stamp hashes; anything else is a constant."""
    return isinstance(obj, type) or getattr(obj, "__code__", None) is not None


def value_text(value):
    """The text a port stamp hashes for a constant: a set by its sorted members, a regex by its
    pattern and flags, anything else by its repr. A set inside a container (a set too) would print
    in the hash seed's order, and a stamp must never depend on the seed, so it raises ValueError."""
    _refuse_inner_sets(value)
    if isinstance(value, (set, frozenset)):
        return "%s(%r)" % (type(value).__name__, sorted(value, key=repr))
    if isinstance(value, re.Pattern):
        return "re.compile(%r, %d)" % (value.pattern, value.flags)
    return repr(value)


def _refuse_inner_sets(value):
    """Raise ValueError when a set sits anywhere inside the container ``value``."""
    if isinstance(value, (dict, types.MappingProxyType)):
        inner = [*value.keys(), *value.values()]
    elif isinstance(value, (tuple, list, set, frozenset)):
        inner = value
    else:
        return
    for v in inner:
        if isinstance(v, (set, frozenset)):
            raise ValueError("a stamped constant holds a set inside a %s, whose text would follow "
                             "the hash seed: make the constant a flat set or no set at all"
                             % type(value).__name__)
        _refuse_inner_sets(v)


_SRC_CODES = {}


def _source_codes(mod):
    """{qualname: [code objects]} of ``mod``'s source file, cached by path, size and mtime."""
    p = Path(mod.__file__)
    try:
        st = p.stat()
    except OSError:
        return {}
    key = (str(p), st.st_size, st.st_mtime_ns)
    got = _SRC_CODES.get(key)
    if got is None:
        import types
        got = {}
        try:
            top = compile(p.read_bytes(), str(p), "exec")
        except (OSError, SyntaxError, ValueError):
            top = None
        todo = [top] if top is not None else []
        while todo:
            c = todo.pop()
            for k in c.co_consts:
                if isinstance(k, types.CodeType):
                    got.setdefault(k.co_qualname, []).append(k)
                    todo.append(k)
        _SRC_CODES[key] = got
    return got


def _code_is_source(obj, codes):
    """Every function of ``obj`` runs the code its module's source compiles to."""
    for f in _fns(obj):
        c = f.__code__
        if not any(c == k for k in codes.get(c.co_qualname, ())):
            return False
    return True


def _fn_state(f):
    """A function's code and defaults, which can be swapped in place."""
    return (getattr(f, "__code__", None), getattr(f, "__defaults__", None),
            getattr(f, "__kwdefaults__", None))


def _snap(obj):
    if isinstance(obj, type):
        attrs = dict(vars(obj))
        fns = {k: _fn_state(v) for k, v in attrs.items() if callable(v)}
        return (obj, attrs, fns)
    return (obj, None, _fn_state(obj))


def _sources(folder, rel, above, files):
    """Put every ``.rs`` file below ``folder`` into ``files`` under its path from the crate
    (``rel`` is ``folder``'s), as ``collect`` in the crate's ``build.rs`` finds them.

    A folder is entered, a link to one too, and a name that ends in ``.rs`` counts when it is
    a file or a link to one. A link that points nowhere (an editor's lock file, ``.#lib.rs``)
    is no source. ``above`` holds the folders being walked, resolved: a link that leads back
    to one of them is not entered."""
    real = os.path.realpath(folder)
    if real in above:
        return
    for name in os.listdir(folder):
        p = folder / name
        if p.is_dir():
            _sources(p, "%s/%s" % (rel, name), (*above, real), files)
        elif name.endswith(".rs") and p.is_file():
            files[("%s/%s" % (rel, name)).encode("utf-8")] = p


def src_hash(crate):
    """SHA-256 over ``crate/src/**/*.rs`` as the crate's ``build.rs`` computes it, or None
    when the checkout has no such folder. The files go in the byte order of their paths from
    the crate."""
    src_dir = Path(crate) / "src"
    if not src_dir.is_dir():
        return None
    files = {}
    _sources(src_dir, "src", (), files)
    h = hashlib.sha256()
    for rel in sorted(files):
        data = files[rel].read_bytes()
        h.update(rel + b"\0" + len(data).to_bytes(8, "little") + data + b"\0")
    return h.hexdigest()


class Library:
    """One native library and the Python objects its port follows. Each part is (a function
    returning the module, the names of the module's ported objects), or (that function, None) for a
    module ported whole, which is stamped from its file on disk."""

    def __init__(self, name, crate, abi, lib_env, parts, tell=None):
        self.name = name
        #: (walks, knob) for tell_python: the first refusal of each kind is told in the log
        self.tell = tell
        self.crate = Path(crate)
        self.abi = abi
        self.lib_env = lib_env
        self.parts = [(m, None if ns is None else tuple(ns)) for m, ns in parts]
        self._lock = _LOAD_LOCK
        self._loaded = {}
        self._stamps = {}
        self._stamped = ()

    def path(self):
        env = self.lib_env()
        if env:
            return Path(env)
        ext = "dylib" if sys.platform == "darwin" else "so"
        return self.crate / "target" / "release" / ("lib%s.%s" % (self.name, ext))

    @staticmethod
    def _own(obj, mod):
        fns = [obj]
        if isinstance(obj, type):
            if obj.__module__ != mod.__name__:
                return False
            fns = [v for v in vars(obj).values() if callable(v)]
        for f in fns:
            code = getattr(f, "__code__", None)
            if (code is None or hasattr(f, "__wrapped__")
                    or code.co_filename != mod.__file__
                    # the same code over other globals is another function
                    or getattr(f, "__globals__", None) is not vars(mod)
                    or getattr(f, "__closure__", None) is not None):
                return False
        return True

    @staticmethod
    def _dataclass_own_fns(cls, mod, codes):
        """The functions that the body of ``cls``, a class that carries @dataclass itself,
        defines in ``mod``'s source (a staticmethod's or classmethod's function too), in the order
        of vars(cls); None when one of them fails the ownership (_own) or code (_code_is_source)
        check every other stamped function passes, or when vars(cls) holds a callable that is no
        function. A function is one the decorator generated when its code was not compiled from
        the module's file (its co_filename is not mod.__file__, which is how _own tells a
        module's own function) and the source defines no function under its name in the class
        (no code of qualname "<class qualname>.<name>" in ``codes``, which is how
        _code_is_source finds a function's source code). So a function the body defines whose
        __code__ was replaced is checked, and refused, under either test. Not detected: a
        generated method replaced by a function compiled from text other than the module's file,
        with the same signature."""
        if cls.__module__ != mod.__name__:
            return None
        own, prefix = [], cls.__qualname__ + "."
        for name, v in vars(cls).items():
            if sys.version_info >= (3, 14) and name in ("__annotate__", "__annotate_func__"):
                continue        # from Python 3.14 the compiler keeps the function that computes
                #                 the class's annotations here (PEP 649); the class's source holds
                #                 them. Before 3.14 a method of that name is checked like any other.
            f = v.__func__ if isinstance(v, (staticmethod, classmethod)) else v
            if not callable(f):
                continue        # a field's default, the decorator's records, a property
            code = getattr(f, "__code__", None)
            if code is None:
                return None     # a nested class or a C function, which _own refuses too
            if code.co_filename != mod.__file__ and prefix + name not in codes:
                continue        # generated by the decorator
            if not Library._own(f, mod) or not _code_is_source(f, codes):
                return None
            own.append(f)
        return own

    def _objs(self):
        return [(m(), {n: _attr(m(), n) for n in ns or ()}) for m, ns in self.parts]

    def ref_sha(self, objs=None):
        """sha256 of the ported objects' canon_source with their functions'
        defaults, of each ported constant's value_text and of each whole module's
        canon_module; None when an object is not the module's own, unreadable, or
        not running the code its source compiles to."""
        objs = objs if objs is not None else self._objs()
        h = hashlib.sha256()
        for (mod, os_), (_m, ns) in zip(objs, self.parts):
            if ns is None:
                try:
                    src = canon_module(mod)
                except (OSError, TypeError, SyntaxError, ValueError):
                    return None
                h.update(b"module\0" + src.encode())
                continue
            codes = _source_codes(mod)
            for n in ns:
                o = os_[n]
                if not _is_code(o):
                    h.update(n.encode() + b"\0" + value_text(o).encode())
                    continue
                if isinstance(o, type) and "__dataclass_fields__" in vars(o):
                    # a class that carries @dataclass itself (a plain subclass of one goes the
                    # way below): the methods the decorator generated (__init__, __eq__, ...) have
                    # no source, so it is stamped by its own source, which holds its fields and
                    # their defaults, and by the live defaults of its __init__ (their repr, which
                    # no Python version renders differently, where a signature's text may be);
                    # every function its body defines gets the checks below
                    own = self._dataclass_own_fns(o, mod, codes)
                    if own is None:
                        return None
                    try:
                        src = canon_source(o)
                    except (OSError, TypeError, SyntaxError, ValueError):
                        return None
                    init = vars(o).get("__init__")
                    sig = repr((getattr(init, "__defaults__", None),
                                getattr(init, "__kwdefaults__", None)))
                    h.update(n.encode() + b"\0" + src.encode() + b"\0" + sig.encode())
                    for f in own:
                        h.update(repr((f.__name__, f.__defaults__, f.__kwdefaults__)).encode())
                    continue
                if not self._own(o, mod) or not _code_is_source(o, codes):
                    return None
                try:
                    src = canon_source(o)
                except (OSError, TypeError, SyntaxError):
                    return None
                h.update(n.encode() + b"\0")
                h.update(src.encode())
                for f in _fns(o):
                    h.update(repr((f.__name__, f.__defaults__,
                                   f.__kwdefaults__)).encode())
        return h.hexdigest()

    def _key(self):
        return (str(self.path()),) + tuple(id(m()) for m, _ns in self.parts)

    def load(self):
        p = self.path()
        key = self._key()
        with self._lock:
            got = self._loaded.get(key)
            if got is None:
                got = self._loaded[key] = self._load(p, key=key)
                if got[0] is None and self.tell is not None:
                    tell_python("lib" + self.name, got[1], *self.tell)
            if key in self._stamps:
                self._stamped = self._stamps[key]
        return got

    def _load(self, p, *, key=None):
        if not p.is_file():
            return (None, "no native library at %s (make %s-native)"
                    % (p, self.name))
        try:
            lib = ctypes.CDLL(str(p))
            pre = self.name
            getattr(lib, pre + "_abi").restype = ctypes.c_uint32
            getattr(lib, pre + "_ref_sha").argtypes = [ctypes.c_char_p]
            stale = None
            src_fn = getattr(lib, pre + "_src_hash", None)
            if src_fn is not None:
                # a crate whose build.rs hashes its sources (stallwalk)
                src_fn.argtypes = [ctypes.c_char_p]
                src_fn.restype = None
                src_buf = ctypes.create_string_buffer(65)
                src_fn(src_buf)
                built_hash = src_buf.value.decode("ascii", errors="replace")
                want_hash = src_hash(self.crate)
                if want_hash is not None and built_hash != want_hash:
                    stale = ("native library built from another source tree "
                             "(another lib.rs) than %s (make %s-native)"
                             % (self.crate / "src", self.name))
            else:
                # a one-file crate that embeds its lib.rs and has no build.rs
                src_fn = getattr(lib, pre + "_src")
                src_fn.restype = ctypes.POINTER(ctypes.c_uint8)
                src_fn.argtypes = [ctypes.POINTER(ctypes.c_size_t)]
                n_src = ctypes.c_size_t()
                built = ctypes.string_at(src_fn(ctypes.byref(n_src)), n_src.value)
                here = self.crate / "src" / "lib.rs"
                if here.is_file() and here.read_bytes() != built:
                    stale = ("native library built from another lib.rs than "
                             "%s (make %s-native)" % (here, self.name))
            buf = ctypes.create_string_buffer(65)
            getattr(lib, pre + "_ref_sha")(buf)
            sha = buf.value.decode()
            objs = self._objs()
            want = self.ref_sha(objs)
            abi = getattr(lib, pre + "_abi")()
            if stale:
                return (None, stale)
            if abi != self.abi:
                return (None, "native library ABI %d, this module %d"
                        % (abi, self.abi))
            if want is None:
                return (None, "patched: a ported object is a wrapper, not the "
                        "module's own, or its source is unreadable")
            if sha != want:
                return (None, "native library ported from %s, the Python walk "
                        "is %s (port the change, then --write)"
                        % (sha[:12], want[:12]))
            stamped = tuple(
                (mod, {n: _snap(o) for n, o in os_.items()}) for mod, os_ in objs)
            if key is not None:
                self._stamps[key] = stamped
            self._stamped = stamped
            return (lib, None)
        except Exception as e:  # noqa: BLE001 -- any failure: Python runs
            return (None, "native library failed to load: %s: %s"
                    % (type(e).__name__, e))

    def live_ok(self):
        stamped = self._stamps.get(self._key(), self._stamped)
        if len(stamped) != len(self.parts):
            return False
        for (mod, snaps), (m, _ns) in zip(stamped, self.parts):
            if mod is not m():
                return False
            for n, (o, attrs, fns) in snaps.items():
                cur = _attr(mod, n, None)
                if cur is not o:
                    return False
                if attrs is None:
                    if _fn_state(cur) != fns:
                        return False
                    continue
                now = vars(cur)
                if now.keys() != attrs.keys() or any(now[k] is not v
                                                     for k, v in attrs.items()):
                    return False
                if any(_fn_state(now[k]) != st for k, st in fns.items()):
                    return False
        return True


class Stats:
    """Per call site: answered calls and refusals by reason."""

    def __init__(self, name, expected=()):
        self.name = name
        self.expected = tuple(expected)  # prefixes of refusals by design
        self.sites = collections.defaultdict(collections.Counter)
        self._told = set()

    def expected_refusal(self, why):
        return any(why.startswith(p) for p in self.expected)

    def note(self, mode_, site, why):
        c = self.sites[site]
        if why is None:
            c["answered"] += 1
            return
        c["refused"] += 1
        c["refused: " + why[:80]] += 1
        if not mode_.startswith("shadow"):
            return
        if why not in self._told:
            self._told.add(why)
            print("%s shadow: the native walk did not run (%s): %s"
                  % (self.name, site, why), file=sys.stderr)
        if mode_ == "shadow-strict" and not self.expected_refusal(why):
            raise AssertionError("%s shadow-strict: the native walk should have "
                                 "run (%s): %s" % (self.name, site, why))

    def unanswered(self, sites=None):
        return sorted(s for s, c in self.sites.items()
                      if (sites is None or s in sites)
                      and c["answered"] + c["refused"] and not c["answered"])

    def answered(self, site):
        return self.sites[site]["answered"]


def records_equal(a, b):
    """Every field of every record, in order, types included (nested too)."""
    def canon(x):
        if isinstance(x, tuple):
            return (type(x), tuple(canon(y) for y in x))
        return (type(x), x)
    return [canon(h) for h in a] == [canon(h) for h in b]


def save_repro(prefix, inputs):
    """Pickle a call's inputs under $TMPDIR; the path, or None."""
    d = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
    h = hashlib.sha1(repr(inputs)[:4000].encode()).hexdigest()[:12]
    p = d / ("%s_mismatch_%s.pkl" % (prefix, h))
    try:
        with open(p, "wb") as f:
            pickle.dump(inputs, f)
    except Exception:  # noqa: BLE001 -- a repro is best effort
        return None
    return p
