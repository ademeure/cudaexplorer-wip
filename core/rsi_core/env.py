"""The env registry (env.tsv): the names rsi_core reads, then one generated row per name the repo's
product code reads (core/tests/gen_env_tsv.py). ``python3 -m rsi_core env [--unit U]``."""
from __future__ import annotations

import functools
import os
import threading
from typing import Dict, NamedTuple, Optional

__all__ = ["Var", "registry", "get"]

_TSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "env.tsv")


class Var(NamedTuple):
    name: str
    unit: str
    default: str
    doc: str
    #: a person's process gets this name from its serve
    personal: bool = False


@functools.lru_cache(maxsize=1)
def registry() -> Dict[str, Var]:
    """{name: Var} from env.tsv (tab-separated: name unit default doc, then ``personal`` for a name
    a person's process gets)."""
    out: Dict[str, Var] = {}
    with open(_TSV, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) not in (4, 5) or parts[4:] not in ([], ["personal"]):
                raise ValueError(f"{_TSV}: expected 4 tab-separated fields and an optional "
                                 f"'personal': {line!r}")
            out[parts[0]] = Var(*parts[:4], personal=len(parts) == 5)
    return out


def get(name: str, default: Optional[str] = None) -> Optional[str]:
    """``os.environ[name]`` for a registered name (empty reads as unset); KeyError for an unknown
    one."""
    if name not in registry():
        raise KeyError(f"{name} is not in rsi_core/env.tsv; add a row for it")
    v = os.environ.get(name)
    return v if v is not None and v.strip() else default



#: The walks of one scan call (_scan): {id(node): (node, its walk)}, kept only while that call runs, so a
#: caller's tree changed between calls is walked again. A node is held with its walk, so its id stays its own.
#: A scan called from inside a scan shares its walks, so a tree changed in the middle of one is not walked
#: again; nothing does that (round 2).
_ENV_SCAN_MEMO = threading.local()


def _scan(fn):
    """Give ``fn`` and the calls it makes one walk memo, dropped when it returns."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        if getattr(_ENV_SCAN_MEMO, "walks", None) is not None:
            return fn(*args, **kwargs)
        _ENV_SCAN_MEMO.walks = {}
        try:
            return fn(*args, **kwargs)
        finally:
            _ENV_SCAN_MEMO.walks = None
    return run


def _is_environ(node) -> bool:
    import ast
    if isinstance(node, ast.IfExp):
        return _is_environ(node.body) or _is_environ(node.orelse)
    if isinstance(node, ast.BoolOp):
        return any(_is_environ(v) for v in node.values)
    return ((isinstance(node, ast.Attribute) and node.attr == "environ")
            or (isinstance(node, ast.Name) and node.id == "environ"))


def _str_const(node):
    import ast
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def env_name_of(node) -> Optional[str]:
    """The literal environment name an AST node reads, or None: ``os.environ.get("X")``,
    ``.setdefault``/``.pop``, ``os.getenv("X")`` (each also with ``key="X"``),
    ``os.environ["X"]`` and ``"X" in os.environ``."""
    return _str_const(_name_arg(node))


@_scan
def literal_reads(src: str, *, tree=None) -> list:
    """[(name, line)] of every literal environment read in ``src``, in source order; [] for a file
    that does not parse."""
    import ast
    if "environ" not in src and "getenv" not in src:
        return []
    if tree is None:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return []
    if not _env_facts(tree)[0]:
        return []       # "environ" or "getenv" only in a string or a comment
    out = [(name, node.lineno) for node in _reads(tree) if (name := env_name_of(node))]
    return sorted(out + indirect_reads(tree), key=lambda r: r[1])


def _is_getenv(node) -> bool:
    import ast
    return (isinstance(node, ast.Attribute) and node.attr == "getenv") or \
        (isinstance(node, ast.Name) and node.id == "getenv")


def _may_be_getenv(node, names=()) -> bool:
    """Whether ``node`` may be getenv: getenv itself or one of ``names`` (a scope's names bound to
    getenv), looking through ``or`` and ``if`` as _is_environ does, so ``(os.getenv or f)("X")`` is a
    read."""
    import ast
    if isinstance(node, ast.IfExp):
        return _may_be_getenv(node.body, names) or _may_be_getenv(node.orelse, names)
    if isinstance(node, ast.BoolOp):
        return any(_may_be_getenv(v, names) for v in node.values)
    return _is_getenv(node) or isinstance(node, ast.Name) and node.id in names


def _call_name_arg(call):
    """The name a read call is handed: its first argument, else its ``key=``."""
    return call.args[0] if call.args else next(
        (k.value for k in call.keywords if k.arg == "key"), None)


def _name_arg(node, receiver=_is_environ, *, getenv=True):
    import ast
    if isinstance(node, ast.Call):
        f = node.func
        reads = (isinstance(f, ast.Attribute) and f.attr in ("get", "setdefault", "pop")
                 and receiver(f.value)) or (getenv and _may_be_getenv(f))
        if not reads:
            return None
        return _call_name_arg(node)
    if isinstance(node, ast.Subscript) and receiver(node.value):
        return node.slice
    if isinstance(node, ast.Compare) and len(node.ops) == 1 \
            and isinstance(node.ops[0], (ast.In, ast.NotIn)) \
            and receiver(node.comparators[0]):
        return node.left
    return None


_SCOPES = ("FunctionDef", "AsyncFunctionDef", "Lambda")


def _walk(node) -> list:
    """ast.walk(node) as a list, walked once per scan call: the scan reads each module and each of
    its functions several times (literal reads, constants, aliases, helpers, loops), and the walks
    were most of its cost."""
    import ast
    memo = getattr(_ENV_SCAN_MEMO, "walks", None)
    if memo is None:
        return list(ast.walk(node))
    if id(node) not in memo:
        memo[id(node)] = (node, list(ast.walk(node)))
    return memo[id(node)][1]


def _reads(node) -> list:
    """The nodes of _walk(node) that can read the environment (_name_arg's shapes: a call, a
    subscript, a comparison)."""
    import ast
    memo = getattr(_ENV_SCAN_MEMO, "walks", None)
    key = ("reads", id(node))
    if memo is not None and key in memo:
        return memo[key][1]
    out = [n for n in _walk(node) if isinstance(n, (ast.Call, ast.Subscript, ast.Compare))]
    if memo is not None:
        memo[key] = (node, out)
    return out


def _plain_environ(node) -> bool:
    import ast
    return (isinstance(node, ast.Attribute) and node.attr == "environ") or \
        (isinstance(node, ast.Name) and node.id == "environ")


def _env_facts(node) -> tuple:
    """``(names os.environ or getenv, may hold an alias)`` of ``node``, from its _walk. Without the
    first nothing in it reads the environment. Without the second _environ_aliases finds nothing:
    every environ is the receiver of ``.get``, ``.setdefault``, ``.pop``, ``[]`` or ``in``, every
    getenv is called, and no import renames either, so no binding, return, default or argument
    holds the environment or getenv, and with no alias and no environment-returning function every
    alias predicate is false. Memoized like _reads."""
    import ast
    memo = getattr(_ENV_SCAN_MEMO, "walks", None)
    key = ("facts", id(node))
    if memo is not None and key in memo:
        return memo[key][1]
    named, renamed, environs, receivers, getenvs, calls = False, False, 0, 0, 0, 0
    for n in _walk(node):
        if isinstance(n, ast.Name) and n.id in ("environ", "getenv") or \
                isinstance(n, ast.Attribute) and n.attr in ("environ", "getenv"):
            named = True
            environs += _plain_environ(n)
            getenvs += _is_getenv(n)
        elif isinstance(n, ast.alias) and n.name in ("environ", "getenv"):
            named = True
            renamed = renamed or n.asname is not None
        elif isinstance(n, ast.Call):
            f = n.func
            receivers += isinstance(f, ast.Attribute) and f.attr in ("get", "setdefault", "pop") \
                and _plain_environ(f.value)
            calls += _is_getenv(f)
        elif isinstance(n, ast.Subscript):
            receivers += _plain_environ(n.value)
        elif isinstance(n, ast.Compare):
            receivers += len(n.ops) == 1 and isinstance(n.ops[0], (ast.In, ast.NotIn)) \
                and _plain_environ(n.comparators[0])
    out = (named, renamed or environs > receivers or getenvs > calls)
    if memo is not None:
        memo[key] = (node, out)
    return out


def _own_nodes(scope):
    stack = [scope.body] if type(scope).__name__ == "Lambda" else list(scope.body)
    import ast
    while stack:
        n = stack.pop()
        yield n
        if type(n).__name__ not in _SCOPES:
            stack.extend(ast.iter_child_nodes(n))
        else:
            stack.extend(getattr(n, "decorator_list", ()))
            stack.extend(n.args.defaults)
            stack.extend(d for d in n.args.kw_defaults if d is not None)


def _local_names(fn, own) -> set:
    """The names ``fn`` binds of its own; ``own`` is its _own_nodes."""
    import ast
    a = fn.args
    out = {p.arg for p in a.posonlyargs + a.args + a.kwonlyargs}
    out |= {p.arg for p in (a.vararg, a.kwarg) if p is not None}
    if type(fn).__name__ == "Lambda":
        return out
    free = set()
    for n in own:
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            free.update(n.names)
        elif isinstance(n, ast.alias):
            out.add((n.asname or n.name).split(".")[0])
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n is not fn:
            out.add(n.name)
    return out - free


def _environ_aliases(tree):
    """Environment-returning functions and aliases followed to a fixed point (calls, bindings,
    defaults, parameters passed the environment or getenv). Each scope is walked once, up front: the
    rounds of the fixed point then reread only what a round can change. The scan errs towards
    a read rather than match Python's binding rules: a parameter that one call hands the environment
    or getenv holds it in every call; a call of a module function's name is taken for that function
    even where the caller binds the name itself; a keyword is taken for a name of its own in the
    function, even one no parameter has, so a local of the keyword's name holds what it passes (a
    value read out of ``**kw`` under another name is not followed); and a bare name environ or getenv
    is taken for os.environ or os.getenv, as the direct rule takes it."""
    import ast
    if not _env_facts(tree)[1]:
        return set(), {}    # nothing but direct reads: no alias to follow
    fns: set = set()
    params: dict = {}                     # module-level function name -> {param passed the environment}
    getenv_params: dict = {}              # module-level function name -> {param passed getenv}
    top = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

    def like(node, names) -> bool:
        if isinstance(node, ast.IfExp):
            return like(node.body, names) or like(node.orelse, names)
        if isinstance(node, ast.BoolOp):
            return any(like(v, names) for v in node.values)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return node.func.id in fns
        if isinstance(node, ast.Name) and node.id in names:
            return True
        return _is_environ(node)

    class Scope:
        """What one round reads of a scope, from one walk of its own nodes."""
        def __init__(self, node):
            self.node, self.own = node, list(_own_nodes(node))
            self.inner = [n for n in self.own if type(n).__name__ in _SCOPES]
            self.binds = [n for n in self.own if isinstance(n, (ast.Assign, ast.AnnAssign))
                          and n.value is not None]
            self.calls = [n for n in self.own if isinstance(n, ast.Call)
                          and isinstance(n.func, ast.Name) and n.func.id in top]
            self.returns = [n.value for n in self.own if isinstance(n, ast.Return) and n.value is not None]
            # ``from os import environ as E`` and ``from os import getenv as G``, not ``from .os``
            self.renames = [(a.name, a.asname) for n in self.own
                            if isinstance(n, ast.ImportFrom) and n.module == "os" and n.level == 0
                            for a in n.names
                            if a.name in ("environ", "getenv") and a.asname is not None]
            self.local, self.defaults, self.top = set(), [], None
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                self.local = _local_names(node, self.own)  # a parameter or local shadows the alias
                a = node.args
                pos = a.posonlyargs + a.args
                self.defaults = list(zip(pos[len(pos) - len(a.defaults):], a.defaults)) + \
                    [(p, d) for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
                # (no dict .get here or below: api-check's facts-version digest
                #  reads every co_name as this module's global, and get() is one)
                if not isinstance(node, ast.Lambda) and node.name in top and top[node.name] is node:
                    self.top = node.name

    walked = {}

    def walk(node):
        walked[node] = sc = Scope(node)
        for n in sc.inner:
            walk(n)
    walk(tree)

    def bound(sc, inherited, inherited_getenvs) -> tuple:
        """(the names holding the environment, the names bound to getenv) in scope ``sc``. A default
        is evaluated in the enclosing scope, so it is judged by the inherited names."""
        names = set(inherited) - sc.local
        getenvs = set(inherited_getenvs) - sc.local
        for name, asname in sc.renames:
            (names if name == "environ" else getenvs).add(asname)
        names |= {p.arg for p, d in sc.defaults if like(d, inherited)}
        getenvs |= {p.arg for p, d in sc.defaults if _may_be_getenv(d, inherited_getenvs)}
        if sc.top is not None and sc.top in params:
            names |= params[sc.top]
        if sc.top is not None and sc.top in getenv_params:
            getenvs |= getenv_params[sc.top]
        while True:
            k = len(names) + len(getenvs)
            for b in sc.binds:
                targets = [t.id for t in (b.targets if isinstance(b, ast.Assign) else [b.target])
                           if isinstance(t, ast.Name)]
                # ``G or E`` may be either, so its target joins both
                if like(b.value, names):
                    names.update(t for t in targets if t != "environ")
                if _may_be_getenv(b.value, getenvs):
                    getenvs.update(targets)
            if len(names) + len(getenvs) == k:
                return names, getenvs

    def scopes() -> tuple:
        out, getenvs_of = {}, {}

        def visit(node, inherited, inherited_getenvs):
            out[node], getenvs_of[node] = bound(walked[node], inherited, inherited_getenvs)
            for n in walked[node].inner:
                visit(n, out[node], getenvs_of[node])
        visit(tree, set(), set())
        return out, getenvs_of

    def size() -> tuple:
        return len(fns), sum(map(len, params.values())), sum(map(len, getenv_params.values()))

    while True:
        state = size()
        names_of, getenvs_of = scopes()
        for name, fn in top.items():
            nm = names_of[fn]
            if name not in fns and any(like(r, nm) for r in walked[fn].returns):
                fns.add(name)
        for scope, nm in names_of.items():
            for c in walked[scope].calls:
                fa = top[c.func.id].args
                pos = [p.arg for p in fa.posonlyargs + fa.args]
                handed = [(pos[i], v) for i, v in enumerate(c.args) if i < len(pos)] + \
                    [(kw.arg, kw.value) for kw in c.keywords if kw.arg]
                for param, v in handed:
                    if like(v, nm):
                        params.setdefault(c.func.id, set()).add(param)
                    if _may_be_getenv(v, getenvs_of[scope]):     # f(os.getenv), the reported case
                        getenv_params.setdefault(c.func.id, set()).add(param)
        if size() == state:
            break
    scope_of = {}
    for scope, nm in names_of.items():
        pred = (lambda nm: lambda x: like(x, nm))(nm)
        pred.getenvs = getenvs_of[scope]    # the scope's names bound to getenv (_alias_name_arg)
        for n in walked[scope].own:
            scope_of[n] = pred
    return fns, scope_of


def _alias_name_arg(node, like):
    """The name argument of a read through an alias: ``.get``, ``[]`` or ``in`` of a value ``like``
    says holds the environment, or a call of what may be a name bound to getenv (``like.getenvs``),
    looking through ``or`` and ``if``. A plain environ or getenv, alone or in an ``or`` or ``if``, is
    a direct read, which _name_arg finds."""
    import ast
    if isinstance(node, ast.Call) and not _may_be_getenv(node.func) \
            and _may_be_getenv(node.func, like.getenvs):
        return _call_name_arg(node)
    return _name_arg(node, lambda value: not _is_environ(value) and like(value),
                     getenv=False)


def _str_consts(node) -> list:
    """The strings a literal tuple, list or set holds, or [] for anything else."""
    import ast
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [v for e in node.elts if (v := _str_const(e))]
    return []


def indirect_reads(tree, aliases=None) -> list:
    """[(name, line)] of env reads through a name rather than a literal: a module-level constant, a
    function reading its parameter, or an environment alias. Each is a real knob. ``aliases`` is
    _environ_aliases(tree) when the caller has it already."""
    import ast
    consts = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            v = _str_const(node.value) if node.value is not None else None
            for t in targets:
                if isinstance(t, ast.Name) and v:
                    consts[t.id] = v
    out = []
    readers = {}                               # function name -> {param index}
    for node in _reads(tree):
        arg = _name_arg(node)
        if isinstance(arg, ast.Name) and arg.id in consts:
            out.append((consts[arg.id], node.lineno))
    _fns, scope_of = aliases if aliases is not None else _environ_aliases(tree)
    if scope_of:
        for node in _reads(tree):
            like = scope_of[node] if node in scope_of else None
            arg = _alias_name_arg(node, like) if like else None
            v = _str_const(arg) if arg is not None else None
            if v is None and isinstance(arg, ast.Name) and arg.id in consts:
                v = consts[arg.id]
            if v:
                out.append((v, node.lineno))
    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
        for node in _reads(fn):
            arg = _name_arg(node)
            if arg is None and node in scope_of:
                arg = _alias_name_arg(node, scope_of[node])   # fill_ctrl: env.get(name)
            if isinstance(arg, ast.Name) and arg.id in params:
                readers.setdefault(fn.name, {})[arg.id] = params.index(arg.id)
    if readers:
        for node in _reads(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in readers):
                continue
            for pname, i in readers[node.func.id].items():
                a = node.args[i] if i < len(node.args) else next(
                    (k.value for k in node.keywords if k.arg == pname), None)
                v = _str_const(a) if a is not None else None
                if v is None and isinstance(a, ast.Name) and a.id in consts:
                    v = consts[a.id]        # (no .get: api-check's version digest
                    #  would take it for this module's get())
                if v:
                    out.append((v, node.lineno))
    return out


def _imports(nodes) -> dict:
    """{local name: (module stem,) for a module, or (module stem, name) for a name from one} of every
    import among ``nodes``, by the last part of each dotted module name."""
    import ast
    out = {}
    for n in nodes:
        if isinstance(n, ast.ImportFrom):
            stem = (n.module or "").rpartition(".")[2]
            for a in n.names:
                # ``from pkg import mod`` binds a module, ``from mod import f`` a function: keep both
                # readings, and the call's shape picks one (_callee)
                out[a.asname or a.name] = (stem, a.name)
        elif isinstance(n, ast.Import):
            for a in n.names:
                out[a.asname or a.name.rpartition(".")[2]] = (a.name.rpartition(".")[2],)
    return out


def _callee(stem: str, imports: dict, call):
    """The (module stem, function) a call names: ``f(...)`` is this module's f unless f was imported,
    and ``m.f(...)`` is module m's; None for any other shape."""
    import ast
    fn = call.func
    if isinstance(fn, ast.Name):
        bound = imports[fn.id] if fn.id in imports else None
        return bound if bound is not None and len(bound) == 2 else (stem, fn.id)
    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in imports:
        return (imports[fn.value.id][-1], fn.attr)
    return None


def _handed(call, params: dict) -> list:
    """[(parameter, argument node)] of the arguments ``call`` passes for ``params`` ({name: index})."""
    out = []
    for pname, i in params.items():
        if i < len(call.args):
            out.append((pname, call.args[i]))
        else:
            out += [(pname, k.value) for k in call.keywords if k.arg == pname]
    return out


def loop_reads(tree, aliases=None) -> list:
    """[(name, line)] of env reads through a loop over names: ``for var in ("A", "B"):
    os.environ.get(var)`` (kerneltools/_cuda_roots.py), a comprehension, or a loop over a
    module-level tuple of names. Only tree_reads, the registry's scan, counts these: literal_reads
    leaves them out, because the SASS editor's verifier identity keys on what it finds."""
    import ast
    groups = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            names = _str_consts(node.value)
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if isinstance(t, ast.Name) and names:
                    groups[t.id] = names
    _fns, scope_of = aliases if aliases is not None else _environ_aliases(tree)
    out = []
    for node in _walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor)):
            loops, body = [(node.target, node.iter)], node.body
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            loops, body = [(g.target, g.iter) for g in node.generators], [node]
        else:
            continue
        for target, it in loops:
            names = _str_consts(it) or (groups[it.id] if isinstance(it, ast.Name) and it.id in groups
                                        else [])
            if not (names and isinstance(target, ast.Name)):
                continue
            for stmt in body:
                for read in ast.walk(stmt):
                    arg = _name_arg(read)
                    if arg is None and read in scope_of:
                        arg = _alias_name_arg(read, scope_of[read])
                    if isinstance(arg, ast.Name) and arg.id == target.id:
                        out += [(name, read.lineno) for name in names]
    return out


@_scan
def source_reads(sources: dict) -> dict:
    """tree_reads over ``sources`` ({path: source text}), parsing only the modules that can read the
    environment: one that names os.environ or getenv, and one that calls an env helper or imports
    one under another name, found to a fixed point. The registry's scan (core/tests/record_goldens.py:env_scan) reads the
    whole tree this way, and most of its files do neither."""
    import ast
    import re

    def parse(text):
        try:
            return ast.parse(text)
        except SyntaxError:
            return None
    trees = {p: tree for p, s in sources.items()
             if ("environ" in s or "getenv" in s) and (tree := parse(s)) is not None}
    aliases = {p: _environ_aliases(tree) for p, tree in trees.items() if _reads_environ(tree)}
    facts, called = {}, set()
    while True:
        names = {fn for _stem, fn in env_helpers(trees, aliases, facts)} - called
        called |= names
        # a call of it, or an import of it under another name, which the module then calls
        call = re.compile(r"\b(?:%s)(?:\s*\(|\s+as\b)" % "|".join(sorted(map(re.escape, names)))) \
            if names else None
        more = {p: tree for p, s in sources.items() if call is not None and p not in trees
                and call.search(s) and (tree := parse(s)) is not None}
        if not more:
            return tree_reads(trees, aliases, facts)
        trees.update(more)


@_scan
def tree_reads(trees: dict, aliases: dict = None, facts: dict = None) -> dict:
    """{path: [(name, line)]} of every environment read in ``trees`` ({path: parsed module}), in
    source order, for the registry and the test that holds a person's environment to its code: each
    module's literal_reads and loop_reads, plus the names it hands a function of its own or an
    imported module that reads the environment through a parameter (env_helpers), which needs the
    whole tree. ``aliases`` and ``facts`` are env_helpers' memos, when the caller holds them."""
    import ast
    if aliases is None:
        aliases = {p: _environ_aliases(tree) for p, tree in trees.items() if _reads_environ(tree)}
    out = {}
    for path, tree in trees.items():
        found = [(name, node.lineno) for node in _reads(tree) if (name := env_name_of(node))]
        if path in aliases:
            found += indirect_reads(tree, aliases[path]) + loop_reads(tree, aliases[path])
        if found:
            out[path] = found
    if facts is None:
        facts = {}
    for path, found in helper_reads(trees, env_helpers(trees, aliases, facts), facts).items():
        # a call of this module's own helper is one of indirect_reads already
        have = set(out[path]) if path in out else set()
        out[path] = (out[path] if path in out else []) + [r for r in found if r not in have]
    return {path: sorted(found, key=lambda r: r[1]) for path, found in out.items()}


def _helper_facts(path: str, tree, scope_of: dict) -> tuple:
    """(``{(stem, function): {parameter: index}}`` of this module's functions that read the
    environment through a parameter, ``[(function, its parameters, callee, {callee's position or
    keyword: parameter})]`` of the calls that hand a parameter on, ``[(callee, call)]`` of every
    call whose callee the module names), from one walk of the module and one of each function."""
    import ast
    from pathlib import PurePath
    nodes = [n for n in _walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))] + \
        [n for n in _reads(tree) if isinstance(n, ast.Call)]
    stem, imports = PurePath(path).stem, _imports(nodes)
    calls = [(to, n) for n in nodes if isinstance(n, ast.Call)
             and (to := _callee(stem, imports, n)) is not None]
    direct, forwards = {}, []
    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
        if not params:
            continue
        key = (stem, fn.name)
        for node in _reads(fn):
            arg = _name_arg(node)
            if arg is None and node in scope_of:
                arg = _alias_name_arg(node, scope_of[node])
            if isinstance(arg, ast.Name) and arg.id in params:
                direct.setdefault(key, {})[arg.id] = params.index(arg.id)
            if isinstance(node, ast.Call):
                to = _callee(stem, imports, node)
                handed = {i: a.id for i, a in enumerate(node.args)
                          if isinstance(a, ast.Name) and a.id in params}
                handed.update({k.arg: k.value.id for k in node.keywords if k.arg
                               and isinstance(k.value, ast.Name) and k.value.id in params})
                if to is not None and to != key and handed:
                    forwards.append((key, params, to, handed))
    return direct, forwards, calls


def env_helpers(trees: dict, aliases: dict = None, facts: dict = None) -> dict:
    """{(module stem, function): {parameter: index}} of the top-level functions in ``trees`` ({path:
    parsed module}) that read the environment through a parameter: directly, or by handing it to
    another such function in their own module or one they import (kerneltools.knobs.env_int, and
    workflow_pool._env_int over it), to a fixed point. ``aliases`` is {path: _environ_aliases(tree)}
    for the modules that name the environment, and ``facts`` {path: _helper_facts}, each when the
    caller holds it already; ``facts`` gains the modules it lacks."""
    if aliases is None:
        aliases = {p: _environ_aliases(tree) for p, tree in trees.items() if _reads_environ(tree)}
    if facts is None:
        facts = {}
    helpers: dict = {}
    forwards = []
    for path, tree in trees.items():
        if path not in facts:
            facts[path] = _helper_facts(path, tree, aliases[path][1] if path in aliases else {})
        direct, more, _calls = facts[path]
        for key, params in direct.items():
            helpers.setdefault(key, {}).update(params)
        forwards += more
    while True:
        grew = False
        for key, params, to, handed in forwards:
            for pname, i in list(helpers[to].items()) if to in helpers else ():
                name = handed[i] if i in handed else (handed[pname] if pname in handed else None)
                if name is not None and name not in helpers.setdefault(key, {}):
                    helpers[key][name] = params.index(name)
                    grew = True
        if not grew:
            return helpers


def _reads_environ(tree) -> bool:
    """Whether a module names os.environ or getenv anywhere: _environ_aliases is costly and finds
    nothing in one that does not."""
    return _env_facts(tree)[0]


def helper_reads(trees: dict, helpers: dict = None, facts: dict = None) -> dict:
    """{path: [(name, line)]} of the environment names each module in ``trees`` hands an env helper
    (env_helpers, over ``trees`` unless given) as a literal or as one of its module's constants.
    ``facts`` is env_helpers' memo."""
    import ast
    if facts is None:
        facts = {}
    if helpers is None:
        helpers = env_helpers(trees, facts=facts)
    out = {}
    for path, tree in trees.items():
        if path not in facts:
            env_helpers({path: tree}, facts=facts)
        consts = {t.id: v for n in tree.body if isinstance(n, ast.Assign)
                  and (v := _str_const(n.value)) for t in n.targets if isinstance(t, ast.Name)}
        found = []
        for to, node in facts[path][2]:
            if to not in helpers:
                continue
            for _p, a in _handed(node, helpers[to]):
                v = _str_const(a)
                if v is None and isinstance(a, ast.Name) and a.id in consts:
                    v = consts[a.id]
                if isinstance(v, str) and v.isidentifier() and v.isupper():   # FOO_BAR, NCU
                    found.append((v, node.lineno))
        if found:
            out[path] = found
    return out

