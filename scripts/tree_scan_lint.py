#!/usr/bin/env python3
"""Refuse a test that reads the repo's own code to check it but lacks ``@pytest.mark.tree_scan``.

Such a test (an import ratchet, a lint as a test, a layer or boundary table, a check that every module is
listed somewhere) lists the tree and reads what it lists instead of importing it. No import edge ties a change
to it, so testing/affected.py's import graph never picks it for the change that breaks it, and when it is slow
the regular tier's sample (rsi_pytest --rotate) runs it in one run of 16. The mark makes make quick run the test
whenever the change reaches its unit, and rsi_pytest's --rotate never leaves out a marked test.

What the lint counts, read from each tracked test file's source:

- a listing: rglob, glob, iterdir or walk on a path, or os.walk, os.listdir, os.scandir, glob.glob or
  glob.iglob, over a path built from the file's own location (``__file__``), from a call named like a repo
  root, or from an imported name such as ROOT, REPO or SRC; or a ``git ls-files`` or ``git grep`` command;
- in a test, or in a function, fixture, decorator or module-level value of the same file that the test uses;
- of code or docs: a ``git`` listing always counts, and any other counts when its pattern or the functions on
  the way name a code or doc suffix (``*.py``, ``.js``, ``.rs``, ``.md``, ...) or parse code (ast.parse,
  tokenize). A listing of fixtures or kernels to test against is a test's input, not a scan of the tree.

The mark is read from the source (tagged_tests): on the test, its class or the module. A test that
lists through another module's helper is invisible here, so mark it by hand. NOT_SCANS names the tests the rules
catch that are not scans of the tree, each with its reason.

    python3 scripts/tree_scan_lint.py              # lint the tree
    python3 scripts/tree_scan_lint.py --selftest   # prove it can FAIL

Exit codes: 0 clean - 1 an unmarked tree scan, or a NOT_SCANS entry that names no test the rules catch - 2 error.
"""
import argparse
import ast
import re
import subprocess
import sys
import warnings
from pathlib import Path

import lint_pool

REPO_ROOT = Path(__file__).resolve().parent.parent
#: Path methods that list a directory (Path.walk is Python 3.12's)
LIST_METHODS = {"rglob", "glob", "iterdir", "walk"}
#: module functions that list a directory
LIST_FUNCS = {("os", "walk"), ("os", "listdir"), ("os", "scandir"), ("glob", "glob"), ("glob", "iglob"),
              ("pkgutil", "walk_packages"), ("pkgutil", "iter_modules")}
#: an imported constant, taken for a repo path when the test lists it (``from kshelpers import WEBUI``)
ANCHOR_NAME = re.compile(r"^_?[A-Z][A-Z0-9_]*$")
#: a call that returns a repo path (``repo_root()``); a ``tmp...`` one is a scratch dir
ANCHOR_CALL = re.compile(r"repo|root", re.I)
#: a code or doc file, as a pattern or a suffix names it
CODE_SUFFIX = re.compile(r"\.(py|pyi|js|mjs|cjs|ts|tsx|rs|sh|bash|md|html|css)$")
#: a file whose text holds none of these lists nothing, so it is not parsed
LISTING_WORDS = re.compile(r"glob\(|iterdir\(|(?<!ast\.)walk\(|listdir\(|scandir\(|walk_packages|iter_modules|"
                           r"ls-files|[\"']grep[\"']|git grep|grep -[a-zA-Z]*[rR]")
#: what parses code, and what lists modules
PARSERS = {("ast", "parse"), ("tokenize", "tokenize"), ("tokenize", "generate_tokens"), ("pkgutil", "walk_packages"),
           ("pkgutil", "iter_modules")}
#: the tests the rules catch that are not scans of the tree: {repo-relative test id: why}
NOT_SCANS: dict = {
    # "extra-tests/<unit>/test_x.py::test_y": "why the rules catch it although it scans no tree",
}


def tracked_test_files(root: Path) -> list[str]:
    """The tracked test files, repo-relative."""
    out = subprocess.run(["git", "ls-files", "-z", "--", "*test_*.py", "*_test.py"], cwd=root,
                         capture_output=True, text=True, check=True).stdout
    return sorted(p for p in out.split("\0") if Path(p).name.startswith("test_") or p.endswith("_test.py"))


def _names(node) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


#: the file's helpers that return a repo path only through a parameter's default (def _src(root=ROOT): return
#: root): {name: (positional parameters in order, the defaulted ones)}. tree_scans sets it for each file.
_RETURNS_DEFAULT: dict = {}


def _anchored(node, anchors: set) -> bool:
    """Does ``node`` build a path from the repo: ``__file__`` (the test's or a package's), an anchor name (a
    module-level path or a local helper that returns one), a repo-root call, or a call that leaves a helper's
    repo-path default in place (_src(), but not _src(tmp_path))?"""
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and (n.id == "__file__" or n.id in anchors):
            return True
        if isinstance(n, ast.Attribute) and n.attr in ("__file__", "__path__"):
            return True
        if isinstance(n, ast.Call):
            name = _call_name(n)
            # make_repo(tmp_path) builds a scratch repo
            if ANCHOR_CALL.search(name) and not name.startswith("tmp") and not _scratch(n):
                return True
            if isinstance(n.func, ast.Name) and name in _RETURNS_DEFAULT:
                order, defaulted = _RETURNS_DEFAULT[name]
                given = set(order[:len(n.args)]) | {k.arg for k in n.keywords}
                if any(isinstance(a, ast.Starred) for a in n.args) or None in given:
                    continue   # an unpacked call: what it gives is unknown, so take the default as given
                if defaulted - given:
                    return True
    return False


def _scratch(node) -> bool:
    """Does ``node`` name a scratch dir (tmp_path, tmpdir, a tmp_ name, pytester)?"""
    return any(isinstance(n, ast.Name) and (n.id.startswith("tmp") or n.id == "pytester") for n in ast.walk(node))


def _strings(node):
    return (n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str))


def _git_lists(call: ast.Call) -> bool:
    """Is ``call`` a command that lists the checkout: git ls-files (git may be a variable), git grep, or a
    recursive grep, and not one run over a scratch dir?"""
    words = list(_strings(call))
    if not any(w in ("ls-files", "grep") or w.startswith(("git ls-files", "git grep", "grep -")) for w in words):
        return False   # most calls: no listing command at all
    recursive = any(re.fullmatch(r"-[a-zA-Z]*[rR][a-zA-Z]*|--recursive", w) for w in words)
    git = "git" in words or any(isinstance(n, ast.Name) and n.id.lower().endswith("git") for n in ast.walk(call))
    lists = "ls-files" in words or ("grep" in words and (git or recursive)) \
        or any(w.startswith(("git ls-files", "git grep")) or re.match(r"grep -[a-zA-Z]*[rR]", w) for w in words)
    return lists and not _scratch(call)


def _bound(target) -> set:
    """The plain names an assignment target binds: ``a`` and ``a, b``, but not ``env["X"]`` or ``self.x``, whose
    object holds more than the value."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_bound(t) for t in target.elts))
    if isinstance(target, ast.Starred):
        return _bound(target.value)
    return set()


def _local_anchors(fn, anchors: set) -> set:
    """``anchors`` and the names a function binds from them (``src = ROOT / "x"``, ``for p in SRC.rglob(...)``)."""
    out = set(anchors)
    binds = []
    for s in ast.walk(fn):
        if isinstance(s, ast.Assign):
            binds.append((s.targets, s.value))
        elif isinstance(s, (ast.AnnAssign, ast.NamedExpr)) and s.value is not None:
            binds.append(([s.target], s.value))
        elif isinstance(s, (ast.For, ast.comprehension)):
            binds.append(([s.target], s.iter))
    for _ in range(4):
        for targets, value in binds:
            if _anchored(value, out):
                out |= set().union(*(_bound(t) for t in targets))
    return out


def _own_returns(fn):
    """The return statements of ``fn`` itself, not of a function or class nested in it."""
    todo = list(ast.iter_child_nodes(fn))
    while todo:
        n = todo.pop()
        if isinstance(n, ast.Return) and n.value is not None:
            yield n
        elif not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            todo += ast.iter_child_nodes(n)


def _repo_defaults(fn, anchors: set) -> set:
    """The parameters of ``fn`` whose default is a repo path (root=ROOT)."""
    a = fn.args
    positional = a.posonlyargs + a.args
    pairs = [*zip(positional[len(positional) - len(a.defaults):], a.defaults), *zip(a.kwonlyargs, a.kw_defaults)]
    return {x.arg for x, d in pairs if d is not None and _anchored(d, anchors)}


def _returns_anchored(fn, anchors: set) -> bool:
    """Does ``fn`` return a repo path whatever it is given?"""
    local = _local_anchors(fn, anchors)
    return any(_anchored(r.value, local) for r in _own_returns(fn))


def _returns_default(fn, anchors: set) -> bool:
    """Does ``fn`` return a repo path when a parameter keeps its repo-path default (def _src(root=ROOT))?"""
    defaults = _repo_defaults(fn, anchors)
    local = _local_anchors(fn, anchors | defaults) if defaults else set()
    return bool(defaults) and any(_anchored(r.value, local) for r in _own_returns(fn))


def _call_name(call: ast.Call) -> str:
    f = call.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


class Lister:
    """A module helper that lists a path it is given (def scan(root): ... root.rglob("*.py")): its positional
    parameters in order, the ones it lists, and those of them whose default is a repo path (tests_dir=TESTS)."""

    def __init__(self, fn, anchors: set, via: dict):
        a = fn.args
        self.order = [x.arg for x in a.posonlyargs + a.args]
        self.listed = {p for p in self.order + [x.arg for x in a.kwonlyargs]
                       if lists_tree(fn, anchors | {p}, via, defaults=False)}
        self.by_default = _repo_defaults(fn, anchors) & self.listed

    def hands_a_repo_path(self, call: ast.Call, anchors: set) -> bool:
        """Does ``call`` give a listed parameter a repo path, by argument or by leaving its repo-path default?"""
        # spread a literal *(a, b) and **{"k": v} over the parameters; an unpacked value it cannot read counts
        # when it holds a repo path at all
        positional, given = [], {}
        for a in call.args:
            if isinstance(a, ast.Starred) and isinstance(a.value, (ast.Tuple, ast.List)):
                positional += a.value.elts
            elif isinstance(a, ast.Starred):
                if _anchored(a.value, anchors):
                    return True
                break   # the positions after it are unknown
            else:
                positional.append(a)
        given = dict(zip(self.order, positional))
        for k in call.keywords:
            if k.arg:
                given[k.arg] = k.value
            elif isinstance(k.value, ast.Dict) and all(isinstance(x, ast.Constant) for x in k.value.keys):
                given.update({x.value: v for x, v in zip(k.value.keys, k.value.values)})
            elif _anchored(k.value, anchors):
                return True
        return any(p in self.listed and _anchored(v, anchors) for p, v in given.items()) \
            or any(p not in given for p in self.by_default)


def _bound_here(node) -> set:
    """The names a function binds itself (its parameters, assignments, loop and import names), which shadow a
    module helper of the same name."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        return set()
    a = node.args
    out = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg] if x is not None}
    todo = list(ast.iter_child_nodes(node))
    while todo:   # its own scope only: a nested function's names shadow nothing here, but its name does
        n = todo.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
            continue
        if isinstance(n, ast.Lambda):
            continue
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {x.asname or x.name.split(".")[0] for x in n.names}
        todo += ast.iter_child_nodes(n)
    return out


def _names_unbound(node, names: set) -> bool:
    """Does ``node`` name one of ``names`` without calling it, where no scope around that reference (``node``'s
    own, or a nested function's) binds the name itself?"""
    called = {id(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}
    todo = [(node, frozenset())]
    while todo:
        n, shadow = todo.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            # its defaults and decorators run in the scope around it (def inner(sources=sources)), its body in its own
            a = n.args
            todo += [(c, shadow) for c in [*a.defaults, *a.kw_defaults, *getattr(n, "decorator_list", [])] if c]
            todo += [(c, shadow | _bound_here(n)) for c in (n.body if isinstance(n.body, list) else [n.body])]
            continue
        if isinstance(n, ast.Name) and n.id in names and n.id not in shadow and id(n) not in called:
            return True
        todo += [(c, shadow) for c in ast.iter_child_nodes(n)]
    return False


def _is_fixture(fn) -> bool:
    """Is ``fn`` decorated as a pytest fixture (@pytest.fixture, @pytest.fixture(...), @fixture)?"""
    for d in fn.decorator_list:
        d = d.func if isinstance(d, ast.Call) else d
        if isinstance(d, ast.Attribute) and d.attr == "fixture" or isinstance(d, ast.Name) and d.id == "fixture":
            return True
    return False


def _parametrized(fn) -> set:
    """The argument names ``fn``'s parametrize marks give, which no fixture fills (an indirect one still runs its
    fixture, so it is not among them)."""
    out = set()
    for d in fn.decorator_list:
        if not (isinstance(d, ast.Call) and _call_name(d).endswith("parametrize")):
            continue
        kw = {k.arg: k.value for k in d.keywords if k.arg}
        names = d.args[0] if d.args else kw.get("argnames")
        if isinstance(names, ast.Constant) and isinstance(names.value, str):
            given = {x.strip() for x in names.value.split(",")}
        elif isinstance(names, (ast.List, ast.Tuple)):
            given = {x.value for x in names.elts if isinstance(x, ast.Constant) and isinstance(x.value, str)}
        else:
            continue
        indirect = kw.get("indirect")
        if isinstance(indirect, ast.Constant) and indirect.value is True:
            continue
        if isinstance(indirect, (ast.List, ast.Tuple)):
            given -= {x.value for x in indirect.elts if isinstance(x, ast.Constant)}
        elif indirect is not None and not (isinstance(indirect, ast.Constant) and indirect.value is False):
            continue   # an indirect value it cannot read: take every name as a fixture
        out |= given
    return out


def lists_tree(node, anchors: set, via: dict | None = None, defaults: bool = True) -> bool:
    """Does ``node`` list the repo: a listing over an anchored path, a git listing, or a call that hands an anchored
    path to one of ``via``, the module's helpers that list what they are given ({name: Lister}, ``scan(HERE)``)?
    A function's parameter with a repo-path default counts as a repo path unless ``defaults`` is off, as it is for
    a module helper, whose calls decide (Lister)."""
    via = via or {}
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        anchors = _local_anchors(node, anchors | (_repo_defaults(node, anchors) if defaults else set()))
    # a listing helper with a repo-path default that is named but not called here (run(sources)) is taken to run
    # with its defaults. That errs on the safe side: map(sources, [tmp_path]) is flagged, since what a callback
    # is given is unknown. A parameter or local of the same name is not the helper.
    defaulted = {name for name, lister in via.items() if lister.by_default}
    if defaulted and _names_unbound(node, defaulted):
        return True
    for n in ast.walk(node):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and (f.value.id, f.attr) in LIST_FUNCS:
            if any(_anchored(a, anchors) for a in n.args):
                return True
        elif isinstance(f, ast.Attribute) and f.attr in LIST_METHODS and _anchored(f.value, anchors):
            return True
        elif isinstance(f, ast.Name) and f.id in via and via[f.id].hands_a_repo_path(n, anchors):
            return True
        if _git_lists(n):
            return True
    return False


def names_code(node) -> bool:
    """Does ``node`` name a code or doc suffix (a pattern such as ``*.py`` or a filter such as ``.endswith(".js")``)?"""
    return any(CODE_SUFFIX.search(s) for s in _strings(node))


def parses_code(node) -> bool:
    """Does ``node`` parse code, or list modules (pkgutil), which are code?"""
    return any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and (n.value.id, n.attr) in PARSERS
               for n in ast.walk(node))


def git_lists(node) -> bool:
    return any(isinstance(n, ast.Call) and _git_lists(n) for n in ast.walk(node))


def tree_scans(source: str) -> list[str] | None:
    """The tests in one test file's source that scan the tree (``name`` or ``Class::name``), or None when the
    file does not parse."""
    _RETURNS_DEFAULT.clear()   # per file: another file's helpers must not decide this one
    if not LISTING_WORDS.search(source):
        return []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # an invalid escape in someone's test is not this lint's finding
            tree = ast.parse(source)
    except SyntaxError:
        return None
    anchors = {a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names
               if ANCHOR_NAME.match(a.asname or a.name)}
    module_values = [(t, n.value) for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value
                     for t in (n.targets if isinstance(n, ast.Assign) else [n.target])]
    helpers = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    # a helper that returns a repo path is an anchor too (def _pkg(): return Path(kernelbox.__file__).parent); one
    # walk of each helper gives the names it uses and whether it names __file__, __path__ or a repo-root call
    refs, direct = {}, set()
    for fn in helpers:
        refs[fn.name] = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Name):
                refs[fn.name].add(n.id)
            elif isinstance(n, ast.Attribute) and n.attr in ("__file__", "__path__") \
                    or isinstance(n, ast.Call) and ANCHOR_CALL.search(_call_name(n)):
                direct.add(fn.name)
    changed = True
    while changed:
        changed = False
        for target, value in module_values:
            if not _bound(target) <= anchors and _anchored(value, anchors):
                anchors |= _bound(target)
                changed = True
        for fn in helpers:
            uses = refs[fn.name] & (anchors | _RETURNS_DEFAULT.keys())   # def _pkg(): return _src() / "pkg"
            if fn.name not in anchors and (fn.name in direct or uses or "__file__" in refs[fn.name]) \
                    and _returns_anchored(fn, anchors):
                anchors.add(fn.name)
                changed = True
            # a helper that returns its repo-path default anchors a call that leaves it (SRC = _src())
            elif fn.name not in anchors and fn.name not in _RETURNS_DEFAULT and _returns_default(fn, anchors):
                a = fn.args
                _RETURNS_DEFAULT[fn.name] = ([x.arg for x in a.posonlyargs + a.args], _repo_defaults(fn, anchors))
                changed = True
    # a node whose lines hold no listing word lists nothing: most functions are never walked for a listing
    words = [0]
    for line in source.splitlines():
        words.append(words[-1] + bool(LISTING_WORDS.search(line)))
    may_list = lambda node: words[min(node.end_lineno, len(words) - 1)] > words[node.lineno - 1]
    # the helpers that list whatever path they are given (def scan(root): ... root.rglob("*.py"))
    # a test is no helper: pytest runs it with its defaults, whatever another test passes it. A helper that hands
    # its parameter to a listing helper (def a(root=ROOT): return scan(root)) lists it too, so look again until
    # no new one turns up.
    via, new = {}, None
    while new is None or new:
        last, new = new, {}
        for fn in helpers:
            # the first round looks at helpers with a listing word, each later one at those that call a helper
            # the round before it found
            if fn.name in via or fn.name.startswith("test") or not (
                    may_list(fn) if last is None else refs[fn.name] & last.keys()):
                continue
            params = {x.arg for x in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
            if lists_tree(fn, anchors, via, defaults=False) or not lists_tree(fn, anchors | params, via,
                                                                               defaults=False):
                continue
            lister = Lister(fn, anchors, via)
            if lister.listed:
                new[fn.name] = lister
        via.update(new)
    # each function and module-level value: (its nodes, the names it uses)
    units = {}
    for target, value in module_values:
        for name in _names(target):
            units[name] = ([value], _names(value))
    tests, classes = [], {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    funcs = [(None, n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    funcs += [(c, m) for c in classes.values() for m in c.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for cls, fn in funcs:
        key = f"{cls.name}.{fn.name}" if cls else fn.name
        parts = [fn, *fn.decorator_list] + ([*cls.decorator_list] if cls else [])
        own = refs[fn.name] if cls is None else _names(fn)   # a module helper's names, from the walk above
        used = own.union(*(_names(p) for p in parts[1:])) | {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        if cls:   # self.helper() and cls.helper()
            used |= {f"{cls.name}.{n.attr}" for n in ast.walk(fn) if isinstance(n, ast.Attribute)
                     and isinstance(n.value, ast.Name) and n.value.id in ("self", "cls")}
        units[key] = (parts, used)
        if fn.name.startswith("test") and (cls is None or cls.name.startswith("Test") or cls.bases):
            tests.append((key, f"{cls.name}::{fn.name}" if cls else fn.name))
    lists, code = {}, {}   # memo per unit
    # the listing fixtures with a repo-path default, which pytest runs with that default for whatever asks for them
    fixtures = {fn.name for fn in helpers if _is_fixture(fn)}
    default_fixtures = {name for name, lister in via.items() if lister.by_default and name in fixtures}
    out = []
    for key, test_id in tests:
        seen, todo = set(), [key]
        while todo:
            k = todo.pop()
            if k not in seen and k in units:
                seen.add(k)
                todo += [n for n in units[k][1] if n in units]
        for k in seen - set(lists):
            hands_on = bool(units[k][1] & via.keys())   # its lines may hold no listing word: scan(HERE)
            lists[k] = any((hands_on or may_list(p)) and lists_tree(p, anchors, via, defaults=k not in via)
                           for p in units[k][0])
            # a fixture pytest hands to a test or a fixture runs with its defaults: def sources(root=ROOT)
            fn = units[k][0][0]
            if not lists[k] and default_fixtures and isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and (fn.name.startswith("test") or fn.name in fixtures):
                asks = {a.arg for a in fn.args.args + fn.args.kwonlyargs} - _parametrized(fn)
                lists[k] = bool(asks & default_fixtures)
        listers = {k for k in seen if lists[k]}
        if not listers:
            continue
        listers |= seen & via.keys()   # a helper handed a repo path lists it, and picks its suffix
        # the lister picks code (its pattern or filter names a suffix, or it parses or git-lists), or the test
        # parses what it was given: a fixture that lists the web UI to serve it, in a test that names a .js file,
        # is the test's setup, not a scan
        for k in listers - set(code):
            code[k] = any(names_code(p) or parses_code(p) or git_lists(p) for p in units[k][0])
        if any(code[k] for k in listers) or any(parses_code(p) for p in units[key][0]):
            out.append(test_id)
    return out


MARK = "tree_scan"


def _marks_tree_scan(node) -> bool:
    """``pytest.mark.tree_scan`` or ``mark.tree_scan`` (``from pytest import mark``), called or not."""
    if isinstance(node, ast.Call):
        node = node.func
    if not (isinstance(node, ast.Attribute) and node.attr == MARK):
        return False
    v = node.value
    return (isinstance(v, ast.Attribute) and v.attr == "mark") or (isinstance(v, ast.Name) and v.id == "mark")


def _pytestmark(body) -> bool:
    for node in body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark"
                                                for t in node.targets):
            vals = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
            if any(_marks_tree_scan(v) for v in vals):
                return True
    return False


def tagged_tests(source: str) -> list[str] | None:
    """What the mark tags in one test file, read from its source: ``""`` for the whole module
    (``pytestmark``), ``Class`` for a class, ``Class::method`` for a method and ``name`` for a
    function; None when the file does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    if _pytestmark(tree.body):
        return [""]
    out = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            if any(_marks_tree_scan(d) for d in node.decorator_list) or _pytestmark(node.body):
                out.append(node.name)
                continue
            out += [f"{node.name}::{m.name}" for m in node.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and any(_marks_tree_scan(d) for d in m.decorator_list)]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and any(_marks_tree_scan(d) for d in node.decorator_list):
            out.append(node.name)
    return out


def marked(test_id: str, tagged: list[str]) -> bool:
    """Is ``test_id`` (``name`` or ``Class::name``) under the mark, by tagged_tests's answer for its file?"""
    return "" in tagged or test_id in tagged or test_id.split("::")[0] in tagged


def _scan_test_file(path: Path):
    """``(tree_scans, tagged tests)`` of one test file, or None when it cannot be read."""
    try:
        source = path.read_text(errors="replace")
    except OSError:
        return None
    scans = tree_scans(source)
    return scans, (tagged_tests(source) or []) if scans else []


def findings(root: Path) -> list[str]:
    out, caught = [], set()
    rels = tracked_test_files(root)
    scanned_all = lint_pool.scan_all(_scan_test_file, [root / rel for rel in rels])
    for rel, scanned in zip(rels, scanned_all):
        if scanned is None:
            continue
        scans, tagged = scanned
        if scans is None:
            out.append(f"{rel}: does not parse, so the lint cannot tell whether it scans the tree")
            continue
        for t in scans:
            test_id = f"{rel}::{t}"
            if test_id in NOT_SCANS:
                caught.add(test_id)
            elif not marked(t, tagged):
                out.append(f"{test_id}: reads the tree it checks but has no @pytest.mark.tree_scan")
    out += [f"{t}: in NOT_SCANS, but the rules catch no such test (remove the entry)" for t in NOT_SCANS
            if t not in caught]
    return out


SELFTEST = [
    # (source, the tests it must flag)
    ('from pathlib import Path\nSRC = Path(__file__).parent / "src"\n'
     'def test_a():\n    assert not [p for p in SRC.rglob("*.py") if "x" in p.read_text()]\n', ["test_a"]),
    ('import os\nHERE = os.path.dirname(__file__)\ndef _files():\n    for d, _, fs in os.walk(HERE):\n'
     '        yield from (f for f in fs if f.endswith(".py"))\ndef test_b():\n    assert list(_files())\n', ["test_b"]),
    ('import subprocess\ndef test_c():\n    subprocess.run(["git", "ls-files", "-z"], check=True)\n', ["test_c"]),
    ('import ast\nfrom conftest import ROOT\nFILES = sorted(ROOT.glob("**/*"))\nclass TestD:\n'
     '    def test_d(self):\n        assert all(ast.parse(f.read_text()) for f in FILES)\n', ["TestD::test_d"]),
    ('import pytest\nfrom pathlib import Path\nSRC = Path(__file__).parent\n@pytest.mark.tree_scan\n'
     'def test_e():\n    assert list(SRC.rglob("*.py"))\n', []),
    ('import pathlib\nimport kernelbox\ndef _pkg():\n    return pathlib.Path(kernelbox.__file__).parent\n'
     'def test_h():\n    assert not [p for p in _pkg().glob("*.py") if "x" in p.read_text()]\n', ["test_h"]),
    ('from pathlib import Path\nCSS = sorted((Path(__file__).parent / "webui").glob("*.css"))\n'
     'def test_i():\n    assert not [p for p in CSS if "#" in p.read_text()]\n', ["test_i"]),
    ('import subprocess\nfrom pathlib import Path\nTOOLS = Path(__file__).parent\ngit = "git"\n'
     'def test_j():\n    subprocess.run([git, "-C", TOOLS, "ls-files"], check=True)\n', ["test_j"]),
    ('import subprocess\nfrom pathlib import Path\nSRC = Path(__file__).parents[1] / "src"\n'
     'def test_k():\n    assert subprocess.run(["grep", "-rn", "secret", SRC]).returncode == 1\n', ["test_k"]),
    ('import pkgutil\nimport kernelbox\n'
     'def test_l():\n    assert "keepwarm" not in [m.name for m in pkgutil.walk_packages(kernelbox.__path__)]\n', ["test_l"]),
    ('from kshelpers import WEBUI\n'
     'def test_o():\n    assert not [p for p in WEBUI.glob("*.js") if "api/x" in p.read_text()]\n', ["test_o"]),
    ('from pathlib import Path\nHERE = Path(__file__).parent\ndef scan(root):\n'
     '    return [p for p in root.rglob("*.py") if "/home/" in p.read_text()]\n'
     'def test_p():\n    assert scan(HERE) == []\n', ["test_p"]),
    ('from pathlib import Path\nTESTS = Path(__file__).parent\ndef census(tests_dir=TESTS):\n'
     '    return sorted(tests_dir.glob("test_*.py"))\n'
     'def test_q():\n    assert census()\n', ["test_q"]),
    ('from conftest import repo_root\ndef _src():\n    return repo_root() / "src"\n'
     'def test_s():\n    assert not [p for p in _src().rglob("*.py") if "x" in p.read_text()]\n', ["test_s"]),
    ('import shutil, subprocess\ngit = shutil.which("git")\n'
     'def test_t():\n    assert subprocess.run([git, "grep", "-n", "secret"]).returncode == 1\n', ["test_t"]),
    ('import pytest\nfrom pathlib import Path\nROOT = Path(__file__).parent\n@pytest.fixture\n'
     'def sources(root=ROOT):\n    return [p for p in root.rglob("*.py")]\n'
     'def test_z1(sources):\n    assert not [p for p in sources if "x" in p.read_text()]\n', ["test_z1"]),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef _src(root=ROOT):\n    return root / "src"\n'
     'def test_z2():\n    assert not [p for p in _src().rglob("*.py") if "x" in p.read_text()]\n', ["test_z2"]),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef sources(root):\n'
     '    return [p for p in root.rglob("*.py")]\n'
     'def test_z3():\n    assert sources(*(ROOT,))\n'
     'def test_z4():\n    assert sources(**{"root": ROOT})\n', ["test_z3", "test_z4"]),
    ('from pathlib import Path\nTESTS = Path(__file__).parent\nclass TestA:\n'
     '    def _mods(self, d=TESTS):\n        return sorted(d.glob("test_*.py"))\n'
     '    def test_z5(self):\n        assert self._mods()\n', ["TestA::test_z5"]),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef test_z6(root=ROOT):\n'
     '    assert not [p for p in root.rglob("*.py") if "x" in p.read_text()]\n'
     'def test_z7(tmp_path):\n    test_z6(tmp_path)\n', ["test_z6", "test_z7"]),   # a test reaches what it calls
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef sources(root=ROOT):\n'
     '    return [p for p in root.rglob("*.py")]\n'
     'def run(f):\n    return f()\n'
     'def test_z11(tmp_path):\n    assert sources(tmp_path) == []\n'
     'def test_z12():\n    assert not [p for p in run(sources) if "x" in p.read_text()]\n', ["test_z12"]),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef scan(root):\n'
     '    return [p for p in root.rglob("*.py")]\n'
     'def a(root=ROOT):\n    return scan(root)\n'
     'def test_z13(tmp_path):\n    assert a(tmp_path) == []\n'
     'def test_z14():\n    assert not [p for p in a() if "x" in p.read_text()]\n', ["test_z14"]),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef source(base=ROOT):\n    return base\n'
     'SRC = source()\ndef test_z16():\n    assert not [p for p in SRC.rglob("*.py") if "x" in p.read_text()]\n',
     ["test_z16"]),
    # a scratch dir and a fixture folder are not the tree
    ('import pytest\nfrom pathlib import Path\nROOT = Path(__file__).parent\ndef sources(root=ROOT):\n'
     '    return [p for p in root.rglob("*.py")]\n@pytest.mark.parametrize("sources", [["a.py"]])\n'
     'def test_z17(sources):\n    assert sources\n'
     'def unmarked(sources):\n    return [p for p in sources if p.endswith(".py")]\n'
     'def test_z18(tmp_path):\n    assert unmarked(sources(tmp_path)) == []\n', []),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef _src(root=ROOT):\n    return root\n'
     'def _pkg():\n    return _src() / "pkg"\n'
     'def test_z21():\n    assert not [p for p in _pkg().rglob("*.py") if "x" in p.read_text()]\n', ["test_z21"]),
    ('import pytest\nfrom pathlib import Path\nROOT = Path(__file__).parent\n@pytest.fixture\n'
     'def sources(request, root=ROOT):\n    return [p for p in root.rglob("*.py")]\n'
     '@pytest.mark.parametrize("sources", ["a"], indirect=True)\n'
     'def test_z22(sources):\n    assert not [p for p in sources if "x" in p.read_text()]\n', ["test_z22"]),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef sources(root=ROOT):\n'
     '    return [p for p in root.rglob("*.py")]\n'
     'def test_z23():\n    def consume(callback):\n        sources = callback()\n        return sources\n'
     '    assert not [p for p in consume(sources) if "x" in p.read_text()]\n', ["test_z23"]),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef sources(root=ROOT):\n'
     '    return [p for p in root.rglob("*.py")]\n'
     'def test_z24(tmp_path):\n    def check():\n        sources = [tmp_path / "a.py"]\n'
     '        return [p for p in sources if "x" in p.read_text()]\n    assert check() == []\n'
     'def test_z25(tmp_path):\n    def check(sources):\n        return [p for p in sources if "x" in p.read_text()]\n'
     '    assert check([tmp_path / "a.py"]) == []\n'
     'def test_z26(tmp_path):\n    pick = lambda sources: [p for p in sources if "x" in p.read_text()]\n'
     '    assert pick([tmp_path / "a.py"]) == []\n', []),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef sources(root=ROOT):\n'
     '    return [p for p in root.rglob("*.py")]\ndef run(f):\n    return f()\n'
     'def test_z27():\n    def inner(sources=sources):\n        return run(sources)\n'
     '    assert not [p for p in inner() if "x" in p.read_text()]\n', ["test_z27"]),
    # the next probe's data_dir is no repo path, whatever this one's was
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef data_dir(root=ROOT):\n    return root\n'
     'def test_z20():\n    assert list(data_dir().rglob("*.py"))\n', ["test_z20"]),
    ('from pathlib import Path\nimport tempfile\ndef data_dir():\n    return Path(tempfile.mkdtemp())\n'
     'DATA = data_dir()\ndef test_z19():\n    assert not [p for p in DATA.glob("*.py") if "x" in p.read_text()]\n', []),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef scan(root, skip):\n'
     '    return [p for p in root.rglob("*.py") if p != skip]\n'
     'def test_z15(tmp_path):\n    assert scan(tmp_path, *[ROOT / "a.py"]) == []\n', []),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef source(root=ROOT):\n    return root\n'
     'def test_z8(tmp_path):\n    assert not list(source(tmp_path).rglob("*.py"))\n', []),
    ('from pathlib import Path\nROOT = Path(__file__).parent\ndef sources(root, skip):\n'
     '    return [p for p in root.rglob("*.py") if p != skip]\n'
     'def test_z9(tmp_path):\n    assert sources(*(tmp_path, ROOT / "a.py")) == []\n'
     'def test_z10(tmp_path):\n    assert sources(**{"root": tmp_path, "skip": ROOT / "a.py"}) == []\n', []),
    ('from pathlib import Path\nTESTS = Path(__file__).parent\ndef mods(d=TESTS):\n'
     '    return sorted(d.glob("test_*.py"))\n'
     'def test_u(tmp_path):\n    assert mods(str(tmp_path)) == []\n', []),
    ('from pathlib import Path\nHERE = Path(__file__).parent\ndef scan(root, skip=None):\n'
     '    return [p for p in root.rglob("*.py") if p != skip]\n'
     'def test_v(tmp_path):\n    assert scan(tmp_path, skip=HERE / "a.py") == []\n', []),
    ('from conftest import FIXTURES\n'
     'def test_w():\n    assert len(list(FIXTURES.glob("*.cu"))) > 3\n', []),
    ('import pkgutil\n'
     'def test_x():\n    assert "x" not in [m.name for m in pkgutil.iter_modules()]\n', []),
    ('import subprocess\nfrom pathlib import Path\nSCRIPT = Path(__file__).parent / "go.sh"\n'
     'def box(tmp_path):\n    def run():\n        r = subprocess.run(["bash", str(SCRIPT)])\n        return r.stdout\n'
     '    return tmp_path, run\n'
     'def backups(d):\n    return sorted(d.iterdir())\n'
     'def test_y(tmp_path):\n    gw, run = box(tmp_path)\n    assert backups(gw) == []\n', []),
    ('from pathlib import Path\nHERE = Path(__file__).parent\ndef scan(root):\n'
     '    return [p for p in root.rglob("*.py")]\n'
     'def test_r(tmp_path):\n    assert scan(tmp_path) == []\n', []),
    ('import subprocess\ndef test_m(tmp_path):\n    subprocess.run(["git", "grep", "x"], cwd=tmp_path)\n', []),
    ('def make_repo(d):\n    return d\n'
     'def test_n(tmp_path):\n    assert not list(make_repo(tmp_path).rglob("*.py"))\n', []),
    ('def test_f(tmp_path):\n    assert not list(tmp_path.rglob("*.py"))\n', []),
    ('from pathlib import Path\nK = Path(__file__).parent / "kernels"\n'
     'def test_g():\n    assert list(K.glob("*.cu"))\n', []),
]


def selftest() -> int:
    bad = 0
    if tree_scans("import os\ndef test_x(:\n    os.walk('.')\n") is not None:
        bad += 1
        print("[tree-scan selftest] FAIL: a file that does not parse must be None, a finding")
    for source, want in SELFTEST:
        got = [t for t in tree_scans(source) or [] if not marked(t, tagged_tests(source) or [])]
        if got != want:
            bad += 1
            print(f"[tree-scan selftest] FAIL: want {want}, got {got} for:\n{source}")
    print(f"[tree-scan selftest] {len(SELFTEST) - bad}/{len(SELFTEST)} probes as expected")
    return 1 if bad else 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    try:
        found = findings(REPO_ROOT)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"[tree-scan] cannot list the tests: {e}", file=sys.stderr)
        return 2
    for line in found:
        print(f"[tree-scan] {line}")
    print(f"[tree-scan] {len(found)} finding(s)" + ("" if not found else
          ": mark each with @pytest.mark.tree_scan (make quick then runs it whenever the change reaches its unit, and the regular tier's "
          "sample never leaves it out), or name it in NOT_SCANS with the reason it is not a scan of the tree"))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
