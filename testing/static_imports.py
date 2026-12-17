"""Static import closure, for the tests that hold a hand-kept file list to the code it names
(docs/dev/STYLE.md, "One source of truth"): which modules of a source tree some entry modules
import, read with ast, so nothing is imported or run.

An import is ``import x``, ``from x import y`` (``x.y`` too when it is a submodule), a relative
import, or ``importlib.import_module`` / ``__import__`` with a literal name, positional or
``name=`` (a relative ``import_module`` name with a literal, ``__name__`` or ``__package__``
anchor). Roots are searched in order, as ``sys.path`` is, and importing ``a.b`` runs ``a`` first.
Code that runs at import counts always: module level (under a top-level ``try``, ``if`` or ``with``
too), class bodies, a ``def``'s decorators and defaults, and annotations unless they are deferred
(``from __future__ import annotations``; every module from Python 3.14). A function body counts
only with ``lazy=True``. A list of what a module LOADS takes the first; a list that must hold every
code path it can RUN (an image, a code hash) takes the second.

With ``by_name=True`` a module also loads what it names without an import statement: a literal
module name handed to one of the repo's loaders (BY_NAME), and a Python file named by a literal
(``"contract.py"``, ``"timing/resolve.py"``), which a loader by path or a child it runs reads. A
file literal resolves through its directories: under a root, or in a root whose own last
directories they are (``timing/contract.py`` is ``<sass-isa/timing>/contract.py``). Neither kind of
load says which root it means, so one that two roots answer raises Ambiguous rather than taking the
first, which could hide the file the code really loads.
"""
from __future__ import annotations

import ast
import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

# (path, mtime_ns, size, package) -> ([(module, inside a function)] imported, [(module or file
# literal, inside a function)] loaded by name):
# parsing is the cost, and the tests of one session ask about the same files again.
_IMPORTS: Dict[tuple, Tuple[List[Tuple[str, bool]], List[Tuple[str, bool]]]] = {}

#: the repo's loaders that import a module a literal argument names: function -> (position,
#: keyword) of that argument, or None for every positional one. kernelscope's
#: _extern.import_from_tools(tools, "isa_atlas", exc), rsi_core.paths.import_tool("name") and
#: schedule.stall_modules("cfg", "retaddr") (ktime.facts.stall_modules too)
BY_NAME: Dict[str, Optional[Tuple[int, str]]] = {
    "import_from_tools": (1, "module_name"), "import_tool": (0, "name"), "stall_modules": None}
_PY_FILE = re.compile(r"(?:[\w.-]+/)*([A-Za-z_]\w*)\.py")


class Ambiguous(ValueError):
    """A load by name (BY_NAME, a file literal) that two roots answer with different files."""


def module_file(name: str, roots: Iterable[Path]) -> Optional[Path]:
    """The file ``import name`` loads from the first root that has it: the package
    (``a/b/__init__.py``) before the module (``a/b.py``), as Python's path finder looks. None when
    no root has it (the standard library, an installed package)."""
    rel = name.replace(".", "/")
    for root in roots:
        for cand in (Path(root) / rel / "__init__.py", Path(root) / f"{rel}.py"):
            if cand.is_file():
                return cand
    return None


def _argument(call: ast.Call, index: int, keyword: str) -> Optional[ast.AST]:
    """A call's argument, given by position or by keyword; None when it is not given."""
    if len(call.args) > index:
        return call.args[index]
    return next((kw.value for kw in call.keywords if kw.arg == keyword), None)


def _defers_annotations(tree: ast.Module) -> bool:
    """Whether the module's annotations wait until something reads them (PEP 563, PEP 649)."""
    return sys.version_info >= (3, 14) or any(
        isinstance(node, ast.ImportFrom) and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names) for node in tree.body)


class _Collect(ast.NodeVisitor):
    def __init__(self, module: str, package: str, deferred: bool):
        self.module, self.package, self.deferred = module, package, deferred
        self.depth, self.found, self.named = 0, [], []

    def _function(self, node):
        # A def or lambda runs its decorators and defaults where it stands, and its annotations
        # unless they are deferred; the body and type parameters wait.
        args = node.args
        now = [*getattr(node, "decorator_list", []), *args.defaults, *args.kw_defaults]
        later = [*getattr(node, "type_params", []),
                 *(node.body if isinstance(node.body, list) else [node.body])]
        notes = [arg.annotation for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                                            args.vararg, args.kwarg) if arg is not None]
        notes.append(getattr(node, "returns", None))
        (later if self.deferred else now).extend(notes)
        self._visit_all(now)
        self._visit_later(later)

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _function

    def visit_AnnAssign(self, node):
        # x: T = v reads T at module and class level, unless annotations are deferred
        self._visit_all([node.target, node.value])
        (self._visit_later if self.deferred else self._visit_all)([node.annotation])

    def _visit_all(self, value):
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, ast.AST):
                self.visit(item)

    def _visit_later(self, value):
        self.depth += 1
        self._visit_all(value)
        self.depth -= 1

    def _add(self, name: str):
        self.found.append((name, self.depth > 0))

    def visit_Import(self, node):
        for alias in node.names:
            self._add(alias.name)

    def visit_ImportFrom(self, node):
        if node.level:
            parts = self.package.split(".") if self.package else []
            if node.level - 1 > len(parts):
                return                          # above the top package: not importable
            parts = parts[:len(parts) - (node.level - 1)] + ([node.module] if node.module else [])
            base = ".".join(parts)
        else:
            base = node.module or ""
        if base:
            self._add(base)
        for alias in node.names:
            if alias.name != "*":
                self._add(f"{base}.{alias.name}" if base else alias.name)

    def visit_Call(self, node):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name in ("import_module", "__import__"):
            target = self._literal_target(node, relative_ok=name == "import_module")
            if target:
                self._add(target)
        if name in BY_NAME:
            where = BY_NAME[name]
            args = node.args if where is None else [_argument(node, *where)]
            self.named += [(a.value, self.depth > 0) for a in args
                           if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        self.generic_visit(node)

    def visit_Constant(self, node):
        m = _PY_FILE.fullmatch(node.value) if isinstance(node.value, str) else None
        if m and not (m.group(1).startswith("__") and m.group(1).endswith("__")):   # __init__.py
            self.named.append((node.value, self.depth > 0))

    def _literal_target(self, node, relative_ok: bool) -> str:
        """The module a call with a literal name imports, "" when the source cannot tell. A
        relative name needs its anchor: a literal, or this module's __name__ or __package__."""
        first = _argument(node, 0, "name")
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
            return ""
        if not first.value.startswith("."):
            return first.value
        anchor = _argument(node, 1, "package")
        if not relative_ok or anchor is None:
            return ""
        if isinstance(anchor, ast.Constant) and isinstance(anchor.value, str):
            base = anchor.value
        elif isinstance(anchor, ast.Name) and anchor.id in ("__name__", "__package__"):
            base = self.module if anchor.id == "__name__" else self.package
        else:
            return ""
        try:
            return importlib.util.resolve_name(first.value, base)
        except (ImportError, ValueError):
            return ""                           # above the top package: not importable


def imports_of(path: Path, package: str) -> List[Tuple[str, bool]]:
    """``(absolute module name, inside a function)`` for every import in ``path``; ``package`` is
    the package its relative imports are relative to ("" for a top-level module)."""
    return _facts(path, package)[0]


def loads_of(path: Path, package: str) -> List[Tuple[str, bool]]:
    """``(module name or file literal ending in .py, inside a function)`` for every load by name
    in ``path`` (BY_NAME, a file literal); ``package`` as for imports_of, which shares its parse."""
    return _facts(path, package)[1]


def _facts(path: Path, package: str) -> tuple:
    st = os.stat(path)
    key = (str(path), st.st_mtime_ns, st.st_size, package)
    if key not in _IMPORTS:
        stem = Path(path).stem
        module = package if stem == "__init__" else (f"{package}.{stem}" if package else stem)
        tree = ast.parse(Path(path).read_bytes(), filename=str(path))
        visitor = _Collect(module, package, _defers_annotations(tree))
        visitor.visit(tree)
        _IMPORTS[key] = (visitor.found, visitor.named)
    return _IMPORTS[key]


def _loaded(target: str, roots: List[Path]) -> Optional[Tuple[str, Path]]:
    """(module, file) a load by name reaches, None when no root holds it; Ambiguous when two roots
    hold different files for it. A module name is looked up in each root; a file literal through
    its directories, under a root or as the root's own last directories."""
    hits: Dict[str, Tuple[str, Path]] = {}
    if target.endswith(".py"):
        parts = [p for p in target.split("/") if p not in ("", ".")]
        if ".." in parts:
            return None
        for root in roots:
            for k in range(len(parts)):
                if k and list(root.parts[-k:]) != parts[:k]:
                    continue
                f = root.joinpath(*parts[k:])
                if f.is_file():
                    hits[os.path.realpath(f)] = (".".join(parts[k:])[:-len(".py")], f)
    else:
        for root in roots:
            f = module_file(target, [root])
            if f is not None:
                hits[os.path.realpath(f)] = (target, f)
    if len(hits) > 1:
        raise Ambiguous(f"{target!r} is loaded by name, and the roots hold {len(hits)} files for it: "
                        + ", ".join(sorted(str(f) for _m, f in hits.values())))
    return next(iter(hits.values()), None)


def import_closure(entries: Iterable[str], roots: Iterable[Path], *, lazy: bool,
                   cut: Iterable[str] = (), within: str = "", by_name: bool = False) -> Dict[str, Path]:
    """``{module: file}`` for ``entries`` and every module under ``roots`` they import, directly or
    through each other, parent packages included, and with ``by_name`` the modules they load by
    name too (_loaded, which may raise Ambiguous). A module named in ``cut``, or inside a package
    named there, is neither returned nor followed; with ``within``, neither is a module outside
    that package."""
    roots, cut = [Path(r) for r in roots], tuple(cut)
    found: Dict[str, Path] = {}
    seen: Set[str] = set()
    by_path: Dict[str, Path] = {}       # a file loaded by name runs alone, with no parent package
    todo = list(entries)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        parts = name.split(".")
        if name not in by_path:
            todo += [".".join(parts[:i]) for i in range(1, len(parts))]   # importing a.b runs a first
        if (any(name == c or name.startswith(c + ".") for c in cut)
                or (within and name != within and not name.startswith(within + "."))):
            continue
        path = by_path[name] if name in by_path else module_file(name, roots)
        if path is None:
            continue
        found[name] = path
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        todo += [dep for dep, inside in imports_of(path, package) if lazy or not inside]
        for target, inside in loads_of(path, package) if by_name else ():
            hit = _loaded(target, roots) if lazy or not inside else None
            if hit is not None:
                if target.endswith(".py"):
                    by_path.setdefault(*hit)
                todo.append(hit[0])
    return found


def files_under(found: Dict[str, Path], directory: Path) -> Set[str]:
    """The files of a closure in ``directory``, a package's files included, as posix paths
    relative to it, spelled as the closure reached them: a linked file counts under its link's
    name, wherever it points. A file under a linked directory (sass-isa's tools/rsi_core is
    core/rsi_core) belongs to the tree that directory links to and is left out."""
    base = Path(os.path.abspath(directory))
    out: Set[str] = set()
    for path in found.values():
        path = Path(os.path.abspath(path))     # absolute, links unresolved
        if not path.is_relative_to(base):
            continue
        rel = path.relative_to(base)
        if not any(base.joinpath(*rel.parts[:i]).is_symlink() for i in range(1, len(rel.parts))):
            out.add(rel.as_posix())
    return out
