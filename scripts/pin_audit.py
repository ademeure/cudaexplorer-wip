#!/usr/bin/env python3
"""What the tests pin of the product: their patch targets.

    python3 scripts/pin_audit.py patches                   # warn-only: is each patch target real?
    python3 scripts/pin_audit.py --self-test               # it finds what it looks for

patches (warn-only, exit 0). A patch reaches the code that reads a name only when the patched module
binds the name itself. A module that holds a copy (``from x import _n``) leaves x's own readers on
the original; a module that does not bind the name gets a new attribute nobody reads, and a direct
``mod._n = v`` or ``raising=False`` never says so. Every monkeypatch.setattr/delattr, mock.patch,
patch.object and direct module write in a test gets a verdict: ``defines`` (a global, ``__file__``
and the like, a builtin the module reads, a submodule); ``copy`` (with the owner, and whether the
module reads its copy itself: if not, it is a re-export and the patch reaches nobody there);
``absent``; ``dynamic`` (the module answers names at run time: ``__getattr__``, a star import, exec'd
parts, a forwarding shim); ``object`` (a class or an instance: not judged); ``external`` (the
standard library or the venv); ``unresolved`` (a local object, or a module a fixture hands over).
The tests' private imports and private attribute reads are judged the same way: those that resolve
only through a copy break when the copy goes, and the report lists them per module for the wave that
removes re-exports.

It writes its findings to .test-pins/patch_targets.json. Per-file facts are cached by content in
$XDG_CACHE_HOME/cudaexplorer/pin-audit/ (default ~/.cache), keyed by a digest of this script, so a warm
run hashes the tree and parses only what changed. Static only: nothing here imports or runs a test.

Exit codes: 0 clean (or warn-only) - 1 the self-test failed - 2 error.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
import marshal
import os
import re
import subprocess
import sys
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.util import get_temp_dir
from pathlib import Path

from rsi_core.io import atomic_write_bytes, sweep_temps  # scripts/rsi_core -> ../core/rsi_core

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ".test-pins"
CACHE_KEEP = 3                     # cache files of other script versions kept (other checkouts)
SOCKET_PATH_MAX = 104              # macOS's AF_UNIX path size (Linux's is 108), for the forkserver

#: a test file: test_*.py, *_test.py, conftest.py, or any .py under a tests/ or test/ directory
TEST_RE = re.compile(r"(^|/)(test_[^/]*|[^/]*_test|conftest)\.py$|(^|/)tests?/")
PATCH_FUNCS = frozenset({"mock.patch", "unittest.mock.patch", "patch"})
OBJECT_FUNCS = frozenset({"mock.patch.object", "unittest.mock.patch.object", "patch.object"})
IMPORT_CALLS = frozenset({"importlib.import_module", "import_module", "pytest.importorskip", "importorskip"})
VERDICTS = ("defines", "copy", "absent", "dynamic", "object", "external", "unresolved")
#: what every module has without binding it; a builtin it reads is its own once patched (a global shadows it)
MODULE_DUNDERS = frozenset({"__file__", "__name__", "__doc__", "__path__", "__spec__", "__loader__",
                            "__package__", "__cached__", "__builtins__", "__dict__"})
BUILTIN_NAMES = frozenset(dir(builtins))
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _dotted(node) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _str(node) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _parse(src: str):
    """The module's AST, without the SyntaxWarnings (an invalid escape) a parse prints for its file."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(src)


def _names(target) -> list:
    return [x.id for x in ast.walk(target) if isinstance(x, ast.Name)]


# ---------------------------------------------------------------- patch sites of one test file

class _PatchScan(ast.NodeVisitor):
    """Patch sites, private imports and private attribute reads of one test file, each with the
    dotted module (or module.name) its target names: the aliases of the module scope, then of the
    enclosing functions."""

    def __init__(self):
        self.scopes = [{}]                 # alias -> dotted module, or module.name
        self.funcs = ["<module>"]
        self.patches = []                  # [line, function, api, target | None, name, raising=False]
        self.refs = []                     # [line, function, "import" | "attr", module, name]

    def _target(self, node) -> str | None:
        dotted = _dotted(node)
        if dotted is None:
            return None
        head, _, rest = dotted.partition(".")
        for scope in reversed(self.scopes):
            if head in scope:
                return scope[head] + ("." + rest if rest else "")
        return None

    def visit_FunctionDef(self, node):
        for dec in node.decorator_list:
            self.visit(dec)
        self.scopes.append({})
        self.funcs.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self.scopes.pop()
        self.funcs.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Import(self, node):
        for a in node.names:
            if a.asname:
                self.scopes[-1][a.asname] = a.name
            else:
                head = a.name.split(".")[0]
                self.scopes[-1][head] = head

    def visit_ImportFrom(self, node):
        if node.level or not node.module:
            return
        for a in node.names:
            if a.name == "*":
                continue
            self.scopes[-1][a.asname or a.name] = f"{node.module}.{a.name}"
            if _private(a.name):
                self.refs.append([node.lineno, self.funcs[-1], "import", node.module, a.name])

    def visit_Assign(self, node):
        module = _module_value(node.value)
        for t in node.targets:
            if module and isinstance(t, ast.Name):
                self.scopes[-1][t.id] = module
            elif isinstance(t, ast.Attribute):
                self._site(node.lineno, "write", t.value, t.attr, False)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Attribute):
            self._site(node.lineno, "write", node.target.value, node.target.attr, False)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load) and _private(node.attr):
            target = self._target(node.value)
            if target is not None:
                self.refs.append([node.lineno, self.funcs[-1], "attr", target, node.attr])
        self.generic_visit(node)

    def _site(self, line, api, target_node, name, raising_false):
        target = self._target(target_node)
        if api == "write" and target is None:
            return                         # a local object's attribute, not a module's
        self.patches.append([line, self.funcs[-1], api, target, name, raising_false])

    def visit_Call(self, node):
        f, args = node.func, node.args
        called = _dotted(f) or ""
        raising_false = any(k.arg == "raising" and isinstance(k.value, ast.Constant)
                            and k.value.value is False for k in node.keywords)
        first = _str(args[0]) if args else None
        if isinstance(f, ast.Attribute) and f.attr in ("setattr", "delattr") and args:
            whole = len(args) < (3 if f.attr == "setattr" else 2)     # monkeypatch.setattr("a.b.c", value)
            if first and "." in first and whole:
                module, _, name = first.rpartition(".")
                self.patches.append([node.lineno, self.funcs[-1], f.attr, module, name, raising_false])
            elif len(args) >= 2 and _str(args[1]):
                self._site(node.lineno, f.attr, args[0], _str(args[1]), raising_false)
        elif called in PATCH_FUNCS and first and "." in first:
            module, _, name = first.rpartition(".")
            self.patches.append([node.lineno, self.funcs[-1], "mock.patch", module, name, False])
        elif called in OBJECT_FUNCS and len(args) >= 2 and _str(args[1]):
            self._site(node.lineno, "patch.object", args[0], _str(args[1]), False)
        elif called == "setattr" and len(args) >= 2 and _str(args[1]):
            self._site(node.lineno, "write", args[0], _str(args[1]), False)
        self.generic_visit(node)


def _module_value(value) -> str | None:
    """The module an assigned value names: import_module("x"), importorskip("x"), sys.modules["x"]."""
    if isinstance(value, ast.Call) and (_dotted(value.func) or "") in IMPORT_CALLS and value.args:
        return _str(value.args[0])
    if isinstance(value, ast.Subscript) and _dotted(value.value) == "sys.modules":
        return _str(value.slice)
    return None


def test_file_facts(src: str) -> dict:
    """{"patches", "refs"} of one test file's source, or {"error"} when it does not parse. Depends on
    the source alone, so it is cached by content."""
    try:
        tree = _parse(src)
    except SyntaxError as e:
        return {"error": f"SyntaxError: {e.msg} (line {e.lineno})"}
    patches = _PatchScan()
    patches.visit(tree)
    return {"patches": patches.patches, "refs": patches.refs}


# ---------------------------------------------------------------- how a product module binds names

def module_facts(src: str) -> dict:
    """``binds`` (def, class, assignment, import of a module, ``global``), ``copies`` ({name:
    [from-module, its name there, relative level]}), ``dynamic`` (names answered at run time) and
    ``reads`` (names its functions look up) of one module's source."""
    try:
        tree = _parse(src)
    except SyntaxError as e:
        return {"error": f"SyntaxError: {e.msg} (line {e.lineno})"}
    binds, copies, reads, dynamic = set(), {}, set(), [False]

    def walk_block(stmts):
        for stmt in stmts:
            if isinstance(stmt, (*_FUNCS, ast.ClassDef)):
                binds.add(stmt.name)
                dynamic[0] |= stmt.name == "__getattr__"
                continue
            if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                for t in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]):
                    binds.update(_names(t))
            elif isinstance(stmt, ast.Import):
                binds.update(a.asname or a.name.split(".")[0] for a in stmt.names)
            elif isinstance(stmt, ast.ImportFrom):
                for a in stmt.names:
                    if a.name == "*":
                        dynamic[0] = True
                    else:
                        copies[a.asname or a.name] = [stmt.module or "", a.name, stmt.level]
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                binds.update(_names(stmt.target))
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    if item.optional_vars is not None:
                        binds.update(_names(item.optional_vars))
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                dynamic[0] |= ast.unparse(call.func) in ("exec", "globals().update") \
                    or any(ast.unparse(a) == "globals()" for a in call.args)   # a forwarding shim
            if isinstance(stmt, ast.Assign) \
                    and any(ast.unparse(t) == "sys.modules[__name__]" for t in stmt.targets):
                dynamic[0] = True                                               # the module replaced
            for field in ("body", "orelse", "finalbody"):
                walk_block(getattr(stmt, field, None) or [])
            for handler in getattr(stmt, "handlers", None) or []:
                walk_block(handler.body)
            for case in getattr(stmt, "cases", None) or []:
                walk_block(case.body)

    walk_block(tree.body)
    for n in ast.walk(tree):
        if isinstance(n, (*_FUNCS, ast.Lambda)):
            for x in ast.walk(n):
                if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load):
                    reads.add(x.id)
                elif isinstance(x, ast.Global):
                    binds.update(x.names)
        elif isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) \
                and ast.unparse(n.value) == "globals()":
            dynamic[0] = True
    return {"binds": sorted(binds), "copies": copies, "dynamic": dynamic[0], "reads": sorted(reads)}


# ---------------------------------------------------------------- the tree, and facts cached by content

@dataclass(frozen=True, slots=True)
class Tree:
    root: Path
    files: frozenset          # every tracked or untracked-not-ignored file outside legacy/
    py: tuple                 # the .py files among them, sorted
    tests: tuple              # the test files among those


def list_tree(root: Path) -> Tree:
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others",
                          "--exclude-standard"], capture_output=True, text=True, check=True).stdout
    files = frozenset(p for p in out.split("\0")
                      if p and not p.startswith("legacy/") and (root / p).is_file())
    py = tuple(sorted(p for p in files if p.endswith(".py")))
    return Tree(root, files, py, tuple(p for p in py if TEST_RE.search(p)))


class FactCache:
    """Per-file facts keyed by (kind, sha256 of the file's bytes), one marshal file per digest of this
    script: a change to the scan invalidates every row. Rows only grow; a save merges with rows another
    run wrote meanwhile, and the files of all but the newest CACHE_KEEP script versions are removed."""

    def __init__(self, directory: Path | None):
        self.dir = directory
        self.path = None if directory is None else \
            directory / f"facts-{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]}.marshal"
        self.rows, self.new = self._load(), 0

    def _load(self) -> dict:
        try:
            return marshal.loads(self.path.read_bytes()) if self.path else {}
        except (OSError, ValueError, EOFError, TypeError):
            return {}

    def save(self) -> None:
        if self.path is None or not self.new:
            return
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.rows = {**self._load(), **self.rows}
            atomic_write_bytes(self.path, marshal.dumps(self.rows), fsync=False)   # a cache
            versions = sorted(self.dir.glob("facts-*.marshal"), key=lambda p: p.stat().st_mtime, reverse=True)
            for old in versions[CACHE_KEEP:]:
                old.unlink(missing_ok=True)
            sweep_temps(self.dir, older_than_s=3600)   # a killed run's temp files
        except OSError as e:               # an unwritable cache only costs the next run time
            print(f"pin_audit: cache not written ({e})", file=sys.stderr)


def _facts_job(job) -> dict:
    kind, src = job
    return test_file_facts(src) if kind == "test" else module_facts(src)


def _forkserver_socket_fits() -> bool:
    """Whether the forkserver's listener, <multiprocessing's temp dir>/listener-XXXXXXXX, fits an AF_UNIX
    path. get_temp_dir() is the pymp-XXXXXXXX folder the pool would make anyway; under a long
    TMPDIR (a gate's checks may get one), or with no usable temp dir, the pool cannot open."""
    try:
        temp_dir = get_temp_dir()
    except OSError:
        return False
    return len(os.fsencode(temp_dir)) + len("/listener-XXXXXXXX") < SOCKET_PATH_MAX


def facts(root: Path, rels, kind: str, cache: FactCache) -> dict:
    """{path: facts} of ``rels`` ("test" or "module" facts): cached rows by content, the rest parsed,
    in 4 processes when there are many (a cold tree: about 2,500 test files) and the temp dir is short."""
    keyed, todo = {}, []
    for rel in rels:
        data = (root / rel).read_bytes()
        key = f"{kind}:{hashlib.sha256(data).hexdigest()}"
        keyed[rel] = key
        if key not in cache.rows:
            todo.append((key, (kind, data.decode("utf-8", errors="replace"))))
    jobs = [job for _key, job in todo]
    if len(jobs) > 40 and _forkserver_socket_fits():
        # forkserver: a worker needs nothing of this process but its job (the source text)
        with ProcessPoolExecutor(min(4, os.cpu_count() or 1), mp_context=get_context("forkserver")) as pool:
            results = list(pool.map(_facts_job, jobs, chunksize=8))
    else:
        results = [_facts_job(job) for job in jobs]
    for (key, _job), got in zip(todo, results, strict=True):
        cache.rows[key] = got
        cache.new += 1
    return {rel: cache.rows[key] for rel, key in keyed.items()}


# ---------------------------------------------------------------- which file a dotted name means

def _unit(path: str) -> str:
    parts = path.split("/")
    if parts[0] in ("studio", "analysis") or path.startswith("sass-isa/factory/"):
        return "/".join(parts[:2])
    return parts[0]


class ModuleIndex:
    """Dotted module name -> its file, by every dotted suffix of every .py path: tests import through
    sys.path roots this does not model (a unit's pythonpath, a conftest's insert)."""

    def __init__(self, py_files, external=frozenset()):
        self.files = frozenset(py_files)
        self.external = external           # top-level names the venv or the stdlib answers: `modal`, `json`
        self.by_name = defaultdict(list)
        for p in py_files:
            parts = p[:-3].split("/")
            if parts[-1] == "__init__":
                parts = parts[:-1]
            for i in range(len(parts)):
                self.by_name[".".join(parts[i:])].append(p)

    def module(self, dotted: str, importer: str) -> str | None:
        """The file ``importer`` gets for ``dotted``: one in its own directory, else one in its unit
        (KernelScope's tests import KernelBox too), else the shortest path."""
        if dotted.split(".")[0] in self.external:
            return None                    # kernelbox/mcp/modal.py is not the `modal` a test imports
        found = self.by_name.get(dotted)
        if not found or len(found) == 1:
            return found[0] if found else None
        here = os.path.dirname(importer)
        local = [p for p in found if os.path.dirname(p) == here]
        unit = _unit(importer)
        same = [p for p in found if _unit(p) == unit and not TEST_RE.search(p)] \
            or [p for p in found if _unit(p) == unit]
        if not same and unit == "studio/kernelscope":
            same = [p for p in found if _unit(p) == "studio/kernelbox"]
        return sorted(local or same or found, key=len)[0]

    def owner(self, module_path: str, from_module: str, level: int) -> str | None:
        """The file that ``from <from_module> import ...`` (``level`` dots) in ``module_path`` names."""
        if not level:
            return self.module(from_module, module_path)
        base = os.path.dirname(module_path)
        for _ in range(level - 1):
            base = os.path.dirname(base)
        stem = os.path.join(base, *from_module.split(".")) if from_module else base
        return next((c for c in (stem + ".py", os.path.join(stem, "__init__.py")) if c in self.files), None)


def _submodule(init_path: str, name: str, index: ModuleIndex) -> bool:
    base = os.path.dirname(init_path)
    return f"{base}/{name}.py" in index.files or f"{base}/{name}/__init__.py" in index.files


def external_modules(root: Path) -> frozenset:
    """The top-level names the standard library and the repo's venv (studio/.venv) import, so a test's
    ``import modal`` is never a repo file of that name. Without the venv, the standard library's alone."""
    names = set(sys.stdlib_module_names)
    for site in (root / "studio" / ".venv").glob("lib/python3*/site-packages"):
        for entry in site.iterdir():
            package = entry.is_dir() and "." not in entry.name and entry.name != "__pycache__"
            if entry.suffix == ".py" or package:
                names.add(entry.name.removesuffix(".py"))
    return frozenset(names)


def judge(target: str | None, name: str, importer: str, index: ModuleIndex, modules: dict) -> dict:
    """The verdict on ``target.name`` as seen from ``importer`` (the module docstring's verdicts)."""
    if target is None:
        return {"verdict": "unresolved"}
    if target.split(".")[0] in index.external:
        return {"verdict": "external"}
    path = index.module(target, importer)
    if path is None:
        parent = target.rpartition(".")[0]
        return {"verdict": "object" if parent and index.module(parent, importer) else "unresolved"}
    mod = modules.get(path) or {"error": "not read"}
    if "error" in mod:
        return {"verdict": "unresolved", "module": path}
    if name in mod["binds"] or name in MODULE_DUNDERS or (name in BUILTIN_NAMES and name in mod["reads"]) \
            or (path.endswith("/__init__.py") and _submodule(path, name, index)):
        return {"verdict": "defines", "module": path}
    if name in mod["copies"]:
        source, original, level = mod["copies"][name]
        return {"verdict": "copy", "module": path, "owner": index.owner(path, source, level) or source,
                "owner_name": original, "read_here": name in mod["reads"]}
    return {"verdict": "dynamic" if mod["dynamic"] else "absent", "module": path}


# ---------------------------------------------------------------- the patches check

def patch_report(tree: Tree, cache: FactCache) -> dict:
    tests = facts(tree.root, tree.tests, "test", cache)
    index = ModuleIndex(tree.py, external_modules(tree.root))
    wanted = {index.module(row[3], rel) for rel, f in tests.items()
              for row in f.get("patches", []) + f.get("refs", []) if row[3]}
    modules = facts(tree.root, sorted(p for p in wanted if p), "module", cache)
    verdicts, apis, flagged = Counter(), Counter(), []
    hosts = defaultdict(lambda: {"refs": 0, "unread": 0, "names": Counter(), "files": set()})
    private = raising_false = copy_refs = reexport_refs = 0
    for rel in sorted(tests):
        f = tests[rel]
        for line, fn, api, target, name, rf in f.get("patches", []):
            v = judge(target, name, rel, index, modules)
            verdicts[v["verdict"]] += 1
            apis[api] += 1
            private += _private(name)
            raising_false += bool(rf)
            if v["verdict"] in ("copy", "absent"):
                flagged.append({"file": rel, "line": line, "function": fn, "api": api, "target": target,
                                "name": name, "raising_false": bool(rf), **v})
        uses = [(target, name) for _line, _fn, _api, target, name, _rf in f.get("patches", [])] + \
            [(target, name) for _line, _fn, _how, target, name in f.get("refs", [])]
        for target, name in uses:
            if not _private(name):
                continue
            v = judge(target, name, rel, index, modules)
            if v["verdict"] != "copy":
                continue
            host = hosts[v["module"]]
            host["refs"] += 1
            host["unread"] += not v["read_here"]
            host["names"][name] += 1
            host["files"].add(rel)
            copy_refs += 1
            reexport_refs += not v["read_here"]
    order = sorted(hosts.items(), key=lambda kv: (-kv[1]["unread"], -kv[1]["refs"], kv[0]))
    return {"version": 1, "test_files": len(tests),
            "unparsed": sorted(rel for rel, f in tests.items() if "error" in f),
            "patches": sum(verdicts.values()), "private": private, "raising_false": raising_false,
            "by_api": dict(sorted(apis.items())), "by_verdict": {k: verdicts[k] for k in VERDICTS},
            "copy_not_read_here": sum(1 for x in flagged if x["verdict"] == "copy" and not x["read_here"]),
            "flagged": flagged, "private_refs_through_copies": copy_refs,
            "private_refs_through_reexports": reexport_refs,
            "copy_hosts": {m: {"refs": h["refs"], "through_reexport": h["unread"],
                               "names": dict(sorted(h["names"].items())), "files": sorted(h["files"])}
                           for m, h in order}}


def run_patches(root: Path, cache: FactCache) -> int:
    rep = patch_report(list_tree(root), cache)
    out = _write_out(root, "patch_targets.json", rep)
    v = rep["by_verdict"]
    print(f"pin_audit patches: {rep['patches']} patch sites in {rep['test_files']} test files "
          f"({rep['private']} on private names, {rep['raising_false']} with raising=False): " +
          ", ".join(f"{k} {v[k]}" for k in VERDICTS) +
          f"; {rep['copy_not_read_here']} of the copies are re-exports the module never reads")
    print(f"pin_audit patches: {rep['private_refs_through_copies']} private test references (patches, "
          f"imports, attribute reads) resolve only through a copy, {rep['private_refs_through_reexports']} "
          f"through a re-export; the most (re-export, any copy):")
    for host, h in list(rep["copy_hosts"].items())[:8]:
        print(f"  {h['through_reexport']:5d} {h['refs']:5d}  {host}  ({len(h['names'])} names, "
              f"{len(h['files'])} test files)")
    print(f"pin_audit patches: warn-only; every flagged site and host: {out}")
    for rel in rep["unparsed"]:
        print(f"pin_audit patches: {rel} does not parse; its patches are not judged", file=sys.stderr)
    return 0


def _write_out(root: Path, name: str, payload) -> str:
    """The findings in .test-pins/<name>; a read-only checkout loses the file, never the verdict."""
    out = root / OUT_DIR / name
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    except OSError as e:
        print(f"pin_audit: findings not written ({e})", file=sys.stderr)
        return "(not written)"
    return str(out)


# ---------------------------------------------------------------- self-test

_PROBE_MODULES = {
    "pkg/__init__.py": "",
    "pkg/own.py": "import os\n_X = 1\ndef _f():\n    print(_X)\n    return _X\n"
                  "class Cls:\n    def m(self): pass\n"
                  "try:\n    import json as _js\nexcept ImportError:\n    _js = None\n",
    "pkg/reexp.py": "from pkg.own import _X, _f  # noqa: F401 (re-exported)\ndef g():\n    return _f()\n",
    "pkg/dyn.py": "def __getattr__(name):\n    raise AttributeError(name)\n",
    "pkg/glob.py": "def setup():\n    global _LATE\n    _LATE = 2\n",
    "pkg/fwd.py": "import _forward\n_forward.forward(globals(), 'position')\n",
    "pkg/sub/__init__.py": "",
    "pkg/sub/leaf.py": "X = 1\n",
    "other/modal.py": "def is_local():\n    return True\n",       # not the `modal` package
}
_PROBE_TEST = '''
import pytest
import modal
from unittest import mock
from pkg import own, reexp, dyn, fwd, sub
import pkg.glob as glob
from pkg.reexp import _f
from pkg.own import _X

def test_sites(monkeypatch):
    monkeypatch.setattr(own, "_X", 2)                       # defines
    monkeypatch.setattr(reexp, "_X", 2)                     # copy, a re-export
    monkeypatch.setattr(reexp, "_f", lambda: 0)             # copy, read there
    monkeypatch.setattr(own, "_gone", 1, raising=False)     # absent
    monkeypatch.setattr("pkg.own._f", lambda: 0)            # defines
    reexp._X = 3                                            # copy (a direct write)
    monkeypatch.setattr(dyn, "_y", 1)                       # dynamic
    monkeypatch.setattr(glob, "_LATE", 1)                   # defines (a global)
    monkeypatch.setattr(own.Cls, "m", None)                 # object
    monkeypatch.setattr(helper(), "_z", 1)                  # unresolved
    with mock.patch.object(own, "_js"):                     # defines (try/except)
        pass
    monkeypatch.setattr(fwd, "_OCC", {})                    # dynamic (a forwarding shim)
    monkeypatch.setattr(own, "print", print)                # defines (a builtin it reads)
    monkeypatch.setattr(own, "__file__", "x.py")            # defines (every module has it)
    monkeypatch.setattr(sub, "leaf", None)                  # defines (a submodule)
    monkeypatch.setattr(modal, "is_local", lambda: True)    # external (the venv's, not other/modal.py)
    return reexp._f                                         # a reference through a copy
'''


def self_test() -> int:
    bad = []
    index = ModuleIndex(sorted(_PROBE_MODULES), frozenset({"modal"}))
    modules = {p: module_facts(s) for p, s in _PROBE_MODULES.items()}
    f = test_file_facts(_PROBE_TEST)
    want = ["defines", "copy", "copy", "absent", "defines", "copy", "dynamic", "defines", "object",
            "unresolved", "defines", "dynamic", "defines", "defines", "defines", "external"]
    got = [judge(t, n, "t/test_x.py", index, modules) for _line, _fn, _api, t, n, _rf in f["patches"]]
    if [g["verdict"] for g in got] != want:
        bad.append(f"patch verdicts {[g['verdict'] for g in got]} != {want}")
    elif [g.get("read_here") for g in got[1:3]] != [False, True] \
            or {g["owner"] for g in got[1:3]} != {"pkg/own.py"}:
        bad.append(f"copies: owner or read_here wrong: {got[1:3]}")
    if [row[5] for row in f["patches"]] != [i == 3 for i in range(len(want))]:
        bad.append("raising=False not seen on exactly the absent site")
    refs = {(r[2], r[3], r[4]) for r in f["refs"]}
    if not {("import", "pkg.reexp", "_f"), ("attr", "pkg.reexp", "_f"), ("import", "pkg.own", "_X")} <= refs:
        bad.append(f"private references missed: {sorted(refs)}")
    for b in bad:
        print(f"pin_audit self-test: {b}")
    print(f"pin_audit self-test: {'FAILED' if bad else 'ok'}")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", nargs="?", choices=("patches",))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--root", default=str(ROOT), help="the checkout to audit (default: this script's)")
    ap.add_argument("--no-cache", action="store_true", help="parse every file, read and write no cache")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.check is None:
        ap.error("name a check: patches")
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    cache = FactCache(None if a.no_cache else base / "cudaexplorer" / "pin-audit")
    root = Path(a.root).resolve()
    try:
        rc = run_patches(root, cache)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"pin_audit: {e}", file=sys.stderr)
        return 2
    cache.save()
    return rc


if __name__ == "__main__":
    sys.exit(main())
