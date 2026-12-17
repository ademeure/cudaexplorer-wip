#!/usr/bin/env python3
"""Keep each package's declared Python floor (``requires-python``) honest.

For each project in ``PROJECTS`` the check reads the floor from its pyproject.toml and scans the
project's sources for what an interpreter at that floor lacks:

- grammar newer than the floor (``ast.parse`` with ``feature_version``: ``except*``, ``type``
  statements, type parameter lists),
- an f-string that reuses its own quote inside a replacement field, or puts a backslash or a
  comment there (PEP 701, Python 3.12), which ``feature_version`` does not reject,
- a standard-library module, attribute, builtin, method or keyword argument added after the floor
  (``NEWER``).

It also checks every pyproject in the checkout: a project's base dependencies on other monorepo
distributions must not need a newer Python than the project declares.

``NEWER`` lists the additions this code base is likely to reach, not every one, so raising or
lowering a floor still needs a run under that interpreter. The floors were set by
compiling and scanning these sources under CPython 3.10.20: hashlib.file_digest
(sassedit/identity.py, climb/core.py) and asyncio.timeout and timeout_at (compileiq.py,
rsi_core/mcp.py) were missing, and all four are Python 3.11.

Usage: ``python3 scripts/python_floor.py`` prints each violation and exits 1, or exits 0.
Stdlib only.
"""
from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import lint_pool

try:
    import tomllib
except ModuleNotFoundError:                     # Python 3.10: the check runs under the venv's
    tomllib = None

ROOT = Path(__file__).resolve().parents[1]

#: pyproject -> the source trees its distribution ships, relative to the checkout
PROJECTS = {
    "core/pyproject.toml": ("core/rsi_core",),
    "studio/kernelbox/python/pyproject.toml": ("studio/kernelbox/python/kernelbox",
                                               "studio/kernelbox/tools"),
    "studio/kerneltools/python/pyproject.toml": ("studio/kerneltools/python/kerneltools",),
}

#: (major, minor) -> what that Python added: ``module``, ``module.attr``, ``builtins.Name``,
#: ``.method`` (a method name distinctive enough to match on any object) and ``kw:function=name``
NEWER = {
    (3, 11): {
        "tomllib", "wsgiref.types",
        "asyncio.Runner", "asyncio.TaskGroup", "asyncio.Timeout", "asyncio.timeout",
        "asyncio.timeout_at", "contextlib.chdir", "datetime.UTC", "enum.EnumCheck",
        "enum.FlagBoundary", "enum.ReprEnum", "enum.StrEnum", "enum.global_enum", "enum.member",
        "enum.nonmember", "enum.property", "enum.verify", "hashlib.file_digest",
        "inspect.getmembers_static", "locale.getencoding", "logging.getLevelNamesMapping",
        "math.cbrt", "math.exp2", "operator.call", "re.NOFLAG", "sys.exception",
        "typing.LiteralString", "typing.Never", "typing.NotRequired", "typing.Required",
        "typing.Self", "typing.TypeVarTuple", "typing.Unpack", "typing.assert_never",
        "typing.assert_type", "typing.clear_overloads", "typing.dataclass_transform",
        "typing.get_overloads", "typing.reveal_type", "unittest.enterModuleContext",
        "builtins.BaseExceptionGroup", "builtins.ExceptionGroup",
        ".add_note", "kw:glob=include_hidden",
    },
    (3, 12): {
        "asyncio.create_eager_task_factory", "asyncio.eager_task_factory", "calendar.Day",
        "calendar.Month", "collections.abc.Buffer", "inspect.markcoroutinefunction",
        "itertools.batched", "math.sumprod", "os.path.splitroot", "sys.monitoring",
        "typing.TypeAliasType", "typing.override",
        ".is_junction", ".with_segments",
        "kw:rmtree=onexc", "kw:relative_to=walk_up", "kw:NamedTemporaryFile=delete_on_close",
    },
    (3, 13): {
        "dbm.sqlite3", "base64.z85decode", "base64.z85encode", "copy.replace", "math.fma",
        "os.process_cpu_count", "queue.ShutDown", "random.binomialvariate",
        "typing.NoDefault", "typing.ReadOnly", "typing.TypeIs", "typing.get_protocol_members",
        "typing.is_protocol", "warnings.deprecated", "builtins.PythonFinalizationError",
        ".full_match",
    },
    (3, 14): {
        "annotationlib", "compression", "concurrent.interpreters", "string.templatelib",
        "functools.Placeholder", "heapq.heapify_max", "heapq.heappop_max", "heapq.heappush_max",
        "operator.is_none", "operator.is_not_none", "os.reload_environ", "sys.remote_exec",
        "uuid.uuid6", "uuid.uuid7", "uuid.uuid8",
    },
}

_SKIP_DIRS = {".git", ".venv", "venv", "legacy", "node_modules", "build", "target", "__pycache__"}
_FLOOR_RE = re.compile(r"\s*>=\s*(\d+)\.(\d+)\s*")
_NAME_RE = re.compile(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _table(floor: tuple) -> dict:
    """What the interpreters above ``floor`` added -> the version that added it."""
    return {name: ver for ver, names in NEWER.items() if ver > floor for name in names}


def _load(path: Path) -> dict:
    if tomllib is None:
        raise SystemExit("python_floor: needs Python 3.11 or later to read pyproject.toml (tomllib)")
    with open(path, "rb") as f:
        return tomllib.load(f)


def floor_of(pyproject: Path) -> tuple:
    """The (major, minor) of ``requires-python = ">=X.Y"``; ValueError names another form."""
    spec = _load(pyproject).get("project", {}).get("requires-python")
    m = _FLOOR_RE.fullmatch(spec or "")
    if not m:
        raise ValueError(f"{pyproject}: requires-python {spec!r} is not of the form '>=X.Y', "
                         f"which is the only one this check reads")
    return int(m.group(1)), int(m.group(2))


def _version(v: tuple) -> str:
    return "%d.%d" % v


def _quote(token: str) -> str:
    body = token.lstrip("rRbBfFuUtT")
    return body[:3] if body[:3] in ('"""', "'''") else body[:1]


def _fstring_hits(source: str) -> list:
    """(line, why) for each PEP 701 f-string (Python 3.12 grammar), from the 3.12 tokenizer."""
    start = getattr(tokenize, "FSTRING_START", None)
    if start is None:
        return []                      # an older tokenizer: such code does not even parse here
    end = tokenize.FSTRING_END
    hits, stack = [], []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, SyntaxError):
        return []
    lines = source.splitlines(keepends=True)

    def between(a, b) -> str:
        """The source text from position ``a`` to ``b`` ((row, col), rows from 1)."""
        if a[0] == b[0]:
            return lines[a[0] - 1][a[1]:b[1]] if a[0] <= len(lines) else ""
        return "".join([lines[a[0] - 1][a[1]:], *lines[a[0]:b[0] - 1],
                        lines[b[0] - 1][:b[1]] if b[0] <= len(lines) else ""])

    prev = None
    for tok in tokens:
        if (stack and prev is not None and tok.type not in (tokenize.FSTRING_MIDDLE, end)
                and prev.type != tokenize.FSTRING_MIDDLE):
            gap = between(prev.end, tok.start)      # what lies between two tokens in a {}
            if "\\" in gap:
                hits.append((tok.start[0], "a backslash line continuation inside an f-string's {}"))
            elif "\n" in gap and len(stack[-1]) == 1:
                hits.append((tok.start[0], "a line break inside a one-line f-string's {}"))
        prev = tok
        if tok.type == start:
            q = _quote(tok.string)
            if stack and (q == stack[-1] or (len(stack[-1]) == 1 and q[:1] == stack[-1])):
                hits.append((tok.start[0], "an f-string nested in one with the same quotes"))
            stack.append(q)
        elif tok.type == end:
            if stack:
                stack.pop()
        elif stack and tok.type in (tokenize.NL, tokenize.NEWLINE) and len(stack[-1]) == 1:
            hits.append((tok.start[0], "a line break inside a one-line f-string's {}"))
        elif stack and tok.type == tokenize.STRING:
            q = _quote(tok.string)
            if q == stack[-1] or (len(stack[-1]) == 1 and q[:1] == stack[-1]):
                hits.append((tok.start[0], "an f-string reusing its own quote inside {}"))
            elif "\\" in tok.string:
                hits.append((tok.start[0], "a backslash inside an f-string's {}"))
        elif stack and tok.type == tokenize.COMMENT:
            hits.append((tok.start[0], "a comment inside an f-string's {}"))
    return hits


_IMPORT_ERRORS = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
_ATTR_ERRORS = {"AttributeError", "Exception", "BaseException"}


def _guarded(nodes) -> dict:
    """The ids of the imports and attribute reads inside a ``try`` whose handlers catch what an
    older Python raises for them (ImportError, AttributeError): fallbacks, not requirements."""
    out = {"import": set(), "attr": set()}
    for t in nodes:
        if not isinstance(t, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            continue
        caught = set()
        for h in t.handlers:
            kinds = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
            caught |= {"BaseException"} if h.type is None else {
                k.id if isinstance(k, ast.Name) else getattr(k, "attr", "") for k in kinds}
        inside = [n for stmt in t.body for n in ast.walk(stmt)]
        if caught & _IMPORT_ERRORS:
            out["import"] |= {id(n) for n in inside if isinstance(n, (ast.Import, ast.ImportFrom))}
        if caught & _ATTR_ERRORS:
            out["attr"] |= {id(n) for n in inside if isinstance(n, ast.Attribute)}
    return out


def scan_source(source: str, floor: tuple, where: str = "<source>") -> list:
    """``(line, what, version)`` for each thing in ``source`` that Python ``floor`` lacks."""
    newer = _table(floor)
    out = []
    try:
        tree = ast.parse(source, where, feature_version=floor)
    except SyntaxError as exc:
        try:
            ast.parse(source, where)
        except SyntaxError:
            return [(exc.lineno or 0, f"does not parse under Python {sys.version.split()[0]}: "
                                      f"{exc.msg}", None)]
        return [(exc.lineno or 0, f"grammar newer than Python {_version(floor)}: {exc.msg}", None)]
    if floor < (3, 12):
        out += [(line, why, (3, 12)) for line, why in _fstring_hits(source)]
    nodes = list(ast.walk(tree))       # one walk: the imports bind names the second pass reads
    guarded = _guarded(nodes)
    modules = {}                       # local name -> the stdlib module it is bound to
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and id(node) in guarded["import"]:
            continue                   # a fallback for an older Python: try, except ImportError
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in newer:
                    out.append((node.lineno, f"import {a.name}", newer[a.name]))
                top = a.name.split(".")[0]
                modules[a.asname or top] = a.name if a.asname else top
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module in newer:
                out.append((node.lineno, f"from {node.module} import", newer[node.module]))
            for a in node.names:
                full = f"{node.module}.{a.name}"
                if full in newer:
                    out.append((node.lineno, f"from {node.module} import {a.name}", newer[full]))
                else:
                    modules.setdefault(a.asname or a.name, full)
    for node in nodes:
        if isinstance(node, ast.Attribute) and id(node) not in guarded["attr"]:
            chain, base = [node.attr], node.value
            while isinstance(base, ast.Attribute):
                chain.append(base.attr)
                base = base.value
            if isinstance(base, ast.Name) and base.id in modules:
                parts = [modules[base.id], *reversed(chain)]
                for n in range(len(parts), 1, -1):          # the longest name the table holds
                    name = ".".join(parts[:n])
                    if name in newer:
                        out.append((node.lineno, name, newer[name]))
                        break
            if "." + node.attr in newer:
                out.append((node.lineno, "." + node.attr, newer["." + node.attr]))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if "builtins." + node.id in newer and node.id not in modules:
                out.append((node.lineno, node.id, newer["builtins." + node.id]))
        elif isinstance(node, ast.Call):
            f = node.func
            fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            for kw in node.keywords:
                key = f"kw:{fname}={kw.arg}"
                if key in newer:
                    out.append((node.lineno, f"{fname}({kw.arg}=...)", newer[key]))
    return sorted(set(out), key=lambda h: (h[0], h[1]))


#: git's location variables: an inherited one would list another repo's files, not root's
_GIT_LOCATION_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX",
                     "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY")


def _git_files(root: Path):
    """The files git tracks in the checkout whose top is ``root``, relative to it, or None when
    ``root`` is not the top of a checkout (a scratch tree in the tests): a contributor's git-ignored
    scratch is not part of the tree."""
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_ENV}
    top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True, env=env)
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root.resolve():
        return None
    listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True,
                            check=True, env=env).stdout
    return [Path(os.fsdecode(p)) for p in listed.split(b"\0") if p]


def _py_files(tree: Path, root: Path = None):
    listed = None if root is None else _git_files(root)
    if listed is not None:
        sub = tree.relative_to(root)
        for rel in sorted(listed):
            if (rel.suffix == ".py" and rel.is_relative_to(sub)
                    and not _SKIP_DIRS.intersection(rel.relative_to(sub).parts[:-1])
                    and (root / rel).is_file()):
                yield root / rel
        return
    for top, dirs, files in os.walk(tree):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for name in sorted(files):
            if name.endswith(".py"):
                yield Path(top) / name


def check_project(root: Path, pyproject: str, trees) -> list:
    """Violations of one project's floor, as printable lines."""
    floor = floor_of(root / pyproject)
    out = []
    for tree in trees:
        if not (root / tree).is_dir():
            out.append(f"{pyproject}: the source tree {tree} does not exist (update PROJECTS)")
            continue
        files = [(path, path.relative_to(root).as_posix(), floor, pyproject) for path in _py_files(root / tree, root)]
        for lines in lint_pool.scan_all(_file_lines, files):
            out += lines
    return out


def _file_lines(item) -> list:
    """One file's violations of its project's floor, as printable lines."""
    path, rel, floor, pyproject = item
    out = []
    for line, what, ver in scan_source(path.read_text(encoding="utf-8"), floor, rel):
        needs = f"Python {_version(ver)}" if ver else "a newer Python"
        out.append(f"{rel}:{line}: {what} needs {needs}, but {pyproject} declares "
                   f">={_version(floor)}")
    return out


def _pyprojects(root: Path):
    listed = _git_files(root)
    if listed is not None:
        for rel in sorted(listed):
            # a file deleted from the worktree but still in the index is no project
            if (rel.name == "pyproject.toml" and len(rel.parts) <= 4
                    and not any(d in _SKIP_DIRS or d.startswith(".") for d in rel.parts[:-1])
                    and (root / rel).is_file()):
                yield root / rel
        return
    for top, dirs, files in os.walk(root):
        rel = Path(top).relative_to(root)
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")
                         and len(rel.parts) < 3)
        if "pyproject.toml" in files:
            yield Path(top) / "pyproject.toml"


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def check_dependencies(root: Path) -> list:
    """A project whose base dependencies need a newer Python than it declares."""
    projects = {}
    for path in _pyprojects(root):
        proj = _load(path).get("project", {})
        if proj.get("name") and proj.get("requires-python"):
            projects[_norm(proj["name"])] = (path, floor_of(path), proj.get("dependencies", []))
    out = []
    for name, (path, floor, deps) in sorted(projects.items()):
        for dep in deps:
            m = _NAME_RE.match(dep)
            other = projects.get(_norm(m.group(1))) if m else None
            if other is not None and other[1] > floor:
                out.append(f"{path.relative_to(root).as_posix()}: depends on {m.group(1)}, which "
                           f"needs Python >={_version(other[1])} "
                           f"({other[0].relative_to(root).as_posix()}), but it declares "
                           f">={_version(floor)}")
    return out


def check(root: Path = ROOT, projects: dict = PROJECTS) -> list:
    out = []
    for pyproject, trees in projects.items():
        out += check_project(root, pyproject, trees)
    return out + check_dependencies(root)


def main(argv=None) -> int:
    bad = check()
    for line in bad:
        print(line)
    if bad:
        print(f"python_floor: {len(bad)} violation(s); raise the floor honestly or keep the "
              f"code to it", file=sys.stderr)
        return 1
    print(f"python_floor: ok ({len(PROJECTS)} projects scanned, every dependency floor holds)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
