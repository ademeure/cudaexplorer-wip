"""The import graph make quick selects tests from: which Python files import which, over the units' import roots.

A file's imports are read with `ast` (absolute, relative and `from x import y` forms; an import inside a
function or a `try` counts too), and a module name is matched to every file that the import roots could load
under that name: each unit's pythonpath, make test's IMPORTS, testing/, the test folders and the repo root.
That over-approximates, because a unit's leg puts only its own roots on sys.path, so a quick may run a few
tests more than the change reaches, never fewer through an import. What no import shows (a script run as a
subprocess, a JSON or JavaScript file a test reads) is found by name instead (testing/affected.py).

The parse of each file is cached by size and modification time in <XDG_CACHE_HOME or ~/.cache>/rsi-tier/
imports.json, so a quick after a small edit parses only what changed."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "core") not in sys.path:
    sys.path.append(str(ROOT / "core"))
from rsi_core.io import atomic_write_json  # noqa: E402

CACHE_FORMAT = 1


def tracked_python(root: Path) -> list[str]:
    """Every tracked or untracked-but-not-ignored .py file, repo-relative."""
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                          "--", "*.py"], capture_output=True, check=True, timeout=120).stdout
    return sorted({p for p in out.decode().split("\0") if p and (root / p).is_file()})


def module_names(path: str, roots: list[str]) -> list[str]:
    """The dotted names ``path`` can be imported as from each import root that holds it."""
    names = []
    for r in roots:
        prefix = "" if r in (".", "") else r.rstrip("/") + "/"
        if path.startswith(prefix):
            rel = path[len(prefix):-3]
            parts = rel.split("/")
            if parts[-1] == "__init__":
                parts = parts[:-1]
            if parts and all(p.isidentifier() for p in parts):
                names.append(".".join(parts))
    return names


def parse_imports(text: str, own_module: str | None, is_package: bool) -> list[str]:
    """The module names a file's source imports, relative imports resolved against ``own_module``."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                found.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                if own_module is None:
                    continue
                pkg = own_module.split(".") if is_package else own_module.split(".")[:-1]
                pkg = pkg[:len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                base = ".".join([*pkg, *([base] if base else [])])
            if base:
                parts = base.split(".")
                found.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
                found.update(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
    return sorted(found)


def _cache_path() -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "rsi-tier" / "imports.json"


class Graph:
    """``importers[file]``: the files that import ``file``; ``imports[file]``: the files it imports."""

    def __init__(self, roots: list[str], root: Path | None = None, files: list[str] | None = None):
        root = self.root = root or ROOT
        self.files = files if files is not None else tracked_python(root)
        self.roots = roots
        by_name: dict[str, set] = defaultdict(set)
        names_of: dict[str, list] = {}
        for f in self.files:
            names_of[f] = module_names(f, roots)
            for n in names_of[f]:
                by_name[n].add(f)
        cache_file = _cache_path()
        try:
            cache = json.loads(cache_file.read_text())
            if cache.get("format") != CACHE_FORMAT or cache.get("roots") != roots:
                cache = {}
        except (OSError, ValueError):
            cache = {}
        parsed = cache.get("files", {})
        fresh = {}
        self.imports: dict[str, set] = {}
        self.importers: dict[str, set] = defaultdict(set)
        # {module name: the files that import it}, whether or not a file holds it now, so a deleted module still
        # reaches the files that import it
        self.importers_of_name: dict[str, set] = defaultdict(set)
        for f in self.files:
            st = (root / f).stat()
            stamp = [st.st_size, st.st_mtime_ns]
            row = parsed.get(f)
            if row and row[0] == stamp:
                mods = row[1]
            else:
                own = names_of[f][0] if names_of[f] else None
                mods = parse_imports((root / f).read_text(errors="replace"), own, f.endswith("__init__.py"))
            fresh[f] = [stamp, mods]
            targets = set()
            for m in mods:
                targets |= by_name.get(m, set())
                self.importers_of_name[m].add(f)
            targets.discard(f)
            self.imports[f] = targets
            for t in targets:
                self.importers[t].add(f)
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(cache_file, {"format": CACHE_FORMAT, "roots": roots, "files": fresh}, fsync=False)
        except OSError:
            pass

    def reach(self, changed, depth: int | None = None) -> dict[str, int]:
        """{file: hops} for every file that imports a ``changed`` file, directly (1) or through others. A changed
        file that no longer exists reaches the files that import a name it could be imported as."""
        hops = {f: 0 for f in changed}
        queue = deque(changed)
        while queue:
            f = queue.popleft()
            if depth is not None and hops[f] >= depth:
                continue
            importers = self.importers.get(f, set())
            if f not in self.imports:            # deleted: what imported it is found by its names
                importers = set().union(importers, *(self.importers_of_name.get(n, ())
                                                     for n in module_names(f, self.roots)))
            for g in importers:
                if g not in hops:
                    hops[g] = hops[f] + 1
                    queue.append(g)
        return hops
