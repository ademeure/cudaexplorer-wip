#!/usr/bin/env python3
"""Refuse a worker pool that does not say how its children are started.

Python 3.14 changed the default multiprocessing start method on Linux from
`fork` to `forkserver`. That is not a performance detail: under `fork` a child
inherits the parent's memory, so a worker sees module globals that were set at
RUNTIME -- a loaded schema, an opened row cache, a resolver built during
argument parsing. Under `forkserver` the child re-imports the module fresh and
those globals are simply absent.

The loud failure is what happened to `cross_arch_augment` on 2026-08-01: a
`ConnectionResetError` out of the forkserver. The QUIET failure is the one this
lint exists for -- a worker that finds an unset global, falls back to a default,
and returns a plausible number. Nothing crashes; the answer is just wrong.

So a pool must NAME its start method. `mp_context=`/`context=`,
`get_context("fork").Pool(...)`, or a `ctx = get_context(...)` bound nearby all
count as naming it; inheriting the interpreter default does not. Which method
is right is a per-call-site judgement -- pools that hand large in-memory state
to workers want `fork`, pools that must not inherit a parent's CUDA or oracle
state want `spawn` -- and this lint deliberately does not guess. It only
insists that somebody decided.

    python3 scripts/mp_start_method_lint.py                # lint the tree
    python3 scripts/mp_start_method_lint.py --update-baseline
    python3 scripts/mp_start_method_lint.py --selftest     # prove it can FAIL

The baseline is a record of what was LOOKED AT, not a mute button: an entry
with no reason beside it is not an answer. New sites fail until triaged.
An entry names its site by file, enclosing function, the pool call's own
text and the functions its workers run
(`path::func.inner::Pool(args.workers)->_check`), not by line number: an
edit above a triaged pool is not a new site (seven baseline re-triages in
September were line moves only), while a new pool, a triaged one whose
call changed (its initializer, say), or one whose workers run another
function, is. The older `path:line` form still matches.

Exit codes: 0 clean (or all findings baselined) - 1 new finding - 2 error.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import os
import subprocess
import sys
import unicodedata

import lint_pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(ROOT, "scripts", "mp_start_method_baseline.txt")
POOL_NAMES = {"ProcessPoolExecutor", "Pool"}
CONTEXT_KWARGS = {"mp_context", "context"}
SKIP_DIRS = {".git", "target", "node_modules", "__pycache__", ".venv", "venv"}
#: the header --update-baseline writes when the baseline has none of its own
DEFAULT_HEADER = (
    "# Pool constructions that inherit the interpreter's default\n"
    "# multiprocessing start method. Python 3.14 made that forkserver\n"
    "# on Linux; see scripts/mp_start_method_lint.py for why that is a\n"
    "# correctness question and not a performance one.\n"
    "#\n"
    "# The question per site is only ever: does a worker READ module\n"
    "# state that the PARENT set at runtime? Under fork it inherits it;\n"
    "# under forkserver the child re-imports and the value is gone.\n"
    "# A NEW entry is a real question, not noise: answer it beside the\n"
    "# entry, or name the start method.\n")


def _context_bound_names(tree):
    """Names bound to a get_context(...) result anywhere in the module: an explicit
    choice. Module-wide on purpose: a missed lint costs less than a false one."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if getattr(fn, "attr", getattr(fn, "id", "")) == "get_context":
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
    return names


def _bare_pool(node, bound):
    """The pool name if ``node`` constructs a pool that names no start method."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    if name not in POOL_NAMES:
        return None
    if {k.arg for k in node.keywords if k.arg} & CONTEXT_KWARGS:
        return None
    if isinstance(func, ast.Attribute):
        value = func.value
        if isinstance(value, ast.Call) and getattr(
                value.func, "attr", getattr(value.func, "id", "")) == "get_context":
            return None
        if isinstance(value, ast.Name) and value.id in bound:
            return None
    return name


def _call_text(node):
    """The pool call as the baseline spells it (ast.unparse, hashed when it holds a '#')."""
    text = ast.unparse(node)
    return text if "#" not in text else "sha1:" + hashlib.sha1(text.encode()).hexdigest()[:12]


#: the pool methods whose first argument is the function a worker runs
POOL_METHODS = {"map", "imap", "imap_unordered", "starmap", "map_async", "starmap_async",
                "apply", "apply_async", "submit"}


def _workers(call, scope_node, names):
    """The functions the pool's workers run, chained or through its bound name in
    the enclosing def: a new pool running another worker is a new site."""
    out = set()
    bound = {names[id(call)]} if id(call) in names else set()
    # plain aliases in the same def: `executor = process_pool` (Engine.run)
    changed = bool(bound)
    while changed:
        changed = False
        for n in ast.walk(scope_node):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name) and n.value.id in bound:
                for t in n.targets:
                    if isinstance(t, ast.Name) and t.id not in bound:
                        bound.add(t.id)
                        changed = True
    for n in ast.walk(scope_node):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr in POOL_METHODS and n.args):
            continue
        v = n.func.value
        if v is call or (isinstance(v, ast.Name) and v.id in bound):
            out.add(_call_text(n.args[0]))
    return sorted(out)


def scan_file(path):
    """``[(lineno, pool name, site)]`` in source order; ``site`` is the line-stable
    baseline key, e.g. ``_validate_main::Pool(args.workers)->_check_one`` (``@n``
    for the n-th identical site of a scope)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return []
    # a pool call spells Pool (or ProcessPoolExecutor) in the source, or in its NFKC form, which is
    # how the parser reads a non-ASCII name: a file with neither holds no pool, and parsing every
    # file of the tree was most of the lint's 37 s
    if "Pool" not in text and (text.isascii() or "Pool" not in unicodedata.normalize("NFKC", text)):
        return []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []                      # unparseable is the linters' problem
    bound = _context_bound_names(tree)
    names = {}                         # id(pool call) -> the name it is bound to
    for n in ast.walk(tree):
        if isinstance(n, (ast.With, ast.AsyncWith)):
            for item in n.items:
                if isinstance(item.optional_vars, ast.Name):
                    names[id(item.context_expr)] = item.optional_vars.id
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            names[id(n.value)] = n.targets[0].id
    hits = []

    def visit(node, scope, scope_node):
        for child in ast.iter_child_nodes(node):
            name = _bare_pool(child, bound)
            if name:
                site = f"{'.'.join(scope) or '<module>'}::{_call_text(child)}"
                workers = _workers(child, scope_node, names)
                hits.append((child.lineno, child.col_offset, name,
                             site + ("->" + ",".join(workers) if workers else "")))
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(child, scope + (child.name,), child)
            else:
                visit(child, scope, scope_node)

    visit(tree, (), tree)
    hits.sort()
    out, seen = [], {}
    for lineno, _col, name, site in hits:
        seen[site] = seen.get(site, 0) + 1
        out.append((lineno, name, site if seen[site] == 1 else f"{site}@{seen[site]}"))
    return out


#: git's location variables: an inherited one would list another repo's index, not root's
GIT_LOCATION_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX",
                    "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY")


#: git's pathspec modes: an inherited one would read "*.py" literally and match nothing
GIT_PATHSPEC_ENV = ("GIT_LITERAL_PATHSPECS", "GIT_GLOB_PATHSPECS", "GIT_NOGLOB_PATHSPECS",
                    "GIT_ICASE_PATHSPECS")


def git_env():
    return {k: v for k, v in os.environ.items() if k not in GIT_LOCATION_ENV + GIT_PATHSPEC_ENV}


def picked(root, base=None):
    """The tracked .py files whose bytes hold "Pool", or a byte past ASCII (whose NFKC form may
    spell it), as git grep finds them; None, so that every file is read, when git grep reports
    any error. scan_file finds nothing in any other file, and one git grep reads the tree on many
    threads: reading the 5,800 tracked .py files one by one took 48 s of wall time for 6 s of CPU
    on a loaded box (2026-10-22)."""
    out = set()
    env = {**(git_env() if base is None else base), "LC_ALL": "C"}  # the byte range means bytes
    # each needle names its pattern type, so an inherited grep.patternType cannot change it
    for needle in (["-F", "-e", "Pool"], ["-G", "-e", b"[\x80-\xff]"]):
        r = subprocess.run(["git", "-C", root, "grep", "-l", "-z", "--recurse-submodules",
                            "--no-color", "--no-full-name", *needle, "--", "*.py"],
                           capture_output=True, env=env)
        if r.returncode not in (0, 1) or r.stderr.strip():   # 1 is "no file holds it", unless
            return None                                       # git also could not read one
        out |= {os.fsdecode(q) for q in r.stdout.split(b"\0") if q}
    return out


def walk(root):
    """The tree's own .py files: the ones git's index holds. Scratch that git does not track,
    such as a contributor's git-ignored work/ folder, is not part of the tree,
    so it cannot turn the lint red. A new file counts once it is `git add`ed. A root that git
    cannot list, or that holds no tracked file, is refused rather than passed unread. Only the
    files picked() names are read, and the ones git grep may not read from disk: a file marked
    assume-unchanged or skip-worktree, whose index copy git grep reads, and a tracked symlink,
    which it skips even when the worktree now holds a regular file in its place."""
    r = subprocess.run(["git", "-C", root, "ls-files", "-z", "-v", "-s", "--recurse-submodules"],
                       capture_output=True, env=git_env())
    if r.returncode != 0:
        print(f"[mp-start-method] git cannot list the files of {root}, so there is no tree to "
              f"lint: {r.stderr.decode(errors='replace').strip()}", file=sys.stderr)
        sys.exit(2)
    # each entry is "<tag> <mode> <object> <stage>\t<path>": a lowercase tag is assume-unchanged,
    # "S" skip-worktree, mode 120000 a symlink and 160000 a submodule, whose path git grep skips
    # even when the worktree now holds a regular file there
    entries = [os.fsdecode(p).partition("\t") for p in r.stdout.split(b"\0") if p]
    rels = sorted({path for _h, _t, path in entries})
    flagged = {path for head, _t, path in entries
               if head[0].islower() or head[0] == "S" or head.split()[1] in ("120000", "160000")}
    if not rels:
        print(f"[mp-start-method] {root} holds no file git tracks, so there is nothing to lint",
              file=sys.stderr)
        sys.exit(2)
    hits = picked(root)
    for rel in rels:
        path = os.path.join(root, rel)
        # a file deleted from the worktree but still in the index has nothing to scan
        if (rel.endswith(".py") and not SKIP_DIRS.intersection(rel.split("/")[:-1])
                and os.path.isfile(path) and (hits is None or rel in hits or rel in flagged
                                              or os.path.islink(path))):
            yield path


def load_baseline(path=None):
    """``(keys, header, notes)``: entry keys, the leading comment block and each entry's comment."""
    entries, header, notes = set(), [], {}
    try:
        with open(path or BASELINE, encoding="utf-8") as fh:
            for raw in fh:
                key, _, note = raw.partition("#")
                key = key.strip()
                if key:
                    entries.add(key)
                    notes[key] = note.strip()
                elif not entries:
                    header.append(raw)
    except OSError:
        pass
    return entries, header, notes


def site_key(path, site):
    return f"{path}::{site}"


def collect(root):
    findings = []
    paths = list(walk(root))
    for path, sites in zip(paths, lint_pool.scan_all(scan_file, paths)):
        for lineno, name, site in sites:
            findings.append((os.path.relpath(path, ROOT), lineno, name, site))
    return sorted(findings)


def is_baselined(finding, baseline):
    p, l, _name, site = finding
    # the older `path:line` form still matches entries written before site keys
    return site_key(p, site) in baseline or f"{p}:{l}" in baseline


def main(argv):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    findings = collect(args.root)
    baseline, header, notes = load_baseline()

    if args.update_baseline:
        # the leading comment block is the triage record: keep it verbatim
        with open(BASELINE, "w", encoding="utf-8") as fh:
            fh.write("".join(header) if header else DEFAULT_HEADER)
            for p, l, name, site in findings:
                key = site_key(p, site)
                note = notes.get(key) or notes.get(f"{p}:{l}") or name
                fh.write(f"{key}  # {note}\n")
        print(f"baseline updated: {len(findings)} site(s) -> {BASELINE}")
        return 0

    new = [f for f in findings if not is_baselined(f, baseline)]
    print(f"[mp-start-method] {len(findings)} pool site(s) inherit the default; "
          f"{len(findings) - len(new)} baselined, {len(new)} NEW")
    if not new:
        return 0
    print("\nNEW pool(s) that do not name a start method. Under Python 3.14 the\n"
          "default is forkserver, so a worker relying on a runtime-set module\n"
          "global will not crash -- it will re-import, find the global unset,\n"
          "and return a plausible wrong answer.\n")
    for p, l, name, site in new:
        print(f"  {p}:{l}  {name}(...)  [site {site_key(p, site)}]")
    print("\nName the method: mp_context=get_context(\"fork\") to keep inherited\n"
          "state, or \"spawn\" to guarantee a clean child. If inheriting the\n"
          "default really is right here, record it:\n"
          "  python3 scripts/mp_start_method_lint.py --update-baseline\n"
          "and write the reason beside the entry (after its `#`).")
    return 1


def selftest():
    """A lint that cannot fail is indistinguishable from one that always passes."""
    import tempfile
    cases = [
        ("bare ProcessPoolExecutor", "from concurrent.futures import ProcessPoolExecutor\n"
                                     "p = ProcessPoolExecutor(4)\n", 1),
        ("bare mp.Pool", "import multiprocessing as mp\np = mp.Pool(4)\n", 1),
        ("explicit mp_context", "from concurrent.futures import ProcessPoolExecutor\n"
                                "import multiprocessing as mp\n"
                                "p = ProcessPoolExecutor(4, mp_context=mp.get_context('fork'))\n", 0),
        ("chained get_context", "import multiprocessing as mp\n"
                                "p = mp.get_context('fork').Pool(4)\n", 0),
        ("context bound to a name", "import multiprocessing as mp\n"
                                    "ctx = mp.get_context('spawn')\np = ctx.Pool(4)\n", 0),
        # U+FF30 FULLWIDTH P: the parser folds the name into Pool, the text never spells it
        ("a pool spelled in another script", "import multiprocessing as mp\np = mp.\uff30ool(4)\n", 1),
    ]
    problems = []
    with tempfile.TemporaryDirectory(prefix="mp_lint_selftest_") as td:
        for i, (label, src, want) in enumerate(cases):
            path = os.path.join(td, f"case{i}.py")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(src)
            got = len(scan_file(path))
            ok = "ok  " if got == want else "FAIL"
            print(f"  {ok} {label}: {got} finding(s), expected {want}")
            if got != want:
                problems.append(label)
        # the site key survives a line move and does not carry over to a new pool,
        # a changed call or another worker
        body = ("import multiprocessing as mp\n"
                "class C:\n"
                "    def run(self):\n"
                "        a = mp.Pool(2)\n"
                "        a.map(work, xs)\n"
                "        def inner():\n"
                "            return mp.Pool(3)\n"
                "        with mp.Pool(2) as b:\n"
                "            b.imap_unordered(work, xs)\n"
                "top = mp.Pool(1, initializer=f).map(g, xs)\n")
        want_sites = ["C.run::mp.Pool(2)->work", "C.run.inner::mp.Pool(3)", "C.run::mp.Pool(2)->work@2",
                      "<module>::mp.Pool(1, initializer=f)->g"]
        edited = ("import multiprocessing as mp\n"
                  "top = mp.Pool(1)\n"                              # a new pool
                  "old = mp.get_context('fork').Pool(1, initializer=f)\n")
        # the triaged pool made explicit, beside a new bare pool running another worker
        swapped = ("import multiprocessing as mp\n"
                   "def f(xs):\n"
                   "    with mp.get_context('spawn').Pool(2) as p:\n"
                   "        p.map(safe, xs)\n"
                   "    with mp.Pool(2) as q:\n"
                   "        q.map(unsafe, xs)\n")
        aliased = ("from concurrent.futures import ProcessPoolExecutor\n"
                   "def f(xs):\n"
                   "    process_pool = ProcessPoolExecutor(2)\n"
                   "    executor = process_pool\n"
                   "    return executor.submit(unsafe, xs)\n")
        for label, src, want in (("site keys", body, want_sites),
                                 ("site keys after a line move", "\n\n\n" + body, want_sites),
                                 ("a new pool does not take a triaged pool's key", edited,
                                  ["<module>::mp.Pool(1)"]),
                                 ("a pool running another worker is a new site", swapped,
                                  ["f::mp.Pool(2)->unsafe"]),
                                 ("a worker reached through an alias", aliased,
                                  ["f::ProcessPoolExecutor(2)->unsafe"])):
            path = os.path.join(td, "sites.py")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(src)
            got = [site for _l, _n, site in scan_file(path)]
            ok = "ok  " if got == want else "FAIL"
            print(f"  {ok} {label}: {got}")
            if got != want:
                problems.append(label)
        # only the tree's own files: an untracked or git-ignored file with a bare pool (a
        # contributor's scratch) is not linted, and the same file once added is
        # and a tracked pool under an excluded folder is not linted either
        repo = os.path.join(td, "repo")
        os.makedirs(os.path.join(repo, "work"))
        os.makedirs(os.path.join(repo, "node_modules"))
        bare = "import multiprocessing as mp\np = mp.Pool(4)\n"
        folded = "import multiprocessing as mp\np = mp.\uff30ool(4)\n"   # no "Pool" in its bytes
        for rel, src in (("clean.py", "x = 1\n"), ("scratch.py", bare), ("work/review.py", bare),
                         ("node_modules/vendored.py", bare), (".gitignore", "work/\n"),
                         ("folded.py", folded)):
            with open(os.path.join(repo, rel), "w", encoding="utf-8") as fh:
                fh.write(src)
        git = ["git", "-C", repo]
        subprocess.run([*git, "init", "-q"], check=True, env=git_env())
        subprocess.run([*git, "add", "clean.py", ".gitignore", "node_modules"], check=True,
                       env=git_env())
        untracked = len(collect(repo))
        subprocess.run([*git, "add", "scratch.py"], check=True, env=git_env())
        added = len(collect(repo))
        ok = "ok  " if (untracked, added) == (0, 1) else "FAIL"
        print(f"  {ok} tracked files only: {untracked} finding(s) with the pool untracked or "
              f"ignored, {added} once it is added (expected 0, then 1)")
        if (untracked, added) != (0, 1):
            problems.append("tracked files only")
        # git grep picks the files to read, and must not skip a pool whose bytes never spell
        # "Pool", nor read a file it did not pick
        subprocess.run([*git, "add", "folded.py"], check=True, env=git_env())
        got = sorted(os.path.basename(f) for f, *_r in collect(repo))
        hits = picked(repo)
        ok = "ok  " if got == ["folded.py", "scratch.py"] and hits is not None \
            and "clean.py" not in hits else "FAIL"
        print(f"  {ok} git grep picks the files: {got}, and leaves out clean.py "
              f"(expected folded.py and scratch.py)")
        if not ok.startswith("ok"):
            problems.append("git grep pick")
        # what git grep cannot see is read anyway: a skip-worktree or assume-unchanged file whose
        # index copy is clean, a tracked symlink replaced on disk by a regular file, and a tracked
        # file replaced on disk by a symlink, none of it staged; and a file the pick leaves out is
        # not read
        for rel, src in (("hidden.py", "x = 1\n"), ("same.py", "x = 3\n"), ("target.py", "x = 2\n"),
                         ("r2l.py", "x = 4\n"), ("pool_src.txt", bare)):
            with open(os.path.join(repo, rel), "w", encoding="utf-8") as fh:
                fh.write(src)
        os.symlink("target.py", os.path.join(repo, "link.py"))
        subprocess.run([*git, "add", "hidden.py", "same.py", "target.py", "link.py", "r2l.py"],
                       check=True, env=git_env())
        subprocess.run([*git, "update-index", "--skip-worktree", "hidden.py"], check=True,
                       env=git_env())
        subprocess.run([*git, "update-index", "--assume-unchanged", "same.py"], check=True,
                       env=git_env())
        # a submodule entry whose path the worktree now holds as a regular file
        subprocess.run([*git, "update-index", "--add", "--cacheinfo",
                        "160000,4b825dc642cb6eb9a060e54bf8d69288fbee4904,gitlink.py"],
                       check=True, env=git_env())
        os.remove(os.path.join(repo, "link.py"))
        os.remove(os.path.join(repo, "r2l.py"))
        os.symlink("pool_src.txt", os.path.join(repo, "r2l.py"))
        for rel in ("hidden.py", "same.py", "link.py", "gitlink.py"):
            with open(os.path.join(repo, rel), "w", encoding="utf-8") as fh:
                fh.write(bare)
        got = sorted(os.path.basename(f) for f, *_r in collect(repo))
        want = ["folded.py", "gitlink.py", "hidden.py", "link.py", "r2l.py", "same.py", "scratch.py"]
        read = {os.path.basename(f) for f in walk(repo)}
        ok = "ok  " if got == want and "clean.py" not in read else "FAIL"
        print(f"  {ok} what git grep cannot see is read: {got}, and clean.py is not read "
              f"(expected {want})")
        if not ok.startswith("ok"):
            problems.append("git grep blind spots")
        fixed = picked(repo, {**git_env(), "GIT_CONFIG_COUNT": "1",
                              "GIT_CONFIG_KEY_0": "grep.patternType", "GIT_CONFIG_VALUE_0": "fixed"})
        ok = "ok  " if fixed is not None and "folded.py" in fixed else "FAIL"
        print(f"  {ok} an inherited grep.patternType=fixed still picks folded.py")
        if not ok.startswith("ok"):
            problems.append("inherited grep.patternType")
        if not is_baselined(("x.py", 9, "Pool", "f::Pool(2)"), {"x.py::f::Pool(2)"}) \
                or not is_baselined(("x.py", 9, "Pool", "f::Pool(2)"), {"x.py:9"}) \
                or is_baselined(("x.py", 9, "Pool", "f::Pool(3)"), {"x.py::f::Pool(2)", "x.py:8"}):
            problems.append("baseline matching (site key, legacy path:line, and a miss)")
        else:
            print("  ok   baseline matching: site key, legacy path:line, and a miss")
    if problems:
        print(f"SELFTEST FAILED: {problems}", file=sys.stderr)
        return 2
    print("SELFTEST OK: bare pools are reported, every explicit form is not, "
          "and a site keeps its key across a line move")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
