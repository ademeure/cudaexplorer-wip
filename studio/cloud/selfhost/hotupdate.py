"""Hot update: a code-only fix from a pushed commit to a running self-hosted studio in a minute or
two, without a bundle (docs/self-hosting.md, "Update").

Two halves in one stdlib-only file. ``build`` runs in a checkout of the repo and writes a patch.
``apply`` runs on the server, through ``cudaexplorer update``:

    hotupdate.py build --to SHA --base SHA [--base SHA ...] [--repo DIR] [--out FILE] [--no-fetch]
    hotupdate.py needs --to REV --base REV [--repo DIR]     # exit 3 and why when a full bundle is needed, else 0
    cudaexplorer update PATCH [--no-restart]

``needs`` answers ``build``'s full-bundle question alone, for a commit that need not be on origin yet (a merge
queue can ask it of a candidate before it lands it).

``build`` refuses a commit that is on no origin branch, and a change only a full bundle can carry:
native sources, the natives' recipe, the Python dependencies, the CUDA toolkit pins, the scheduler
bundle's pins, the assembler pin, the torch stubs or the bundle builder itself. It refuses a commit that
tracks the path where each bundle writes the preview's list of page files (preview_build.PAGE_LIST),
which a hot release keeps from its bundle. Otherwise the patch
holds the target commit's whole shipped file list (each path's git mode and blob id), the content of
every shipped file that differs from any base, and the paths the target no longer ships.

``apply`` builds a NEW release directory beside the current one: every file hard-linked from the
current release (so it costs no copy and no disk, until the update writes the bytecode again just
before the start, recompile), the paths that embed the release directory
rewritten, then every shipped file checked against the target's file list and replaced from the
patch where it differs. A carried file, and any file written since the current release was
installed, is checked by its blob id; the rest by kind and size, which the current release's record
vouches for. A release patched by hand, which makes no such claim, has every file checked by blob id.
A file that matches neither the target nor anything the patch carries refuses the update. Nothing is
ever written into a hard-linked file: a replacement is a new file renamed over the link, so the
current release stays as it was, for a rollback. The release record (``.complete``) says what the release is:
``kind: "hot"``, the code commit, the bundle commit its natives, venv, toolchain and scheduler data
came from, and which commit each replaced file came from.

A hot release's directory name is 40 hex characters and the flavor, as every installer expects: the
code commit's first 12 characters, then 28 of a digest of (bundle commit, code commit, flavor). So a
later bundle of the same commit (named ``<commit>-<flavor>``) never takes it for its own.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import installer                                  # noqa: E402  (the same unit, stdlib only)

FORMAT = "kernelgod-hotpatch@2"                  # @2: each shipped entry is [mode, blob id, size]
MANIFEST = "HOTPATCH.json"
FILES = "files/"
APPLIER = "applier/"
# the target commit's own copies of these ride in every patch, so a release from before
# `cudaexplorer update` can run the update once by hand (docs/self-hosting.md, "Update"). They land in one folder, which comes first on that run's import path, and run beside the
# old release's studio/cloud. So a module of studio/cloud that kernelgod.py needs and an older release
# may lack rides too: door_peer.py, which older releases lack. It may ride because it stands
# alone (it imports only the standard library), so the run can take the patch's copy of it beside the
# release's own copies of the other door modules. A module that shares names with those must not be
# added, because the run would take the patch's copy of it and the release's copies of the rest.
APPLIER_FILES = ("studio/cloud/selfhost/hotupdate.py", "studio/cloud/selfhost/installer.py",
                 "studio/cloud/selfhost/kernelgod.py", "studio/cloud/selfhost/_installer_ops.py",
                 "studio/cloud/selfhost/_kg_common.py",
                 "studio/cloud/selfhost/_kg_proc.py", "studio/cloud/selfhost/_kg_supervisor.py",
                 "studio/cloud/selfhost/_kg_service.py", "studio/cloud/selfhost/_kg_admin.py",
                 "studio/cloud/selfhost/_kg_activity.py", "studio/cloud/selfhost/_kg_update.py",
                 "studio/cloud/door_peer.py")
SHA_RE = re.compile(r"[0-9a-f]{40}")
MODES = {"100644", "100755", "120000"}
# git reads the repo named by -C, never one an inherited variable names
_GIT_ENV_DROP = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR",
                 "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE")
# What only a full bundle can change, with why. Each entry is a path or a directory prefix, checked
# against every path that differs between a base and the target, shipped or not: the scheduler's
# pins, for one, never ship in the tree but decide the sched layer. The natives' own source paths
# come from each commit's natives.py (SOURCE_PATHS), so they are not repeated here.
NEEDS_BUNDLE = (
    ("studio/cloud/selfhost/natives.py", "the natives' recipe (natives.py)"),
    ("studio/cloud/selfhost/build_bundle.py", "the bundle builder"),
    ("studio/cloud/selfhost/bundle_tree.py", "the bundle builder's tree export"),
    ("studio/cloud/selfhost/install.sh", "install.sh"),
    ("studio/cloud/selfhost/gcc.lock", "the pinned host compiler (lock layer)"),
    ("scripts/venv_requirements.txt", "the Python dependencies (the release venv)"),
    ("studio/kerneltools/python/kerneltools/cuda_toolchain.py", "the CUDA toolkit pins"),
    ("core/rsi_core/toolkit.py", "the CUDA toolkit version"),
    ("studio/kernelscope/src/lineinfo_split/import_ptxas.json", "the import check's ptxas pins"),
    ("studio/kernelbox/python/kernelbox/_torch_stubs.py", "the torch stubs (stubs layer)"),
    ("studio/kernelbox/python/kernelbox/modal_bins.py", "the pinned sass assembler (bin layer)"),
    ("scheduler/", "the scheduler tables (sched layer)"),
    ("sass-isa/tools/stall/bundle_pins.json", "the scheduler tables' pins (sched layer)"),
    ("sass-isa/tools/stall/bundle_pins.py", "the scheduler tables' check (sched layer)"),
)
HAND_MARK = installer.HAND_MARK                  # a release patched by hand before hot updates existed
BAKED_MARK = ".baked"            # the release's fast-load bake finished (kernelgod.py:bake_release): its arch
PREPARED_MARK = installer.PREPARED_MARK          # what prepare built the release from, checked before it is kept
# what a run writes into a release after prepare built it, so left out of its tree_stamp
RUN_MARKS = (".smoked", ".served", BAKED_MARK, PREPARED_MARK)
# a release's own state, never copied to another
MARKERS = (".complete", HAND_MARK, *RUN_MARKS)
# what a release builds for its own path and code, never copied to another: the header precompile set,
# whose keys and PCHs name the release's own directory and the scanner code it runs
# (installer.build_release_pch), so a hot release builds its own
OWN_BUILDS = ("pch",)
# the guests' scheduler folder, a fast-load cache of its own that the release's bake leaves read-only
# (kernelgod.py:bake_guest_sched)
GUEST_SCHED = installer.GUEST_SCHED
PATCH_MAX = 256 << 20                            # bytes: a patch is a few hundred kB; refuse a huge one
# a file's mtime comes from the kernel's coarse clock, which can trail time.time() by a few ms, so a
# file counts as unwritten since its release's install only when it is older than this before it
# (the few files an update itself writes just before its record are then read again next time)
WRITE_SLACK_S = 2.0
MEMBERS_MAX = 100_000                            # a patch carries a few files; the applier's are eleven
# installer.py is also the release's recipe: these of its names decide what a release holds and where
# its workers find the sources, so a change to one needs a full install. The rest of it (what the
# supervisor imports at run time) ships as a hot update.
INSTALLER = "studio/cloud/selfhost/installer.py"
RECIPE = ("SOURCE_DIRS", "build_release", "build_cuda", "build_compiler", "build_import_ptxas",
          "write_release_pth", "extract", "bundle_info", "foreign_release", "RELEASE_RE", "FORMAT",
          "host_gxx", "gcc_rows", "fetch_checked", "MICROMAMBA", "GXX_MAX", "DRIVER_MIN",
          "IMPORT_PTXAS_SCHEMA")
# The reviewed acceptances of release-recipe changes that change nothing a release holds (a step only an install
# runs), read from the target commit's own tree: each entry names a range of main by its first and last commit, and
# covers a step whose base has the first's recipe and whose target has the last's (recipe_accepted)
ACCEPTED = "studio/cloud/selfhost/recipe_accepted.json"
# path parts no tree layer ships (app.py _NEVER keeps them out), so no patch may name one: a release's
# __pycache__ is its own, which drop_pyc and compileall write
NEVER_PARTS = ("__pycache__", ".git")
# The repo directories the install compiles (installer.build_release), whose bytecode an update writes
# again (recompile). They are listed here rather than read from build_release, because a change to that
# function's text is a change to the release recipe (RECIPE)
RECOMPILED_DIRS = ("core", "studio", "sass-isa/tools")
RECOMPILE_JOBS = 4               # compile workers: the box serves people meanwhile
RECOMPILE_S = 30                 # seconds the rewrite may take: it holds the restart after the countdown ends


class Refused(installer.Refused):
    pass


def say(msg: str) -> None:
    print(f"cudaexplorer update: {msg}", flush=True)


def _under(path: str, prefix: str) -> bool:
    """Whether ``path`` is ``prefix`` itself or lies inside it as a folder: "cudaparsers" holds "cudaparsers/x",
    never "cudaparsers-c/x"."""
    folder = prefix.rstrip("/")
    return path == folder or path.startswith(folder + "/")


def blob_id(data: bytes) -> str:
    """git's blob id of ``data`` (sha1 of "blob <size>\\0" and the bytes)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def file_blob(p: Path) -> "tuple[str, str] | None":
    """(git mode, blob id) of what ``p`` holds, as git would record it, or None when it is absent."""
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode):
        return "120000", blob_id(os.fsencode(os.readlink(p)))
    if not stat.S_ISREG(st.st_mode):
        return "dir", ""
    return ("100755" if st.st_mode & 0o111 else "100644"), blob_id(p.read_bytes())


# --- build: where the repo is ------------------------------------------------------------------

def git(repo: Path, *args: str, binary: bool = False):
    env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_DROP}
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, env=env)
    if r.returncode:
        raise Refused(f"git {' '.join(args[:2])} failed: {r.stderr.decode(errors='replace').strip()[-300:]}")
    return r.stdout if binary else r.stdout.decode()


def commit(repo: Path, rev: str) -> str:
    try:
        return git(repo, "rev-parse", "--verify", "--end-of-options", rev + "^{commit}").strip()
    except Refused:
        # a hot release's directory name is no commit: its first 12 characters are, then a digest
        raise Refused(f"{rev!r} is not a commit in {repo} (for a release, give the code_commit "
                      "`cudaexplorer status` prints, not its directory name)") from None


def ls_tree(repo: Path, sha: str) -> dict:
    """path -> (mode, blob id, size) for every file and symlink in ``sha`` (submodules left out, as
    the bundle's tree export leaves them)."""
    out = {}
    for rec in git(repo, "ls-tree", "-r", "-l", "-z", "--full-tree", sha, binary=True).split(b"\0"):
        if not rec:
            continue
        meta, raw = rec.split(b"\t", 1)
        mode, kind, obj, size = meta.decode().split()
        if kind != "blob":
            continue
        try:
            path = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise Refused(f"{sha[:10]} has a path that is not UTF-8 ({raw[:80]!r}): refused")
        out[path] = (mode, obj, int(size))
    return out


def show(repo: Path, sha: str, path: str) -> "bytes | None":
    env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_DROP}
    r = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:{path}"], capture_output=True, env=env)
    return r.stdout if r.returncode == 0 else None


def shipped(repo: Path, sha: str, tree: dict) -> dict:
    """The part of ``tree`` that the bundle's tree layer ships, by that commit's own filter
    (studio/cloud/app.py:_repo_ignore and scripts/macos/sparse-serve.txt, through
    bundle_tree.studio_filter, as build_bundle.py:stage_tree applies it), less the scheduler tables, which a
    release holds in sched/ and only a full bundle changes."""
    import bundle_tree as bt
    with tempfile.TemporaryDirectory() as t:
        for rel in ("studio/cloud/app.py", "scripts/macos/sparse-serve.txt"):
            data = show(repo, sha, rel)
            if data is None:
                raise Refused(f"{sha[:10]} has no {rel}, so what its bundle ships is unknown")
            (Path(t) / rel).parent.mkdir(parents=True, exist_ok=True)
            (Path(t) / rel).write_bytes(data)
        ignore = bt.studio_filter(Path(t))
        return {p: e for p, e in tree.items() if not ignore(Path(p)) and not p.startswith(bt.SCHEDULER)}


def native_paths(repo: Path, sha: str) -> tuple:
    """That commit's natives.SOURCE_PATHS, read as a literal (build_bundle.py:_natives_constants)."""
    data = show(repo, sha, "studio/cloud/selfhost/natives.py")
    if data is None:
        return ()
    for node in ast.parse(data.decode()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SOURCE_PATHS" for t in node.targets):
            paths = ast.literal_eval(node.value)
            if isinstance(paths, tuple) and all(isinstance(p, str) for p in paths):
                return paths
    raise Refused(f"{sha[:10]}'s natives.py has no SOURCE_PATHS tuple, so its native sources are unknown")


def pins_of(repo: Path, sha: str, path: str) -> list:
    """The requirement lines of a requirements file at ``sha``, comments and blanks left out. Every
    line counts, the ones the studio set skips too: the GPU set takes torch and KernelBox's CUDA
    bindings from the same file (build_bundle.py:gpu_lock)."""
    data = show(repo, sha, path) or b""
    return [x for x in (line.split("#", 1)[0].strip() for line in data.decode().splitlines()) if x]


def _binds(node: ast.AST) -> set:
    """The module-level names a module-level statement binds: a def's or a class's own name, else every name it
    stores, except inside a lambda or a comprehension, whose names are their own (a walrus there binds in the
    module, but goes unseen, as do a default's walrus, a `global` write and an `except ... as` name)."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        return set()
    own = {node.id} if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) else set()
    return own.union(*(_binds(child) for child in ast.iter_child_nodes(node)))


def recipe_of(repo: Path, sha: str) -> dict:
    """{name: its AST} for installer.py's RECIPE names at ``sha``, and for every module-level name
    they reach (a helper such as ``run``, or HAND_MARK through foreign_release), since a change to one
    of those changes the recipe as much. A name's AST is every module-level statement that binds it
    anywhere inside (``SOURCE_DIRS += ...``, an ``if`` or a ``try`` that assigns it, a walrus in another
    name's assignment), and what it reads is reached too (an ``if EXTRA:`` around ``SOURCE_DIRS += EXTRA``).
    A module-level statement that binds no name and names a reached one (a call that changes one in place)
    is kept under "module-level statements", and what it names is reached too. A statement that binds an
    unreached name only reads the reached ones (``KEPT_OLDER_PAIR_RE`` reads RELEASE_RE), so it stays out."""
    data = show(repo, sha, INSTALLER)
    try:
        body = ast.parse(data or b"").body
    except SyntaxError as e:
        raise Refused(f"{sha[:10]}'s {INSTALLER} does not parse ({e}), so its release recipe is unknown")
    defs: dict = {}
    for node in body:
        for n in _binds(node):
            defs.setdefault(n, []).append(node)

    def reaches(nodes) -> list:
        return [x.id for node in nodes for x in ast.walk(node) if isinstance(x, ast.Name) and x.id in defs]

    binding = {id(node) for nodes in defs.values() for node in nodes}
    out, rest, todo = {}, {}, [n for n in RECIPE if n in defs]
    while todo:
        while todo:
            n = todo.pop()
            if n not in out:
                out[n] = "".join(ast.dump(node) for node in defs[n])
                todo += [x for x in reaches(defs[n]) if x not in out]
        for node in body:
            if id(node) in binding or id(node) in rest:
                continue
            if any(isinstance(x, ast.Name) and x.id in out
                   or isinstance(x, ast.alias) and (x.asname or x.name).split(".")[0] in out for x in ast.walk(node)):
                rest[id(node)] = node
                todo += [x for x in reaches([node]) if x not in out]
    if rest:
        out["module-level statements"] = "".join(ast.dump(node) for node in body if id(node) in rest)
    return out


NATIVE = "native sources (natives.py builds them)"


def needs_bundle(repo: Path, bases: list, target: str, trees: dict) -> list:
    """Why a full bundle is needed for the step from each base to ``target``: one line per path."""
    why = []
    rules = list(NEEDS_BUNDLE) + [(p, NATIVE)
                                  for sha in {target, *bases} for p in native_paths(repo, sha)]
    for base in bases:
        diff = {p for p in set(trees[base]) | set(trees[target]) if trees[base].get(p) != trees[target].get(p)}
        for p in sorted(diff):
            for prefix, what in rules:
                if not _under(p, prefix) or (what == NATIVE and p.endswith(".md")):
                    continue           # a guide beside native sources (cudaparsers/AGENTS.md) builds nothing
                if prefix == "scripts/venv_requirements.txt" and \
                        pins_of(repo, base, p) == pins_of(repo, target, p):
                    continue           # a comment or a blank line: every venv's set is the same
                why.append(f"{p}: {what}")
                break
        if trees[base].get(INSTALLER) != trees[target].get(INSTALLER):
            old, new = recipe_of(repo, base), recipe_of(repo, target)
            for n in sorted(set(old) | set(new)):
                if old.get(n) != new.get(n):
                    why.append(f"{INSTALLER}: the release recipe ({n})")
    return sorted(set(why))


def recipe_accepted(repo: Path, bases: list, target: str) -> list:
    """The entries of ``target``'s own ACCEPTED that take the release recipe from every base's to ``target``'s, or []
    when no chain of them does it for one base. An entry {"from", "to", "why", "reviewed"} names a range of main by its
    first and last commit, says why the change is install-only and who reviewed it, and takes a recipe equal to
    ``from``'s to ``to``'s. Both ends are full commit ids on ``target``'s first-parent line, ``from`` the older, so a
    row cannot accept its own change: the queue merges each row with --no-ff, which keeps the row's commits off that
    line. Entries chain, so a bundle commit from before an earlier accepted change still reaches the new recipe."""
    try:
        entries = json.loads(show(repo, target, ACCEPTED) or b"{}").get("accepted")
    except (ValueError, AttributeError):
        return []
    line = {sha: i for i, sha in enumerate(git(repo, "rev-list", "--first-parent", target).split())}  # newest first
    recipes: dict = {}

    def recipe(sha: str) -> tuple:
        if sha not in recipes:
            recipes[sha] = tuple(sorted(recipe_of(repo, sha).items()))
        return recipes[sha]

    steps = []                           # (from's recipe, to's recipe, the entry)
    for e in entries if isinstance(entries, list) else []:
        if not (isinstance(e, dict)
                and all(isinstance(e.get(k), str) and e[k].strip() for k in ("from", "to", "why", "reviewed"))
                and line.get(e["from"], -1) > line.get(e["to"], -1) >= 0):
            continue
        try:
            steps.append((recipe(e["from"]), recipe(e["to"]), e))
        except Refused:                  # an end whose installer.py does not parse
            continue
    goal, got = recipe(target), []
    for base in bases:
        reached = {recipe(base): []}     # each recipe the entries reach from this base's, with the entries taken
        todo = list(reached)
        while todo and goal not in reached:
            at = todo.pop(0)
            for old, new, e in steps:
                if old == at and new not in reached:
                    reached[new] = reached[at] + [e]
                    todo.append(new)
        if goal not in reached:
            return []
        got += [e for e in reached[goal] if e not in got]
    return got


def unaccepted(repo: Path, bases: list, target: str, why: list, accept_recipe: bool = False) -> "tuple[list, list]":
    """(the reasons in ``why`` that still need a full bundle, the release-recipe reasons accepted): recipe reasons
    are accepted when the builder says so (``accept_recipe``) or when a reviewed entry in ACCEPTED covers them, and
    every other reason stands. An accepted reason names the entry that took it."""
    recipe = [w for w in why if w.startswith(f"{INSTALLER}: the release recipe")]
    if not recipe:
        return why, []
    if accept_recipe:
        return [w for w in why if w not in recipe], recipe
    entries = recipe_accepted(repo, bases, target)
    if not entries:
        return why, []
    took = "; ".join(dict.fromkeys(f"{e['from'][:10]}..{e['to'][:10]}" for e in entries))
    return [w for w in why if w not in recipe], [f"{w}, accepted in {ACCEPTED} ({took})" for w in recipe]


def on_origin(repo: Path, sha: str, fetch: bool) -> list:
    """The origin branches that hold ``sha`` (after a fetch, unless ``fetch`` is False)."""
    if fetch:
        git(repo, "fetch", "--quiet", "origin")
    out = git(repo, "for-each-ref", "--contains", sha, "--format=%(refname:short)", "refs/remotes/origin")
    return sorted(b for b in out.split() if b != "origin/HEAD")


def build(repo: Path, target_rev: str, base_revs: list, out: Path, fetch: bool = True,
          accept_recipe: bool = False) -> dict:
    """Write the patch from ``base_revs`` to ``target_rev`` at ``out`` ("-" for stdout); returns its
    manifest. Refused when the target is on no origin branch or a full bundle is needed.
    ``accept_recipe``: the builder checked that a change to installer.py's release recipe changes
    nothing a release holds (an install-time step, say), so that one reason ships, recorded in the
    patch and in the release it makes; every other reason still refuses. A reviewed entry in the
    target's own ACCEPTED that covers the change does the same (recipe_accepted)."""
    t0 = time.monotonic()
    repo = Path(repo)
    target = commit(repo, target_rev)
    bases = sorted({commit(repo, b) for b in base_revs})
    if not bases:
        raise Refused("give the release's code commit with --base (`cudaexplorer status` prints it)")
    branches = on_origin(repo, target, fetch)
    if not branches:
        raise Refused(f"{target[:10]} is on no origin branch: push it first")
    trees = {sha: ls_tree(repo, sha) for sha in {target, *bases}}
    sys.path.insert(0, str(HERE.parent))
    import bundle_tree as bt
    import preview_build
    if preview_build.PAGE_LIST in trees[target]:
        # a hot release keeps the list its bundle wrote; a patch that carried the commit's file would replace it
        raise Refused(f"{target[:10]} tracks {preview_build.PAGE_LIST}, where each bundle writes the list of its "
                      f"commit's page files (build_bundle.py stage_page_list), so a patch would put the commit's own "
                      f"file in place of the bundle's list: remove it from the commit")
    why, accepted = unaccepted(repo, bases, target, needs_bundle(repo, bases, target, trees), accept_recipe)
    for w in accepted:
        print(f"[hotpatch] accepted: {w}", file=sys.stderr, flush=True)    # stdout may be the patch
    if why:
        raise Refused("this change needs a full bundle, not a hot update:\n  " + "\n  ".join(why))
    # shipped() leaves the scheduler tables out, since a release holds them in sched/, so a change to them that got
    # past the reasons above (one an accepted recipe names, say) would be dropped from the patch without a word
    tables = sorted({p for b in bases for p in set(trees[b]) | set(trees[target])
                     if p.startswith(bt.SCHEDULER) and trees[b].get(p) != trees[target].get(p)})
    if tables:
        raise Refused("this change needs a full bundle, not a hot update: a patch never carries the scheduler "
                      "tables, which a release holds in sched/:\n  " + "\n  ".join(tables))
    ship = {sha: shipped(repo, sha, trees[sha]) for sha in {target, *bases}}
    want = ship[target]
    carry = sorted(p for p, e in want.items() if any(ship[b].get(p) != e for b in bases))
    gone = sorted({p for b in bases for p in ship[b]} - set(want))
    for p in carry:
        if want[p][0] not in MODES:
            raise Refused(f"{p} has git mode {want[p][0]}, which a release cannot hold")
    with tempfile.TemporaryDirectory() as t:
        stage = Path(t) / "stage"
        for p in carry:
            data = show(repo, target, p)
            if data is None or blob_id(data) != want[p][1]:
                raise Refused(f"git show {target[:10]}:{p} did not give its blob {want[p][1][:10]}")
            d = stage / p
            d.parent.mkdir(parents=True, exist_ok=True)
            if want[p][0] == "120000":
                os.symlink(os.fsdecode(data), d)
            else:
                d.write_bytes(data)
                d.chmod(0o755 if want[p][0] == "100755" else 0o644)
        hits = bt.scan(stage) if stage.is_dir() else []
        if hits:
            raise Refused("refused, these look like secrets:\n  " + "\n  ".join(hits))
        man = {"format": FORMAT, "target": target, "bases": bases, "branches": branches,
               "on_main": "origin/main" in branches,
               "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "shipped": {p: list(e) for p, e in sorted(want.items())},
               "carry": carry, "deleted": gone, "accepted": accepted,
               # the removed preset re-bake's field, always empty: an applier from before its
               # removal refuses a manifest without it, and this one never reads it
               "presets": {"parts": [], "paths": []}}
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
            data = (json.dumps(man, indent=1) + "\n").encode()
            ti = tarfile.TarInfo(MANIFEST)
            ti.size, ti.mtime, ti.mode = len(data), int(time.time()), 0o644
            tf.addfile(ti, io.BytesIO(data))
            for p in carry:
                tf.add(stage / p, arcname=FILES + p, recursive=False)
            for p in APPLIER_FILES:
                data = show(repo, target, p)
                if data is not None:
                    ti = tarfile.TarInfo(APPLIER + Path(p).name)
                    ti.size, ti.mtime, ti.mode = len(data), int(time.time()), 0o644
                    tf.addfile(ti, io.BytesIO(data))
        blob = buf.getvalue()
    if str(out) == "-":
        sys.stdout.buffer.write(blob)
        sys.stdout.buffer.flush()
    else:
        Path(out).write_bytes(blob)
    print(f"[hotpatch] {target[:10]} from {', '.join(b[:10] for b in bases)}: {len(carry)} file(s) "
          f"carried, {len(gone)} removed, {len(want)} shipped, {len(blob) / 1e3:.0f} kB, "
          f"{'on origin/main' if man['on_main'] else 'on ' + ', '.join(branches[:3])}, "
          f"{time.monotonic() - t0:.1f} s",
          file=sys.stderr, flush=True)
    return man


# --- apply: on the server -----------------------------------------------------------------------

def _read_capped(f) -> bytes:
    """What ``f`` gives, up to one chunk past PATCH_MAX. A chunk is what is there (read1), and none is
    asked for once past the cap, so a pipe or FIFO left open, which no size bounds, is not waited on,
    and no buffer of the cap's size is reserved (read(PATCH_MAX + 1) reserves it all)."""
    parts, n = [], 0
    while n <= PATCH_MAX and (chunk := f.read1(1 << 20)):
        n += len(chunk)
        parts.append(chunk)
    return b"".join(parts)


class Patch:
    """A patch read whole and checked: its manifest's shape, and every carried file's blob id."""

    def __init__(self, path: "str | Path"):
        try:
            self._load(path)
        except MemoryError:
            # this server's limit, not the patch's fault (a hot patch is a few hundred kB)
            raise Refused("this server ran out of memory while reading the patch: free some, or raise "
                          "the service's memory limit, and run it again") from None
        except Exception as e:
            # a patch is bytes from elsewhere: whatever else reading it raises (gzip, tar or the
            # manifest's shape) makes it a malformed patch, refused by name, not a traceback; the cause
            # stays chained, in case it is the applier's own bug
            raise Refused(f"the patch is malformed ({type(e).__name__}: {e}): refused") from e

    def _load(self, path: "str | Path") -> None:
        if str(path) == "-":
            try:
                raw = _read_capped(sys.stdin.buffer)
            except (OSError, AttributeError, ValueError) as e:   # stdin closed: None, or a closed file
                raise Refused(f"cannot read the patch from stdin: {e}") from None
        else:
            try:
                with open(path, "rb") as f:
                    if os.fstat(f.fileno()).st_size > PATCH_MAX:
                        raise Refused(f"the patch is over {PATCH_MAX >> 20} MB, which no hot patch is: refused")
                    raw = _read_capped(f)     # a FIFO or device says size 0, and a file can grow
            except OSError as e:
                raise Refused(f"cannot read the patch {path}: {e.strerror or e}") from None
        if len(raw) > PATCH_MAX:
            raise Refused(f"the patch is over {PATCH_MAX >> 20} MB, which no hot patch is: refused")
        self.files: dict = {}             # path -> (mode, bytes)
        self.man: "dict | None" = None
        # unpacked under the cap before tar reads a header, so no part of the archive (a pax header
        # included) can grow past it
        chunks, n = [], 0
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
                while chunk := gz.read(1 << 20):       # a chunk at a time: no buffer of the cap's size
                    n += len(chunk)
                    if n > PATCH_MAX:
                        raise Refused(f"the patch unpacks to over {PATCH_MAX >> 20} MB, which no hot "
                                      "patch does: refused")
                    chunks.append(chunk)
        except (OSError, EOFError, zlib.error) as e:
            raise Refused(f"the patch is not a gzip file ({e}): refused")
        tar = b"".join(chunks)
        try:
            with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as tf:
                # one header at a time, each checked before tar reads the next: a sparse member's size
                # is what it unpacks to, which its few stored bytes do not bound, and a negative one
                # sends tar back to the same header for ever
                members, total = [], 0
                while (m := tf.next()) is not None:
                    if m.size < 0:
                        raise Refused(f"the patch holds {m.name!r} with a negative size, which no hot "
                                      "patch does: refused")
                    if m.issparse():
                        raise Refused(f"the patch holds {m.name!r} as a sparse file, which no hot patch "
                                      "does: refused")
                    total += m.size
                    if total > PATCH_MAX or len(members) >= MEMBERS_MAX:
                        raise Refused(f"the patch unpacks to over {PATCH_MAX >> 20} MB or {MEMBERS_MAX} "
                                      "files, which no hot patch does: refused")
                    members.append(m)
                for m in members:
                    if m.name == MANIFEST and m.isfile():
                        self.man = json.loads(tf.extractfile(m).read())
                    elif m.name.startswith(FILES) and (m.isfile() or m.issym()):
                        rel = m.name[len(FILES):]
                        self.files[rel] = (("120000", os.fsencode(m.linkname)) if m.issym() else
                                           ("100755" if m.mode & 0o111 else "100644", tf.extractfile(m).read()))
                    elif m.name.startswith(APPLIER) and m.isfile():
                        continue
                    else:
                        raise Refused(f"the patch holds {m.name!r}, which no patch carries: refused")
        except (tarfile.TarError, ValueError, RecursionError) as e:
            # RecursionError: tar reads a chain of long-name headers by recursion, before next() returns
            raise Refused(f"the patch is not a readable tar ({type(e).__name__}: {e}): refused")
        m = self.man
        if not isinstance(m, dict) or not str(m.get("format", "")).startswith("kernelgod-hotpatch@"):
            raise Refused("this is not a hot patch (hotupdate.py build writes one)")
        if m["format"] != FORMAT:
            raise Refused(f"this patch is {m['format']}, and this applier reads {FORMAT}: build it with "
                          "the hotupdate.py of the commit the server runs, or apply it with the patch's "
                          "own applier (docs/self-hosting.md, under Update)")
        lists = [m.get(k, []) for k in ("deleted", "carry", "branches", "accepted", "bases")]
        if not all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in lists) or \
                not isinstance(m.get("on_main", False), bool):
            raise Refused("the patch's manifest has a field of the wrong type: refused")
        if not SHA_RE.fullmatch(str(m.get("target"))) or not m.get("bases") or \
                not all(SHA_RE.fullmatch(str(b)) for b in m["bases"]):
            raise Refused("the patch's target or bases are not commit shas")
        ship = m.get("shipped")
        if not isinstance(ship, dict) or not ship:
            raise Refused("the patch lists no shipped files")
        for p, e in ship.items():
            if not _safe_rel(p) or not (isinstance(e, list) and len(e) == 3 and e[0] in MODES
                                        and re.fullmatch(r"[0-9a-f]{40}", str(e[1]))
                                        and type(e[2]) is int and e[2] >= 0):
                raise Refused(f"the patch's entry for {p!r} is malformed: refused")
        for p in m.get("deleted") or []:
            if not _safe_rel(p) or p in ship:
                raise Refused(f"the patch's deleted path {p!r} is malformed: refused")
        # a git tree never holds a path under one of its own symlinks or files, so a patch that does
        # would write through that link (a deleted path under one is the old layout's, removed first)
        for p in ship:
            parts = p.split("/")
            for i in range(1, len(parts)):
                if "/".join(parts[:i]) in ship:
                    raise Refused(f"the patch's path {p!r} lies under {'/'.join(parts[:i])!r}, which it "
                                  "ships as a file or symlink: refused")
        if set(self.files) != set(m.get("carry") or []):
            raise Refused("the patch's files are not the ones its manifest lists: refused")
        for p, (mode, data) in self.files.items():
            if p not in ship or [mode, blob_id(data), len(data)] != ship[p]:
                raise Refused(f"the patch's copy of {p} is not the target's blob: refused")
        self.target, self.bases = m["target"], m["bases"]


def _safe_rel(p) -> bool:
    return (isinstance(p, str) and p and not p.startswith("/") and "\0" not in p
            and all(part not in ("", ".", "..", *NEVER_PARTS) for part in p.split("/")))


def record(rel: Path) -> dict:
    """A release's record (its .complete), {} when it has none or cannot be read."""
    try:
        rec = json.loads((rel / ".complete").read_text())
    except (OSError, ValueError):
        return {}
    return rec if isinstance(rec, dict) else {}


def identity(rel: Path) -> dict:
    """What release ``rel`` is, from its record and name: kind (bundle, hot or hand-patched), the
    commit its sources are (code_commit, None when unknown), the bundle commit its natives, venv and
    data came from, and any problem with it (a name its record does not give, no record)."""
    rec, name = record(rel), rel.name
    m = installer.RELEASE_RE.fullmatch(name)
    out = {"release": name, "kind": None, "code_commit": None, "bundle_commit": None, "problems": []}
    if not m:
        out["problems"].append(f"{name} is not a release name (40 hex characters and -cpu or -gpu)")
        return out
    flavor = m.group(1)
    if not rec:
        out["problems"].append(f"{name} has no readable .complete record")
        return out
    bundle = rec.get("commit")
    if not SHA_RE.fullmatch(str(bundle)):
        out["problems"].append(f"{name}'s record names no bundle commit")
        return out
    out["bundle_commit"] = bundle
    hot = rec.get("hot")
    if (rel / HAND_MARK).exists():
        # patched by hand (before hot updates existed, or after one): its sources are some bundle's
        # or hot release's plus a fix no record names, so no commit is claimed for them
        out["kind"] = "hand-patched"
        if rec.get("kind") == "hot" and isinstance(hot, dict) and SHA_RE.fullmatch(str(hot.get("code_commit"))):
            out["recorded_code_commit"] = hot["code_commit"]
    elif rec.get("kind") == "hot" and isinstance(hot, dict):
        out["kind"], code = "hot", hot.get("code_commit")
        out["code_commit"] = code if SHA_RE.fullmatch(str(code)) else None
        if out["code_commit"] is None:
            out["problems"].append(f"{name}'s hot record names no code commit")
        elif name != hot_name(bundle, code, flavor):
            out["problems"].append(f"{name} is not the name its hot record gives ({hot_name(bundle, code, flavor)})")
        out.update(on_main=hot.get("on_main"), hot_files=len(hot.get("files") or {}),
                   updated_at=hot.get("updated_at"))
    else:
        out["kind"], out["code_commit"] = "bundle", bundle
        if name != f"{bundle}-{flavor}":
            out["problems"].append(f"{name} is not the name its bundle record gives ({bundle}-{flavor})")
    return out


def hot_name(bundle: str, code: str, flavor: str) -> str:
    """A hot release's directory name: 40 hex characters and the flavor, as RELEASE_RE wants. The
    code commit's first 12 characters lead, so a listing shows the code; the rest is a digest of
    what the release is, so a bundle of the same commit (``<commit>-<flavor>``) never shares it."""
    dg = hashlib.sha256(f"kernelgod-hot\0{bundle}\0{code}\0{flavor}".encode()).hexdigest()
    return f"{code[:12]}{dg[:28]}-{flavor}"


def link_tree(src: Path, dst: Path) -> int:
    """Leave the release's markers, header precompile set and inline SASS reference behind.
    The scheduler's fast-load cache (sched/_fastload) comes along, so the new release reuses every
    entry its code and inputs still match. Each of its files is written by a replace into a
    new inode, but for the answer stores (sass_sched/rowrw.py:_Store.add), which append in place, so
    those are left out: their keys name the release's own trees (rowrw._inputs), so the new release
    could never read them, and an answer it appends never reaches the old release's file, which a
    rollback runs again. Its lock files are left out too, so a bake of the new release never waits on
    the old serve's lock, or it on the bake's; each is made again when a writer first takes it.
    The guests' scheduler folder (GUEST_SCHED) comes along by the same rules, so the new release's bake
    reads every entry that still matches, but it is left writable, which tells the guest serve that it is
    not complete until the new release's own bake has checked it (kernelgod.py:bake_guest_sched)."""
    n = installer.link_tree(src, dst, skip=(*MARKERS, *OWN_BUILDS), leave=_left_behind)
    installer.writable_guest_sched(dst)
    return n


def _left_behind(rel: str) -> bool:
    if rel == f"{installer.INLINE_SASS}/reference.json":
        return True
    return rel.startswith(("sched/_fastload/", f"{GUEST_SCHED}/")) and rel.endswith((".jsonl", ".lock"))


def tree_stamp(rel: Path) -> str:
    """A digest of release ``rel`` as prepare left it: each directory's path, each link's target, and
    each file's inode, size, mode, mtime and ctime, so a file added, removed, replaced or written since
    changes it, even when the write keeps its size and sets its mtime back, as no write can set its
    ctime back. What a run writes there later is left out: the markers in RUN_MARKS, the fast-load
    caches (sched/_fastload and the guests' GUEST_SCHED), each of whose entries checks its own inputs
    and code, and bytecode
    (__pycache__), which Python writes beside a source it imports and checks against it before use.
    A run of the release writes none (child_env sets PYTHONDONTWRITEBYTECODE), but a command of the
    current one may, such as the `cudaexplorer notice` the release window gives between the two runs."""
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(rel):
        here = os.path.relpath(dirpath, rel)
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__"
                             and os.path.join(here, d) != "sched/_fastload" and (here, d) != (".", GUEST_SCHED))
        for name in sorted(dirnames + filenames):
            if here == "." and name in RUN_MARKS:
                continue
            p = os.path.join(dirpath, name)
            st = os.lstat(p)
            what = (os.readlink(p) if stat.S_ISLNK(st.st_mode) else "dir" if stat.S_ISDIR(st.st_mode)
                    else f"{st.st_ino} {st.st_size} {st.st_mode:o} {st.st_mtime_ns} {st.st_ctime_ns}")
            h.update(os.fsencode(f"{here}/{name}\0{what}\n"))
    return h.hexdigest()


def cache_stamp(rel: Path) -> str:
    """A digest of what release ``rel``'s fast-load caches hold, its bundle's and the guests' folder
    (GUEST_SCHED): each file's path, inode and size. A writer replaces an entry by a new file renamed
    into place and the retention sweep removes one, so either changes it, while a read, which may
    refresh an entry's time, does not. The answer stores, appended in place, the lock files and the
    sweep's stamp are left out."""
    h = hashlib.sha256()
    # the bundle's entries by their path in its _fastload and the guests' under the folder's name, so a
    # release without the guests' folder keeps the digest it had before the folder existed
    for root, prefix in ((rel / "sched" / "_fastload", ""), (rel / GUEST_SCHED, f"{GUEST_SCHED}/")):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for name in sorted(filenames):
                if name.endswith((".jsonl", ".lock")) or name == ".last_sweep":
                    continue
                p = os.path.join(dirpath, name)
                st = os.lstat(p)
                h.update(os.fsencode(f"{prefix}{os.path.relpath(p, root)}\0{st.st_ino} {st.st_size}\n"))
    return h.hexdigest()


def still_prepared(cur: Path, new: Path, patch: Patch) -> "tuple[dict | None, str]":
    """Whether ``new``, which an earlier run of prepare built (`cudaexplorer update --bake-only` leaves
    one, baked), is what this run would build: (its PREPARED_MARK, "") when it is, so the update
    keeps it with what its bake wrote, else (None, why not). Checked, never trusted: the mark names
    the current release and this patch's manifest, and both trees are as that run left them
    (tree_stamp), so nothing was added, removed, replaced or written in either since."""
    try:
        was = json.loads((new / PREPARED_MARK).read_text())
    except (OSError, ValueError):
        return None, f"it has no readable {PREPARED_MARK}"
    if not isinstance(was, dict):
        return None, f"its {PREPARED_MARK} is not a record"
    # the cheap checks first: a tree's walk reads every inode of the release
    for key, what, now in (("from", "the release it was built from", lambda: cur.name),
                           ("patch", "the patch", lambda: digest(patch)),
                           ("from_tree", "the current release's tree", lambda: tree_stamp(cur)),
                           ("tree", "its own tree", lambda: tree_stamp(new))):
        if was.get(key) != now():
            return None, f"{what} changed since it was built"
    return was, ""


def digest(patch: Patch) -> str:
    """The patch's manifest's digest: its target, bases and every shipped file's blob."""
    return hashlib.sha256(json.dumps(patch.man, sort_keys=True).encode()).hexdigest()


_replace, _replace_link, repoint = installer.replace_file, installer.replace_link, installer.repoint


def _drop_cached_pages(path: Path) -> None:
    """A written file on the disk and out of memory, so the next read of it comes from the disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)                            # a write the disk did not take raises here
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass                                # no such call here: the read may come from memory
    finally:
        os.close(fd)


def write_checked(dst: Path, p: str, fmode: str, data: bytes, blob: str) -> None:
    """Write one file the patch carries and read it back from the disk: what git would record for it must be the
    patch's (mode, blob). One that reads back otherwise is written again, up to installer.REWRITE_TRIES times in all,
    each time after checking that the patch's own bytes still hash to that blob; one that still differs refuses, so
    nothing switches to a release with a file the patch did not ship (one bit of a written file has been seen to flip
    on its way to the disk, and such flips are worked around, not given up on at the first)."""
    have = None
    for attempt in range(1, installer.REWRITE_TRIES + 1):
        if blob_id(data) != blob:
            raise Refused(f"{p}: the patch's own bytes no longer hash to its blob {blob[:12]} in this process's "
                          "memory, so nothing was switched")
        if fmode == "120000":
            _replace_link(dst, data)
        else:
            _replace(dst, data, 0o755 if fmode == "100755" else 0o644)
            _drop_cached_pages(dst)            # so the read below comes from the disk (installer.disk_sha256)
        have = file_blob(dst)
        if have == (fmode, blob):
            if attempt > 1:
                say(f"{p} matches the patch after {attempt} writes")
            return
        say(f"{p} read back as blob {(have or ('', 'none'))[1][:12]}, not the patch's {blob[:12]}: written again")
    raise Refused(f"{p} still read back as other bytes than the patch's after {installer.REWRITE_TRIES} writes (blob "
                  f"{(have or ('', 'none'))[1][:12]}, not {blob[:12]}): this machine's disk or memory changes what is "
                  "written, so nothing was switched")


def drop_pyc(py: Path) -> None:
    """The compiled copies of ``py`` (its __pycache__/<stem>.*.pyc): a stale one of a replaced or
    removed source. Unlinking drops only this release's link."""
    cache = py.parent / "__pycache__"
    if cache.is_symlink():
        raise Refused(f"{cache} is a symlink, so its bytecode would be written elsewhere: refused")
    if cache.is_dir():
        for c in cache.glob(f"{py.stem}.*.pyc"):
            if c.name.split(".")[0] == py.stem:
                c.unlink(missing_ok=True)


def same_size(p: Path, mode: str, size: int, installed: float) -> bool:
    """``p`` is of git ``mode`` (a symlink, or a file with or without its exec bit) and ``size``, and
    unwritten since its release was installed at ``installed``: what a stat says, with no byte read.
    Releases share files by hard link, so a hand fix written into one file (``cp`` over it, an
    editor) changes it in every release that links it, the ones with no hand-patch mark too; its
    mtime then is newer than their install, which sends it to the content check."""
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return False
    if st.st_mtime > installed - WRITE_SLACK_S:
        return False
    if mode == "120000":
        return stat.S_ISLNK(st.st_mode) and len(os.fsencode(os.readlink(p))) == size
    return (stat.S_ISREG(st.st_mode) and st.st_size == size
            and bool(st.st_mode & 0o111) == (mode == "100755"))


def differs(rel: Path, shipped: dict, installed: "float | None" = None) -> list:
    """The shipped paths whose content in release ``rel`` is not the target's: by a stat each one
    unwritten since ``installed``, by content the rest (every file, when ``installed`` is None)."""
    return [p for p, (mode, blob, size) in shipped.items()
            if not (installed is not None and same_size(rel / "repo" / p, mode, size, installed))
            and file_blob(rel / "repo" / p) != (mode, blob)]


def install_time(rec: dict) -> "float | None":
    """The time a release's files were last trusted to be its own: its record's ``installed``, which a
    hot update takes before it links anything and the installer after its last write."""
    v = rec.get("installed")
    return float(v) if type(v) in (int, float) else None


def prepare(home: Path, patch: Patch, verify_all: bool = False) -> dict:
    """Build the new release from the current one and the patch, checked; switch nothing. Every file
    the patch carries, and every file written since the current release was installed, is checked
    by content; every other shipped file by its kind and size. A release whose record makes no
    claim (patched by hand), or ``verify_all``, has every shipped file checked by content (reading
    the whole tree, about 650 MB). Returns what happened: the release paths, the changed paths and
    the timings."""
    t0 = time.monotonic()
    releases = (home / "releases").resolve()
    cur = (home / "current").resolve()
    if cur.parent != releases or not (cur / ".complete").is_file():
        raise Refused(f"the current release {cur} is not a complete release under {releases}")
    me = identity(cur)
    if me["problems"]:
        raise Refused(f"the current release does not say what it is: {'; '.join(me['problems'])}")
    flavor = installer.RELEASE_RE.fullmatch(cur.name).group(1)
    bundle, target = me["bundle_commit"], patch.target
    name = hot_name(bundle, target, flavor)
    out = {"from": cur.name, "to": name, "target": target, "bundle": bundle, "kind_from": me["kind"]}
    if releases / name == cur:
        if me["kind"] == "hand-patched":
            raise Refused(f"the current release {cur.name[:12]} is this patch's, patched by hand since: "
                          "build a patch to a newer commit (with --base of its fix), or roll back")
        # a stat of each file, and the content of any written since the update (all with verify_all)
        bad = differs(cur, patch.man["shipped"], None if verify_all else install_time(record(cur)))
        if bad:
            raise Refused(f"the current release {cur.name[:12]} differs from {target[:10]} in {len(bad)} "
                          f"file(s) ({', '.join(bad[:5])}): it was changed after its update, so roll back, "
                          "or install a bundle")
        installer.build_sass_reference(cur, home, reuse=True)
        out["noop"] = True                 # this very update already runs
        return out
    if me["kind"] == "hand-patched":
        # its sources are its bundle's (or its hot update's) plus a fix no record names: the patch
        # must start from both
        start = me.get("recorded_code_commit") or bundle
        if start not in patch.bases or len(patch.bases) < 2:
            raise Refused(f"this release was patched by hand on {start[:10]}: build the patch with "
                          f"--base {start} and --base of the fix it was patched with")
    elif me["code_commit"] not in patch.bases:
        raise Refused(f"the patch was built from {', '.join(b[:10] for b in patch.bases)}, but this "
                      f"release is {me['kind']} code {me['code_commit'][:10]} on bundle {bundle[:10]}: "
                      f"build it with --base {me['code_commit']}")
    new = releases / name
    prev = home / "previous"
    if prev.is_symlink() and prev.resolve() == new.resolve() and \
            any((new / m).is_file() for m in (".smoked", ".served")) and not identity(new)["problems"]:
        # one rollback would take; one it refuses (an update put back before it served) is built again
        raise Refused(f"{name[:12]} is the previous release, which `cudaexplorer rollback` goes back to: "
                      "run that instead (an update would build it again, losing what rollback checks)")
    for rec_path in (home / "run/supervisor.json",):
        try:
            if json.loads(rec_path.read_text()).get("release") == name:
                raise Refused(f"the running supervisor runs from {name[:12]}, so it is not built again: "
                              "`cudaexplorer start` restarts it from the current release first")
        except (OSError, ValueError, AttributeError):
            pass
    if (cur / "repo").is_symlink() or not (cur / "repo").is_dir():
        # the new release would share the link, so every write below would land in what it names
        raise Refused(f"{cur.name[:12]}'s repo is not a directory of its own, so an update would write "
                      "through it: install a bundle")
    # a directory of this name from an earlier try is kept when it is just what this run would build,
    # such as the release `cudaexplorer update --bake-only` built and baked before a release window
    # counted down, and is built again from scratch otherwise (a dry run, an update that was put
    # back, one changed since), because what it holds was checked against the release current then.
    # verify_all asks for every file's content to be checked, which only a fresh build does
    if new.is_dir() and not new.is_symlink() and (new / PREPARED_MARK).exists():
        was, why = still_prepared(cur, new, patch) if not verify_all else (None, "--verify-all checks every file")
        if was is not None:
            out.update(new=str(new), changed=was.get("changed") or [], repointed=was.get("repointed") or [],
                       linked_files=was.get("linked_files"), pch=was.get("pch"), kept=True,
                       timings={"link_s": 0, "patch_s": 0, "build_s": round(time.monotonic() - t0, 2)})
            return out
        say(f"{name[:12]}, which an earlier run built, is built again: {why}")
    if new.exists() or new.is_symlink():
        if new.is_dir() and not new.is_symlink():
            installer.writable_guest_sched(new)      # a baked release's guests' folder is read-only
            shutil.rmtree(new)
        else:
            new.unlink()
    # the new release's install time, before it shares a single inode: a file written from here on
    # (by hand, through any release that links it, or by this update) is newer, so read next time
    started = time.time()
    nfiles = link_tree(cur, new)
    t_link = time.monotonic()
    fixed = repoint(cur, new, [cur, home / "releases" / cur.name, home.resolve() / "releases" / cur.name])
    repo = new / "repo"
    changed, compiled = [], []

    def link_above(p: str) -> "Path | None":
        # the first directory above ``p`` that is a symlink in this release: nothing is written or
        # removed through one, into another release or out of this one
        cur_dir = repo
        for part in p.split("/")[:-1]:
            cur_dir = cur_dir / part
            if cur_dir.is_symlink():
                return cur_dir
        return None
    # first what the target no longer ships, so a path that changed kind (a symlink or a file that
    # became a directory) is gone before what replaces it is written
    for p in patch.man.get("deleted") or []:
        if link_above(p) is not None:
            continue                       # not in this release: it is in what the link names
        dst = repo / p
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
            changed.append(p)
            if p.endswith(".py"):
                drop_pyc(dst)
    # files no commit ships (the natives, the first seed's work/, bytecode) are carried as they are:
    # what checks a release's sources is the shipped list, so a file added by hand goes unseen
    installed = install_time(record(cur))
    # a record with no install time cannot say which files were written after it
    full = verify_all or me["kind"] == "hand-patched" or installed is None
    for p, (mode, blob, size) in patch.man["shipped"].items():
        if (above := link_above(p)) is not None:
            raise Refused(f"{p}: {above.relative_to(repo)} is a symlink in this release, so the update "
                          "would write through it: refused")
        dst = repo / p
        for parent in list(reversed(Path(p).parents))[1:]:
            q = repo / parent
            if q.is_symlink() or (q.exists() and not q.is_dir()):
                raise Refused(f"{p}: {parent} is not a directory in this release")
        if not full and p not in patch.files and same_size(dst, mode, size, installed):
            continue                       # the record vouches for its bytes, and its stat agrees
        have = file_blob(dst)
        if have == (mode, blob):
            continue
        if p not in patch.files:
            if installed is not None and os.path.lexists(dst) and \
                    os.lstat(dst).st_mtime > installed - WRITE_SLACK_S:
                raise Refused(f"{p} in this release was written after the release was installed, so it "
                              "was edited by hand (releases share files by hard link, so an edit through "
                              "one changes them all): " + ("" if me["kind"] == "hand-patched" else
                                                           f"put {HAND_MARK} beside .complete and ") +
                              "build the patch with --base of a commit that holds the edit, or install a "
                              "bundle")
            raise Refused(f"{p} in this release matches neither {target[:10]} nor any base the patch "
                          f"was built from ({', '.join(b[:10] for b in patch.bases)}): build it with "
                          f"--base {me['code_commit'] or bundle}" + ("" if me["kind"] != "hand-patched"
                          else " and --base of the fix it was patched with"))
        if have is not None and have[0] == "dir":
            # a directory the target ships as a file or symlink: what it held that the target
            # shipped went with the deletions above, so what is left is this release's own (bytecode)
            shutil.rmtree(dst)
        fmode, data = patch.files[p]
        dst.parent.mkdir(parents=True, exist_ok=True)
        write_checked(dst, p, fmode, data, blob)
        changed.append(p)
        if p.endswith(".py"):
            drop_pyc(dst)
            compiled.append(dst)
    t_patch = time.monotonic()
    pth = sorted((new / "venv/lib").glob("python3*/site-packages/kernelgod-release.pth"))
    for p in pth:
        p.unlink()                         # linked to the current release's: never written in place
    installer.write_release_pth(new)
    if compiled:
        # the sources' pyc, as the install compiled the rest (installer.build_release); a new file
        # renamed into place, so the current release's own pyc stays
        installer.run([str(new / "venv/bin/python"), "-m", "compileall", "-q", *map(str, compiled)])
    # The target's engine and tables decide the reference. Publish a new inode before the tree
    # stamp, so a prepared release keeps its copy and a rollback still has the previous one.
    installer.build_sass_reference(new, home)
    # the header precompile set's keys and PCHs name this release's path and the code it runs, so the
    # set is built here, at its final path with the new code, before .complete, and never linked from
    # the current release (OWN_BUILDS). A failure is a note: the release's parses then build their own
    t_pch = time.monotonic()
    pch = installer.build_release_pch(new, home, record(cur).get("arches") or [])
    t_pch_end = time.monotonic()
    old_hot = record(cur).get("hot") if me["kind"] == "hot" else None
    files = {p: c for p, c in ((old_hot or {}).get("files") or {}).items()
             if p in patch.man["shipped"]}
    files.update({p: target for p in changed if p in patch.man["shipped"]})
    # a recipe change shipped once stays in this bundle's releases, a hand-patched one's too
    prior = record(cur).get("hot")
    kept = (prior.get("accepted") or []) if isinstance(prior, dict) else []
    hot = {"code_commit": target, "bundle_commit": bundle, "bases": patch.bases,
           **({"accepted": acc} if (acc := sorted(set(kept) | set(patch.man.get("accepted") or []))) else {}),
           "branches": patch.man.get("branches"), "on_main": patch.man.get("on_main"),
           "from_release": cur.name, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "checked": "content" if full else ("content of the changed files and of any written since "
                                              "the install, kind and size of the rest"),
           "files": dict(sorted(files.items())),
           "updates": ((old_hot or {}).get("updates") or []) + [
               {"from": me["code_commit"], "to": target, "files": len(changed),
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}]}
    base = record(cur)
    rec = {k: v for k, v in base.items() if k not in ("hot", "kind", "release_id")}
    rec.update(installed=started, sealed=time.time(), kind="hot", release_id=name, hot=hot)
    (new / ".complete").write_text(json.dumps(rec, indent=1) + "\n")
    if identity(new)["problems"]:
        raise Refused(f"the new release does not check: {'; '.join(identity(new)['problems'])}")
    # last, so both trees are stamped as this run leaves them, for a later run's check (still_prepared)
    (new / PREPARED_MARK).write_text(json.dumps(
        {"from": cur.name, "patch": digest(patch), "from_tree": tree_stamp(cur), "tree": tree_stamp(new),
         "changed": changed, "repointed": fixed, "linked_files": nfiles, "pch": pch}) + "\n")
    out.update(new=str(new), changed=changed, repointed=fixed, linked_files=nfiles, pch=pch,
               timings={"link_s": round(t_link - t0, 2), "patch_s": round(t_patch - t_link, 2),
                        "pch_s": round(t_pch_end - t_pch, 2), "build_s": round(time.monotonic() - t0, 2)})
    return out


def recompile(new: Path) -> str:
    """Write the bytecode of release ``new``'s sources again, as the install compiled it, and say how
    that went. Releases share files by hard link, and every link made or removed (link_tree, the prune
    before a start) moves a shared source's ctime past the mtime of the bytecode the install wrote.
    rsi_core.identity then compiles each source a new process imports, to judge whether its bytecode is
    stale: about 1.7 s of the first build after each update. So `cudaexplorer update` runs
    this after its prune and before any child starts on ``new`` (kernelgod._prune_before_start).

    It rewrites what installer.build_release compiled (RECOMPILED_DIRS) at each optimisation level that
    has bytecode there, as timestamp bytecode, with the release's own interpreter: what an import of the
    source would write, so no byte that runs changes. Each file is written new and renamed into place,
    so another release that links the old one keeps it; a __pycache__ that is a symlink would take the
    write elsewhere, so then nothing is rewritten. It runs at idle CPU and IO priority on RECOMPILE_JOBS
    workers, because the box serves people meanwhile, or not at all without nice and ionice. A failure,
    or RECOMPILE_S passing (the update then waits at most 10 s more for the kill), only returns a note:
    the release then judges its bytecode by its sources, as before."""
    dirs = [new / "repo" / d for d in RECOMPILED_DIRS if (new / "repo" / d).is_dir()]
    levels = set()
    for d in dirs:
        for dirpath, dirnames, filenames in os.walk(d):
            for name in dirnames:
                if name == "__pycache__" and os.path.islink(os.path.join(dirpath, name)):
                    return (f"not rewritten: {os.path.relpath(os.path.join(dirpath, name), new)} is a symlink, "
                            "so its bytecode would be written elsewhere")
            if os.path.basename(dirpath) == "__pycache__":
                levels.update(2 if n.endswith(".opt-2.pyc") else 1 if n.endswith(".opt-1.pyc") else 0
                              for n in filenames if n.endswith(".pyc"))
    if not levels:
        return "no bytecode to rewrite"
    if not (shutil.which("nice") and shutil.which("ionice")):
        return "not rewritten: no nice or ionice to run it at idle priority"
    # -I: no PYTHON* variable of whoever runs the update (a PYTHONPYCACHEPREFIX would send every file elsewhere);
    # ionice -t: as the prune runs it, on where the idle class is refused (installer.prune_releases)
    cmd = ["nice", "-n", "19", "ionice", "-c", "3", "-t", str(new / "venv/bin/python"), "-I", "-m", "compileall",
           "-q", "-f", "-j", str(RECOMPILE_JOBS), "--invalidation-mode", "timestamp",
           *[a for level in sorted(levels) for a in ("-o", str(level))], *map(str, dirs)]
    t0 = time.monotonic()
    # what it says goes to a file, not a pipe, so a worker the kill has not reached yet holds nothing open we wait on
    try:
        said = tempfile.TemporaryFile()
    except OSError as e:
        return f"not rewritten (no file for its output: {e})"
    with said:
        try:
            # its own process group, so a timeout stops its workers too
            p = subprocess.Popen(cmd, stdout=said, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e:
            return f"not rewritten ({e})"
        try:
            rc = p.wait(timeout=RECOMPILE_S)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass                    # it ended just now, the kill is still on its way, or it could not be sent
            return f"not all rewritten: stopped after {RECOMPILE_S} s"
        if rc:
            try:
                said.seek(0)
                text = said.read().decode(errors="replace").strip()
            except OSError:
                text = "its output could not be read"
            return f"not all rewritten: compileall rc {rc}: {text[-500:]}"
    return f"rewritten in {time.monotonic() - t0:.1f} s"


#: files the supervisor's door reads that sit beside none of its modules: the owner's words, which the door reads when
#: it starts (frontdoor.FIRST_WORDS)
SUPERVISOR_READS = ("studio/kernelscope/webui/first_words.md",)


def supervisor_touched(changed: list, modules: list) -> list:
    """The changed paths the running supervisor itself loaded (``modules``: repo paths of its
    imported files) or reads (a page next to frontdoor.py, SUPERVISOR_READS), which a reload of its
    children would not bring in."""
    mods = set(modules or ())
    dirs = {str(Path(m).parent) for m in mods}
    return [p for p in changed if p in mods or p in SUPERVISOR_READS
            or (not p.endswith(".py") and str(Path(p).parent) in dirs)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hotupdate.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write a patch (where the repo is)")
    b.add_argument("--to", required=True, help="the commit to run")
    b.add_argument("--base", action="append", required=True,
                   help="the server release's code commit (`cudaexplorer status`), and its bundle "
                        "commit too when it differs; repeatable")
    b.add_argument("--repo", default=str(HERE.parents[2]), help="the repo (default: this checkout)")
    b.add_argument("--out", default="-", help="the patch file (default: stdout)")
    b.add_argument("--no-fetch", action="store_true", help="trust the repo's origin refs as they are")
    b.add_argument("--accept-recipe", action="store_true",
                   help="ship a change to installer.py's release recipe that you checked changes nothing "
                        "a release holds (it is recorded); every other reason still refuses")
    n = sub.add_parser("needs", help="whether the step from --base to --to needs a full bundle: one line per "
                                     "reason and exit 3 when it does, exit 0 when a hot update covers it")
    n.add_argument("--to", required=True, help="the commit to run")
    n.add_argument("--base", action="append", required=True, help="the commit it runs now; repeatable")
    n.add_argument("--repo", default=str(HERE.parents[2]), help="the repo (default: this checkout)")
    a, rest = ap.parse_known_args(argv)
    if a.cmd == "needs":
        if rest:
            ap.error(f"unrecognized arguments: {' '.join(rest)}")
        repo = Path(a.repo)
        target, bases = commit(repo, a.to), sorted({commit(repo, b) for b in a.base})
        trees = {sha: ls_tree(repo, sha) for sha in {target, *bases}}
        why, accepted = unaccepted(repo, bases, target, needs_bundle(repo, bases, target, trees))
        for w in accepted:
            print(f"accepted: {w}", file=sys.stderr)
        for w in why:
            print(w)
        return 3 if why else 0
    if a.cmd == "build":
        if rest:
            ap.error(f"unrecognized arguments: {' '.join(rest)}")
        try:
            build(Path(a.repo), a.to, a.base, a.out, fetch=not a.no_fetch, accept_recipe=a.accept_recipe)
        except Refused as e:
            print(e, file=sys.stderr)
            return 1
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
