"""Tool identity key and server tree scanning extracted from workflow_pool."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
import sys
import threading
from pathlib import Path
from typing import Optional

from kerneltools.sassedit import session as _session
from rsi_core import serve_mode, treewalk
from rsi_core.io import atomic_write_text

from ._workflow_pool_scope import _wp


def _rsi_core_dirs(nv: Optional[Path]) -> list:
    """The rsi_core this process imports and the one sass-isa tools reach through their link: an
    rsi_core edit must retire the workers."""
    out = []
    try:
        import importlib.util
        spec = importlib.util.find_spec("rsi_core")
        if spec is not None and spec.origin:
            out.append(Path(spec.origin).resolve().parent)
    except (ImportError, ValueError):
        pass
    if nv is not None and (nv / "tools" / "rsi_core").is_dir():
        out.append((nv / "tools" / "rsi_core").resolve())
    seen, dirs = set(), []
    for d in out:
        if d not in seen:
            seen.add(d)
            dirs.append(d)
    return dirs


def _scanned_env_names() -> tuple:
    """Every env name the scheduler, stall tools and workflow read, scanned from their sources but the
    tests and docs the verifier identity skips, once per session, so a new knob is keyed the day it is
    written."""
    sess = _session.current()
    if sess.pool_env_names is not None:
        return sess.pool_env_names
    names = set()
    try:
        from .sassedit import tools as w
        pkg = Path(__file__).resolve().parent
        roots = [pkg, pkg / "sassedit"]
        nv = None
        try:
            nv = Path(w.locate_nv_root(require_freeform=False))
            roots += [nv / "tools" / "stall", nv / "tools"]
        except BaseException:                  # noqa: BLE001 — SystemExit too
            pass
        roots += _rsi_core_dirs(nv)
        from .sassedit import identity as _identity

        def read(root, p):  # what the verifier identity's walk reads, so no test or doc
            rel = p.relative_to(root).parts
            return not any(_identity.skip_dir(x) for x in rel[:-1]) and \
                not _identity.skip_file(p.name, str(p.parent))
        names = _wp()._env_names_of([p for root in roots for p in (
            root.glob("**/*.py") if root.name in ("stall", "sassedit") else root.glob("*.py"))
            if read(root, p)])
    except BaseException:                      # noqa: BLE001 — best effort
        pass
    sess.pool_env_names = tuple(sorted(names))
    return sess.pool_env_names


_ENV_NAMES_KEEP = 16


def _env_names_of(files: list) -> set:
    """The env names ``files`` read, kept in the pool dir (beside the k* dirs) by every file's stat
    identity (device, inode, size, mtime, ctime) and the pattern: a fresh process read ~550 sources
    for them (2.5 s cold from the build box's disks); a changed file reads them all again."""
    sig = []
    for p in files:
        try:
            st = os.stat(p)
        except OSError:
            continue
        sig.append((str(p), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    key = hashlib.sha256(repr((_wp()._ENV_GET_RE.pattern, sorted(sig))).encode()).hexdigest()
    base = _wp().pool_dir()
    kept = base / f"env-names-{key[:32]}.json" if base is not None else None
    if kept is not None:
        try:
            doc = json.loads(kept.read_text())
            if doc.get("key") == key and isinstance(doc.get("names"), list):
                return set(doc["names"])
        except (OSError, ValueError, AttributeError):
            pass
    names = set()
    for row in sig:
        try:
            names.update(_wp()._ENV_GET_RE.findall(Path(row[0]).read_text(errors="replace")))
        except OSError:
            continue
    if kept is not None:
        with contextlib.suppress(OSError):
            atomic_write_text(kept, json.dumps({"key": key, "names": sorted(names)}), fsync=False)
            for old in sorted(base.glob("env-names-*.json"), key=lambda p: p.stat().st_mtime,
                              reverse=True)[_ENV_NAMES_KEEP:]:
                old.unlink()
    return names


def _env_signature() -> tuple:
    scanned = _wp()._scanned_env_names()
    out = []
    for k in sorted(os.environ):
        if (k.startswith(_wp()._ENV_SKIP_PREFIXES) or k in _wp()._ENV_SKIP_NAMES
                or k.startswith(_wp()._ENV_SKIP_IDENTITY_PREFIXES)):
            continue
        if k.startswith(_wp()._ENV_PREFIXES) or k in _wp()._ENV_NAMES or k in scanned:
            out.append((k, os.environ[k]))
    return tuple(out)


# Cache targets: the path is keyed, the changing contents are not.
_ENV_CACHE_NAMES = ("NVDISASM_CACHE_DB", "KBOX_DEPCAPS_CACHE",
                    "SASS_SCHED_FASTLOAD", "SASS_SCHED_FASTLOAD_DIR",
                    "SASS_ASSEMBLE_AUGMENT_CACHE")
_DATA_SUFFIXES = (".py", ".json", ".pkl", ".gz", ".txt", ".toml", ".jsonl")


def _env_paths() -> list:
    """Files a tool override points at, so editing the target behind a fixed variable moves the
    shadow key. Only tool variables expand (a generic HOME or TMPDIR listing moves all day);
    cache variables never do."""
    out = []
    for k, v in _env_signature():
        if k in _ENV_CACHE_NAMES or not (k.startswith(_wp()._ENV_PREFIXES) or k in _wp()._ENV_NAMES):
            continue
        if not v or len(v) > 4096 or os.sep not in v or not os.path.exists(v):
            continue
        p = Path(v)
        if p.is_dir():
            # The data files, never the directory's own mtime: it moves with every socket, lock or
            # log, which retired healthy workers every few seconds.
            try:
                out += sorted(x for x in p.iterdir()
                              if x.is_file() and x.suffix in _DATA_SUFFIXES)[:512]
            except OSError:
                pass
        else:
            out.append(p)
    return out


class _Listings:
    """Where one walk of the covered trees (_listing, _site_paths, _bundle_paths) finds and keeps
    its listings. A serve's helper start runs the walk in a batch of its own whose session is new
    each time (workflow_workers.start), so listings kept in the session (pool_listing) were scanned
    again for every ktime: 0.51 to 0.57 s of the serve's CPU for 3,822 directories on the build box.
    A directory in a tree the serve fixed as its own when it started (serve_mode.server_tree) now
    keeps its listing in the serve's memo of those (serve_mode.server_tree_memo), across helper
    starts; every listing also lives as long as the batch, in the session, as before.

    A listing is used only while the stats it was taken under hold, each taken before what it
    guards is read. One kept for the serve is stored only once every one of those stats had settled
    (rsi_core.identity.RACY_NS) at a clock read before the walk's first stat: two changes within
    one tick of the file system's clock can leave a stat as it was, and a listing read between them
    would miss the second for as long as it is kept (git's "racily clean"). Nothing reached through
    a symlink is kept for the serve: not a directory's listing that holds a symlink or names a
    directory outside the serve's trees (the data directory inside a tool tree, say), not a site's
    RECORDs when one is reached through a symlink, and not the bundle's list when the bundle or its
    slim/ is. A scan or a RECORD listing that fails keeps nothing at all. Of the serve's memo a whole
    walk carries on only what it reached (end), so a directory that left the trees leaves it too."""

    def __init__(self):
        from rsi_core import identity as _rsi_identity
        self.now = _wp().time.time_ns()             # before any stat this walk takes
        self.racy_ns = _rsi_identity.RACY_NS
        self.batch = _session.current().pool_listing
        self.kept = serve_mode.server_tree_memo()
        self.reached: dict = {}

    def _for_the_serve(self, real: str) -> bool:
        return self.kept is not None and serve_mode.server_tree(real)

    def get(self, key, real: str):
        """The listing under ``key`` for the directory whose real path is ``real``, or None: the
        serve's, carried into this walk's, else the batch's."""
        if self._for_the_serve(real):
            hit = self.reached.get(key) or self.kept.get(key)
            if hit is not None:
                self.reached[key] = hit
                return hit
        return self.batch.get(key)

    def put(self, key, real: str, listing, sigs, keep: bool = True) -> None:
        """Keep ``listing`` under ``key`` for the batch, as before, and also for the serve when it
        may be kept there (``keep``: nothing in it was reached through a symlink, and it names no
        directory outside the serve's trees), its directory is of the serve's own trees, and
        every stat in ``sigs`` had settled; else the serve's next walk reads it again."""
        self.batch[key] = listing
        if (keep and self._for_the_serve(real)
                and all(s is None or self.now - s[4] >= self.racy_ns for s in sigs)):   # by ctime
            self.reached[key] = listing
        else:
            self.reached.pop(key, None)

    def drop(self, key) -> None:
        """Keep nothing for ``key`` from this walk, even a listing ``get`` found kept."""
        self.reached.pop(key, None)

    def add_reached(self) -> None:
        """The walk stopped part way (a deploy walk, _check): the serve's memo keeps what it read,
        each listing under the rules put() applied, and drops nothing, since only a whole walk knows
        what left the trees; the next walk goes on from it, and checks each by its stat before use."""
        if self.kept is not None:
            self.kept.update(self.reached)

    def end(self) -> None:
        """The walk is whole: the serve's memo keeps what it reached, and no more."""
        if self.kept is None:
            return
        for key in list(self.kept):
            if key not in self.reached:
                self.kept.pop(key, None)
        self.kept.update(self.reached)


def _listing(root: str, seen: set, memo: _Listings, links: set) -> list:
    """Every file under ``root`` but the docs, tests, caches and knob registry the verifier identity's walk
    skips (sassedit/identity.py:skip_file, skip_dir), through each directory symlink once (a directory
    in ``seen`` is not walked again), sorted per directory. Each directory symlink met, the root among
    them, is listed too and added to ``links``, and enters both keys by its target (_link_row), so a
    link switched between two versions the walk already covers moves them. A directory's names are kept
    in ``memo`` under its real path while its stat holds and the kind of every symlink in it is the
    same, so a warm call costs one stat per directory and per symlink; a file's own change shows in its
    stat, which _stat_key reads. A directory is read without following a symlink at its own name: one
    its parent listed that is now a symlink or another directory is read by its real path, as a
    directory symlink is."""
    from .sassedit import identity as _identity
    out: list = []
    if os.path.islink(root):
        out.append(Path(root))
        links.add(out[0])
    stack = [(root, None, None)]            # (a directory, its real path and (dev, inode) when known)
    deploy = getattr(_WALKING, "others", None) is not None
    while stack:
        if deploy:
            _check()                        # the deploy walk stops here for a request or another walk
        d, real, ino = stack.pop()
        if real is None:
            real = os.path.realpath(d)      # the root or a directory symlink: few in a walk
        try:
            st = os.lstat(real)
        except OSError:
            continue
        if not stat.S_ISDIR(st.st_mode) or (ino is not None and (st.st_dev, st.st_ino) != ino):
            if ino is not None:             # not the directory its parent listed: by its real path
                stack.append((d, None, None))
            continue
        if (st.st_dev, st.st_ino) in seen:
            continue                                # an alias of a directory walked already
        seen.add((st.st_dev, st.st_ino))
        sig = _stat_sig(st)
        hit = memo.get(real, real)
        # a symlink's kind can change with no change to its directory: one that named nothing names
        # a directory once its target is made, and is walked then
        if hit is None or hit[0] != sig or any(os.path.isdir(p) != was for p, was in hit[4]):
            hit = _wp()._scan(real, st, _identity)
            if hit is None:
                memo.drop(real)             # not read whole: nothing from it this walk, none kept
                continue
            seen.add(hit[0][:2])            # the directory read, when its open mounted one there
            memo.put(real, real, hit, [hit[0]], keep=hit[5])
        out += hit[1]
        stack += hit[2]
        links.update(hit[3])
    return out


def _scan(real: str, st: os.stat_result, _identity) -> Optional[tuple]:
    """The listing of the directory at ``real``, read through a descriptor opened without following
    a symlink and checked to be the directory ``st`` was taken of: (its signature, its files, its
    directories to walk with the real path and (dev, inode) of each that is not a symlink, its directory
    symlinks, each symlink in it with whether it named a directory, and whether it may be kept for
    the serve: it holds no symlink and names no directory outside the serve's trees), or None when
    it could not be read whole. Files are named by their real directory."""
    scanned = treewalk.scan_dir(
        real, st,
        skip_dir=lambda name, _p: _identity.skip_dir(name),
        skip_file=_identity.skip_file,
        follow_dir_symlinks=True,
    )
    if scanned is None:
        return None
    # kept only when the descriptor read is still the directory at 'real', so no symlink above it
    # was followed either
    keep = (not scanned.kinds and scanned.proc_path == real
            and all(serve_mode.server_tree(p) for p, _real, _ino in scanned.dirs))
    return (_stat_sig(scanned.st), [Path(f) for f in sorted(scanned.files)],
            sorted(scanned.dirs, reverse=True), [Path(p) for p in scanned.dlinks],
            scanned.kinds, keep)


def _stat_sig(st: os.stat_result) -> tuple:
    return treewalk.stat_sig(st)


def _dir_sig(path: str) -> Optional[tuple]:
    """A path's stat (symlinks followed), for a listing kept while it holds (never the verifier
    identity's stat_key, which notes the newest ctime it sees), or None when there is nothing."""
    try:
        return _stat_sig(os.stat(path))
    except OSError:
        return None


def _resolves_to(path, want: str) -> bool:
    """Whether ``path`` resolves to ``want`` through no symlink loop (realpath, strict): unstrict, a
    link whose target was turned into a link back to it resolves to the link itself."""
    try:
        return os.path.realpath(path, strict=True) == want
    except OSError:
        return False


def _records(site: str) -> Optional[list]:
    """Every distribution's RECORD in a site directory, sorted (one missing keys as missing): none
    when there is no such directory, and None when it could not be listed (short of descriptors,
    say), which is no sign that it holds none."""
    try:
        dists = list(treewalk.iter_site_dists(site))
    except FileNotFoundError:
        return []
    except OSError:
        return None
    return [Path(rec) for _name, kind, rec in dists if kind == "dist" and rec is not None]


_OWNED_PER_CHECK = 256      # owned files the deploy walk tests between two asks whether to stop


def _owned_in_server_trees(owned: set, inside: str, deploy: bool) -> bool:
    """Whether every file the site's RECORDs own inside it (``inside``, the site's real path with a
    trailing separator) is in the serve's trees. The deploy walk asks whether to stop every
    _OWNED_PER_CHECK files, since a large site owns thousands."""
    for i, p in enumerate(p for p in owned if p.startswith(inside)):
        if deploy and i and not i % _OWNED_PER_CHECK:
            _check()
        if not serve_mode.server_tree(p):
            return False
    return True


def _site_paths(site: str, seen: set, memo: _Listings, links: set) -> list:
    """Distribution records and every loose file, including files inside recorded namespaces."""
    real = os.path.realpath(site)
    key = ("records", real)
    hit = memo.get(key, real)
    # A RECORD edit changes which exact files it owns without changing directory entries.
    sig = (_wp()._dir_sig(site), tuple((p, _wp()._dir_sig(p)) for p in hit[1])) if hit is not None else None
    if hit is None or hit[0] != sig:
        # each stat before what it guards is read: the site's before it is listed, and each RECORD's
        # before it is read, so a RECORD replaced meanwhile is read again by the next walk
        site_sig = _wp()._dir_sig(site)
        records = _records(site)
        if records is None:
            hit = (None, [], set())       # not listed: every file loose this walk, and none kept
        else:
            sig = (site_sig, tuple((p, _wp()._dir_sig(p)) for p in records))
            owned = set()
            deploy = getattr(_WALKING, "others", None) is not None
            for record in records:
                if deploy:
                    _check()              # the deploy walk stops here too, at each RECORD
                try:
                    owned.update(os.path.normpath(os.path.join(real, rel))
                                 for rel, _hash in treewalk.iter_record_paths(record.parent))
                except FileNotFoundError:
                    pass                  # no ownership evidence: its files count as loose
            # what a RECORD reached through a symlink says is not kept for the serve, nor a RECORD in
            # a directory left out of the serve's trees, nor ownership of a site's file in one (a row
            # naming a file outside the site, as a wheel's .data scripts do, counts as on main)
            if deploy:
                _check()                  # and before this pass, which reads every file they own
            inside = os.path.join(real, "")
            keep = (all(_resolves_to(r, os.path.join(real, r.parent.name, r.name))
                        for r in records if os.path.lexists(r))
                    and all(serve_mode.server_tree(os.path.join(real, r.parent.name)) for r in records)
                    and _owned_in_server_trees(owned, inside, deploy))
            hit = (sig, records, owned)
            memo.put(key, real, hit, [site_sig, *(s for _p, s in sig[1])], keep=keep)
    # Listing names is cheap when warm: _listing stats each directory and scans it only if its
    # entries changed. Installed files still key through RECORD; loose files key by their bytes.
    return hit[1] + [p for p in _listing(site, seen, memo, links) if str(p) not in hit[2]]


def _bundle_paths(bundle: Path, memo: _Listings) -> list:
    """The scheduler bundle's files a worker reads: its top-level entries but _fastload (the corpus
    chunk directories below, 200k files, are not loaded, and the directory mtime is not keyed, see
    _env_paths), and every path the verifier's bundle() checks (bundle_pins.checked_paths: the
    pinned artifacts and each slice in slim/), so replacing a slices-only bundle's
    slim/<name>.<arch>.zst moves the key. The list is kept while the stats of the bundle, slim/, the
    pins and each other directory among those paths hold. The first three are taken before what they
    guard is read (the bundle and slim/ before they are listed, the pins before they are loaded);
    the others, which nothing lists, as checked_paths names them. The list is not kept for the serve
    when the bundle or its slim/ is reached through a symlink, or slim/ is left out of its trees."""
    from .sassedit import sched as _sched
    _sched.stall_on_path()
    import sass_sched
    bundle_pins = sass_sched.bundle_pins    # the verifier's own (sassedit/identity.py:bundle)
    real = os.path.realpath(bundle)
    key = ("bundle", real)
    hit = memo.get(key, real)
    if hit is not None and all(_wp()._dir_sig(p) == sig for p, sig in hit[0]):
        return hit[1]
    # the bundle and slim/ before they are listed (checked_paths lists slim/), the pins before
    # they are loaded
    watch = [str(bundle), str(bundle / "slim"), bundle_pins.PINS]
    before = [(p, _wp()._dir_sig(p)) for p in watch]
    checked = [bundle / rel for rel in bundle_pins.checked_paths(bundle_pins.load(), str(bundle))]
    before += [(str(p), _wp()._dir_sig(str(p))) for p in checked if p.is_dir() and str(p) not in watch]
    top = [p for p in bundle.iterdir() if p.name != "_fastload"]
    out = sorted(set(top) | set(checked), key=str)
    slim = bundle / "slim"
    keep = (_resolves_to(bundle, os.path.abspath(bundle))
            and serve_mode.server_tree(os.path.join(real, "slim"))
            and (not os.path.lexists(slim) or _resolves_to(slim, os.path.join(real, "slim"))))
    memo.put(key, real, (before, out), [sig for _p, sig in before], keep=keep)
    return out


def _code_trees(nv: Path, nv_free: Optional[Path]) -> list:
    """The trees a worker reads code and tables from, as the verifier identity names them
    (sassedit/identity.py:roots: the tools, the scheduler (a $SASS_ISA_STALL override's own), the
    timing law, the schemas with every arch's rw_synth tables, rsi_core, this package and the
    measured smmodel data), then a separate freeform root's tools, timing and schemas, and the
    tools directory above an overriding scheduler with the timing and schemas trees beside it,
    which that scheduler's code reads (one that does not exist yet is listed once it does). Raises when the verifier's trees do not resolve."""
    from .sassedit import identity as _identity
    trees = [r for _name, r in _identity.roots() if r]
    if nv_free is not None and os.path.realpath(nv_free) != os.path.realpath(nv):
        trees += [str(nv_free / "tools"), str(nv_free / "timing"), str(nv_free / "schemas")]
    try:
        from .sassedit import sched as _sched
        sd = _sched.stall_dir()
    except Exception:                      # noqa: BLE001 - the verifier's stall tree stands
        sd = None
    if sd:
        # the tools directory above the override too (the scheduler's own code finds rsi_core there
        # when no venv has it, artifact_io._rsi_core), with the timing and schemas trees beside it
        tools = Path(sd).resolve().parent
        trees += [str(tools), str(tools.parent / "timing"), str(tools.parent / "schemas")]
    return trees


def fix_server_trees(never=()) -> None:
    """Fix, as a serve starts, the trees whose listings it may keep for its life
    (serve_mode.server_trees): the code trees, site directories and scheduler bundle the key's walk
    lists (_covered_paths), as this process resolves them now, with ``never``, the directories of
    what a person owns or sends (the serve's data, work and people directories), left out. When they
    do not resolve nothing is fixed, and every listing lives as long as its batch, as before. The
    roots are trusted to be the serve's own because the operator's settings name them (the checkout,
    the interpreter's site directories, $SASS_ISA_STALL and its kin): pointing one at a person's
    folder is a misconfiguration, which nothing here checks."""
    try:
        from .sassedit import provenance as w
        from .sassedit import identity as _identity
        located = w.locate_dependencies()
        if located is None:
            return
        roots = _wp()._code_trees(located[0], located[1]) + list(_identity.site_dirs())
    except Exception:                      # noqa: BLE001 - a serve starts without it
        return
    try:
        from rsi_core import paths as _paths
        roots.append(str(_paths.sched_data_dir()))
    except Exception:                      # noqa: BLE001 - its listing lives in the batch
        pass
    serve_mode.server_trees(roots, never=never)


_WALKING = threading.local()  # on the deploy walk's own thread: .others, .stop and .why (_check)


class _Yield(BaseException):
    """The deploy walk stops (_check). Not an Exception, so that no handler on the way carries a part
    of the walk on to end(), which would prune what it did not reach: _covered_paths keeps what it
    read (_Listings.add_reached), prunes nothing, and returns None."""


def walk_server_trees(stop=None) -> Optional[bool]:
    """List the serve's own trees once, as a helper start's key walk lists them and in a batch of
    its own, so that the first helper start after the serve's boot finds their listings kept: the
    deploy walk. A serve runs it on the thread that named the trees, once the serve is idle
    (serve/startup.py:_walk_server_trees). Before each directory it walks and each RECORD it reads,
    and before the environment's paths, the scheduler bundle and its end(), it stops when ``stop()``
    says so (the serve's own test: a request came) or another walk has begun (a helper start's or a
    request's), which keeps what it reaches itself. It asks again before a site's ownership test and
    every _OWNED_PER_CHECK files of it. So no request shares the interpreter with it for longer than
    one of those steps, and a walk that stops never ends:
    it keeps what it has read, under the same rules, and prunes nothing (_Listings.add_reached), so
    its next try goes on from there. Returns True when it listed the trees or yielded to another
    walk, which lists them unless it fails; False when ``stop()`` stopped it; None where no tree was
    fixed in this process or the walk could not be made. Never raises."""
    if serve_mode.server_tree_memo() is None:
        return None
    _WALKING.others, _WALKING.stop, _WALKING.why = serve_mode.tree_walks(), stop, None
    try:
        with serve_mode.local_memo_scope(None), serve_mode.batch_memo():
            if _covered_paths() is not None:
                return True
        return {"walk": True, "stop": False}.get(_WALKING.why)
    except Exception:                      # noqa: BLE001 - the first helper start lists them
        return None
    finally:
        _WALKING.others = _WALKING.stop = None


def _check() -> None:
    """On the deploy walk's thread, before each step of it (walk_server_trees): stop it
    (_Yield) when another walk has begun since it began, or its ``stop()`` says so. Any other walk
    goes on."""
    others = getattr(_WALKING, "others", None)
    if others is None:
        return
    if serve_mode.tree_walks() != others:
        _WALKING.why = "walk"
        raise _Yield
    if _WALKING.stop is not None and _WALKING.stop():
        _WALKING.why = "stop"
        raise _Yield


def _covered_paths() -> Optional[list]:
    """Every file whose change must move the key, or None when the trees, the schema or cuda-edit cannot be
    found. Code and tables enter by whole trees, the ones the verifier identity walks, with what its
    walk skips left out, never by a list of modules or suffixes, so a module a worker imports later or a
    table it loads is covered the day it is written; third-party code by its site directories' RECORDs,
    and the interpreter by its binary."""
    if getattr(_WALKING, "others", None) is None:
        serve_mode.begin_tree_walk()           # a deploy walk under way yields to this one (_check)
    try:
        from .sassedit import provenance as w, tools as _tools
        from .sassedit import identity as _identity
        located = w.locate_dependencies()
        if located is None:
            return None
        nv, nv_free, schema, cuda_edit = located
        memo = _Listings()
        seen: set = set()
        links: set = set()
        paths: list = []
        for tree in _wp()._code_trees(nv, nv_free):
            paths += _listing(tree, seen, memo, links)
        # for _link_row's callers, from this walk
        memo.batch[("links",)] = links
        # The package's data files through their one resolver, though its tree holds them.
        from .data_files import DATA_DIR, DATA_FILES
        paths += [DATA_DIR / name for name in DATA_FILES]
        paths.append(Path(schema))
        for root in ([nv] if nv_free is None or nv_free == nv else [nv, nv_free]):
            paths.append(Path(_tools.locate_schema(root)))
        paths.append(Path(cuda_edit))
        # Every binary the full key's RET probe can run under those roots, and the door's nvdisasm.
        paths += [Path(p) for _role, p in w.probe_binaries((nv, nv_free)) if p]
        # The stall verifiers' native walk libraries, keyed even while absent: a worker keeps the
        # one it loaded, or its refusal (sassedit/identity.py:native_walk_libraries).
        paths += [Path(p) for _role, p in _identity.native_walk_libraries()]
        from rsi_core import nvdisasm as _nvd
        try:
            paths.append(Path(_nvd.path()))
        except _nvd.Unavailable:
            paths.append(Path("<no nvdisasm>"))
        # The interpreter a worker runs, and every installed distribution by its RECORD (each file it
        # installed, with its sha256), plus loose modules and startup hooks such as a venv's
        # bootstrap, which has no distribution RECORD. They run in a worker too.
        paths.append(Path(os.path.realpath(sys.executable)))
        deploy = getattr(_WALKING, "others", None) is not None
        for d in _identity.site_dirs():
            if deploy:
                _check()                        # and before each site, the environment, the bundle and end()
            paths += _site_paths(d, seen, memo, links)
        if deploy:
            _check()
        paths += _env_paths()
        if deploy:
            _check()
        try:
            from rsi_core import paths as _paths
            paths += _bundle_paths(Path(_paths.sched_data_dir()), memo)
        except Exception:                      # noqa: BLE001 — part of the key
            paths.append(Path("<no scheduler bundle>"))
        if deploy:
            _check()                            # an overtaken deploy walk never reaches end()
        memo.end()                              # what this walk reached, for the next
        return list(dict.fromkeys(paths))
    except _Yield:
        memo.add_reached()                      # what a stopped deploy walk read, pruning nothing
        return None
    except BaseException:                      # noqa: BLE001 — SystemExit too
        return None


def _stat_key() -> Optional[tuple]:
    """A stat-only shadow of the identity (device, inode, size, mtime, ctime per file): size and
    mtime alone missed a rename-over. It says when to recompute, and is never part of the key,
    which a new container with new inodes must reproduce."""
    paths = _covered_paths()
    if paths is None:
        return None
    try:
        from .sassedit import provenance as w
        links = _session.current().pool_listing.get(("links",), ())
        # a link by its target, not by the stat of the directory it names, which every new
        # __pycache__ there moves
        return tuple((p in links and _link_row(p)) or w.stat_signature(p) for p in paths)
    except BaseException:                      # noqa: BLE001 — SystemExit too
        return None


def _link_row(path) -> Optional[tuple]:
    """A directory symlink's row in both keys, by the target it names (the files there are keyed
    under their real paths), or None when it is no longer a directory symlink."""
    try:
        if os.path.islink(path) and os.path.isdir(path):
            return (str(path), "link", os.readlink(path))
    except OSError:
        pass
    return None


def _content_key() -> Optional[tuple]:
    """Path, size and content sha256 per covered file: same bytes, same key anywhere."""
    paths = _covered_paths()
    if paths is None:
        return None
    try:
        from rsi_core import identity as _rsi_identity
        from .sassedit import provenance as w
        links = _session.current().pool_listing.get(("links",), ())
        # one write of each directory's digest memo for the walk, not one per newly hashed file
        with _rsi_identity.batched():
            out = tuple((p in links and _link_row(p)) or w.content_signature(p) for p in paths)
        w.content_sha_flush()       # share the hashes with this machine's other processes
        return out
    except BaseException:                      # noqa: BLE001 — SystemExit too
        return None


def preload_git_identity() -> None:
    """Preload the editor's fixed public Git facts before a fork is confined."""
    from .sassedit import provenance
    provenance.preload_git_identity()


def identity_key() -> Optional[str]:
    """The key a client and a worker must share, or None (do not pool). Recomputed when a
    covered file or the env changed, and once the memo is ``_KEY_MEMO_TTL_S`` old."""
    sess = _session.current()
    try:
        from .sassedit import provenance as w
        stat = _wp()._stat_key()
        if stat is None:
            return None
        env = _env_signature()
        with sess.pool_key_lock:
            memo = sess.pool_key_memo
        if (memo is not None and memo[0] == (stat, env)
                and _wp().time.monotonic() - memo[2] < _wp()._KEY_MEMO_TTL_S):
            return memo[1]
        # SM-neutral (the worker has no material state). refs=False: other checkouts' upstream refs
        # are not what a worker runs; keying them retired every warm worker on each push to main.
        dep = w.dependency_capabilities_key(ambient_sm=False, refs=False)
        if dep is None:
            return None
        # Content, never inode or ctime: a new Modal container must hit the build memos. The
        # covered files hold this module, so a change to how the key is made moves it too.
        content = _content_key()
        if content is None:
            return None
        parts = [_wp().PROTOCOL, dep, os.path.abspath(sys.executable), sys.version, content, env]
        key = hashlib.sha256(repr(parts).encode()).hexdigest()
        with sess.pool_key_lock:
            sess.pool_key_memo = ((stat, env), key, _wp().time.monotonic())
        return key
    except BaseException:                      # noqa: BLE001 — SystemExit too
        if os.environ.get("KBOX_WORKFLOW_DEBUG"):
            import traceback
            traceback.print_exc()
        return None

