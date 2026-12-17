"""Post-install release linking, snapshot cleanup, and shared token helpers for selfhost."""
from __future__ import annotations

import errno
import json
import os
import shutil
import stat
from pathlib import Path


_FACADE = None


def set_facade(mod) -> None:
    global _FACADE
    _FACADE = mod


def _inst():
    """The copy of installer.py that loaded these functions (installer._load_ops). They read its names through this,
    as they are at each read, so a test's patch of one reaches them."""
    if _FACADE is None:
        raise RuntimeError("_installer_ops.py is loaded by installer.py (_load_ops), not imported")
    return _FACADE


# --- one release made from another: shared files, never written in place ------------------------

TEXT_MAX = 1 << 20                               # files repoint reads for the old release's path


def link_tree(src: Path, dst: Path, skip=(), leave=lambda rel: False) -> int:
    """``dst`` as ``src``: directories made with their times, symlinks copied (an absolute one into
    ``src`` pointed into ``dst`` instead), every file hard-linked. Omit the paths under ``src`` named
    by ``leave`` and the top-level names in ``skip``. Returns the file count. Nothing is
    ever written into a linked file afterwards (replace_file), so ``src`` stays as it was."""
    n = 0
    src_s = str(src)
    made = []
    for dirpath, dirnames, filenames in os.walk(src):
        rel = os.path.relpath(dirpath, src)
        out = dst if rel == "." else dst / rel
        st = os.stat(dirpath)
        mode = st.st_mode & 0o7777
        # its owner may write it until everything in it is linked; a source its owner may not write (a release's
        # guests' scheduler folder, which its bake leaves read-only) gets that mode back at the end
        out.mkdir(mode=mode | 0o700, exist_ok=rel == ".")
        made.append((out, st.st_atime_ns, st.st_mtime_ns, None if mode & 0o700 == 0o700 else mode))
        for name in dirnames + filenames:
            s = os.path.join(dirpath, name)
            path = name if rel == "." else os.path.join(rel, name)
            if (rel == "." and name in skip) or leave(path):
                if name in dirnames:
                    dirnames.remove(name)    # nor anything under it
                continue
            if os.path.islink(s):
                target = os.readlink(s)
                if target == src_s or target.startswith(src_s + "/"):
                    target = str(dst) + target[len(src_s):]
                os.symlink(target, out / name)
                if name in dirnames:
                    dirnames.remove(name)    # os.walk does not descend a symlinked dir, but be sure
            elif name in filenames:
                os.link(s, out / name, follow_symlinks=False)
                n += 1
    # the scheduler bundle's stamp binds the slim/ directory's mtime too, so each directory gets
    # its source's time once nothing more is made in it
    for out, atime, mtime, mode in made:
        if mode is not None:
            os.chmod(out, mode)
        os.utime(out, ns=(atime, mtime))
    return n


def repoint(old: Path, new: Path, old_names: list) -> list:
    """Rewrite the files of release ``new`` that name the release it was copied from (any spelling
    in ``old_names``) to name ``new``: the venv's scripts (their #! line names its python) and its
    top-level files. The .pth that lists the sources is rewritten by write_release_pth. Returns
    the paths rewritten."""
    done = []
    pats = sorted({os.fsencode(str(x)) for x in old_names}, key=len, reverse=True)
    to = os.fsencode(str(new))
    places = [new / "venv/bin", new / "venv", new / "hostbin"]
    places += sorted((new / "venv/lib").glob("python3*/site-packages"))
    for d in places:
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if (p.is_symlink() or not p.is_file() or p.stat().st_size > _inst().TEXT_MAX
                    or p.name == "kernelgod-release.pth"):
                continue
            data = p.read_bytes()
            if b"\0" in data[:8192] or not any(x in data for x in pats):
                continue
            for x in pats:
                data = data.replace(x, to)
            _inst().replace_file(p, data, p.stat().st_mode & 0o7777)
            done.append(str(p.relative_to(new)))
    return done



def write_shared_tokens(dest: Path, own: Path, person: "Path | None") -> None:
    """The one KernelBox's tokens file ``dest``, written whole with mode 600: every token of this
    install's own file ``own`` but a persons' token an older layout kept there, plus, with ``person``,
    the persons' token of that file, which person_token has checked, marked "person_credentials".
    Each person's serve gets a credential of its own made from that token (KernelScope's
    private_remote.person_kbox), so KernelBox answers the token itself only for server_status and
    session_end (MCP_AUTH.md, "A person's own credential"). The mark is written here and never into
    ``person``, so an older release that takes over again rewrites this file without it."""
    try:
        agents = dict(json.loads(own.read_text())["agents"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise _inst().Refused(f"{own} is not a KernelBox tokens file with \"agents\" ({type(exc).__name__})") from None
    agents.pop(_inst().PERSON_TOKEN, None)
    if person is not None:
        entry = json.loads(person.read_text())["agents"][_inst().PERSON_TOKEN]
        agents[_inst().PERSON_TOKEN] = dict(entry, person_credentials=True)
    _inst().write_private(dest, json.dumps({"agents": agents}, indent=1) + "\n")


def old_store(store: Path) -> bool:
    """Only readable foreign metadata identifies an old store; mixed and unreadable layouts refuse."""
    try:
        layout = _inst().read_layout(store / "data" / _inst().LAYOUT_FILE)["layout"]
    except FileNotFoundError:
        layout = None
    if layout is not None and layout != _inst().STORE_LAYOUT:
        return True
    legacy = store / "data" / "store"
    if not legacy.exists():
        return False
    valid_guard = False
    if legacy.is_dir() and sorted(p.name for p in legacy.iterdir()) == ["graph.sqlite"]:
        with (legacy / "graph.sqlite").open("rb") as f:
            header = f.read(100)
        valid_guard = (header[:16] == b"SQLite format 3\0" and len(header) == 100
                       and int.from_bytes(header[60:64], "big") == 2147483647
                       and int.from_bytes(header[68:72], "big") == 0x4B534931)
    if valid_guard:
        return False
    if layout is not None:
        raise _inst().Refused(f"{store} holds mixed storage layouts; nothing is moved or started")
    return True


def kept_pairs(home: Path) -> list:
    """Each snapshot directory under KG_HOME/snapshots that holds a pair, by name."""
    snapshots = home / "snapshots"
    if not snapshots.is_dir():
        return []
    return [path for path in sorted(snapshots.iterdir()) if (path / "kscope").is_dir()]


def kept_snapshots(home: Path) -> list:
    """[{"name", "bytes"}] of each snapshot pair under KG_HOME/snapshots, for `cudaexplorer status`.
    Pruning never removes a protected one (an older pair kept as <release>.before-<hex> among them),
    because it may hold the only copy of work made under that release; the owner removes such a
    pair by name with `cudaexplorer snapshots --remove` (remove_kept_snapshot)."""
    return [{"name": path.name, "bytes": _inst().tree_bytes(path / "kscope")} for path in _inst().kept_pairs(home)]


def kept_pair_refusal(home: Path, name: str) -> str:
    """Why `cudaexplorer snapshots --remove NAME` refuses the kept pair ``name``, or "" when it may go.
    Only an older pair whose whole name is preserve_snapshot's (_inst().KEPT_OLDER_PAIR_RE) may go, because
    a rollback and a layout switch use only the pair under a release's own name."""
    root = home / "snapshots"
    if _inst().RELEASE_RE.fullmatch(name):
        return (f"{name} was not removed, because a rollback or a layout switch may put back the pair under "
                "a release's own name; only an older pair kept as <release>.before-<hex> can be removed")
    if not _inst().KEPT_OLDER_PAIR_RE.fullmatch(name):
        return (f"{name} was not removed, because only the bare name of an older pair the installer kept as "
                "<release>.before-<16 hex digits> can be removed")
    if root.is_symlink():          # this removal never works under a link, wherever it leads
        return f"{root} is a link, so nothing was removed; remove a pair under it by hand"
    if not any(pair.name == name for pair in _inst().kept_pairs(home)):
        return (f"{name} is not a pair kept in {root}, so nothing was removed; "
                "`cudaexplorer snapshots` lists them")
    path = root / name
    if path.is_symlink() or (path / "kscope").is_symlink():
        return f"the pair of {name} in {root} is reached through a link, so nothing was removed"
    return ""


def remove_kept_snapshot(home: Path, name: str) -> int:
    """Remove the one kept pair KG_HOME/snapshots/<name> the owner named (kept_pair_refusal says
    which may go), and return the sizes of its files added up (_inst().tree_bytes). After the checks it
    opens snapshots/ and then the pair without following a link, so a folder swapped for a link
    before they open stops the removal, and one swapped after goes on in the folder it opened.
    The pair's entries go through its own descriptor, and its emptied folder goes last by rmdir,
    which removes only an empty folder, so a pair replaced meanwhile by anything but an empty folder
    leaves its replacement whole.
    The receipt goes first and its removal is synced, so an interrupted removal leaves a pair with
    no receipt, which kept_snapshots still lists and no prune removes, or a directory with neither
    a receipt nor a pair, which prune_snapshots sweeps."""
    why = _inst().kept_pair_refusal(home, name)
    if why:
        raise _inst().Refused(why)
    root = home / "snapshots"
    size = _inst().tree_bytes(root / name / "kscope")
    no_link = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open(root, no_link)
    try:
        fd = os.open(name, no_link, dir_fd=root_fd)
        try:
            try:
                os.unlink("SNAPSHOT.json", dir_fd=fd)
            except FileNotFoundError:
                pass             # a removal interrupted before already took it
            os.fsync(fd)
            for entry in os.listdir(fd):
                if stat.S_ISDIR(os.stat(entry, dir_fd=fd, follow_symlinks=False).st_mode):
                    shutil.rmtree(entry, dir_fd=fd)      # follows no link inside
                else:
                    os.unlink(entry, dir_fd=fd)
        finally:
            os.close(fd)
        try:
            os.rmdir(name, dir_fd=root_fd)
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR):
                raise
            raise _inst().Refused(f"the files that the pair first opened as {name} in {root} held when the removal "
                          "listed them were removed, but what now sits under that name is not an empty "
                          "folder, so it was left as it was") from exc
    finally:
        os.close(root_fd)
    return size


def freed_bytes(paths: list) -> int:
    """The disk space removing ``paths`` gives back: each directory's, and each file's only when every hard link
    to it lies inside them, because a hot release links most of its files from the release before it."""
    seen, dirs = {}, 0
    for root in paths:
        for d, _ds, fs in os.walk(root):
            try:
                dirs += os.lstat(d).st_blocks * 512
            except OSError:
                pass
            for f in fs:
                try:
                    st = os.lstat(os.path.join(d, f))
                except OSError:
                    continue
                n, _nlink, size = seen.get((st.st_dev, st.st_ino), (0, st.st_nlink, st.st_blocks * 512))
                seen[(st.st_dev, st.st_ino)] = (n + 1, st.st_nlink, size)
    return dirs + sum(size for n, nlink, size in seen.values() if n >= nlink)

