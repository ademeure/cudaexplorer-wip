"""The verifier identity's file watch (Linux inotify), which lets identity.py walk the verifier's trees once
per process instead of on every identity read and record (the owner's ruling of 11-03 on the identity
checks, option D). identity.py arms the watch just before its first walk, so a change made during or after
that walk raises an event, and then drains it at every identity in place of walking the trees again.

The watch covers every directory the identity's walk reaches (identity._walk: symlinked directories
followed, the files and directories it skips left out), each one watched before it is listed, so an
entry made after its listing still raises an event in it. A directory watch misses an edit made through
another path to the same file, so every file reached through a symlink, or holding more than one hard
link, is watched by its own inode as well. A path can come to name other files with no event on any
watched inode (a directory above a root renamed away and another put in its place, a symlink outside
the trees retargeted, a dangling link's target made), so every root, and every symlink in the trees by
what the walk reads through it, is kept as it stood at the arm (``anchors``), and each drain stats them
again.

It vouches only where an event is certain to arrive: on Linux, on a local filesystem (LOCAL_FS, by the
mount each watched directory is on, so NFS, FUSE, overlay and every other filesystem walk), and in the
process that armed it (a forked child would read its parent's events). arm() returns the reason it will
not vouch, and identity.py then walks every call as before."""
from __future__ import annotations

import ctypes
import os
import stat
import struct
import sys

IN_MODIFY, IN_ATTRIB, IN_CLOSE_WRITE = 0x2, 0x4, 0x8
IN_MOVED_FROM, IN_MOVED_TO, IN_CREATE, IN_DELETE = 0x40, 0x80, 0x100, 0x200
IN_DELETE_SELF, IN_MOVE_SELF = 0x400, 0x800
IN_Q_OVERFLOW, IN_ISDIR = 0x4000, 0x40000000
IN_NONBLOCK, IN_CLOEXEC = 0o4000, 0o2000000
# every change to an entry or its bytes, and the watched object itself moving or going (which also brings
# IN_IGNORED and, on an unmount, IN_UNMOUNT, both delivered whatever the mask); a write through mmap
# raises no event until its file is closed (IN_CLOSE_WRITE), and the backstop walk covers the rest
MASK = (IN_MODIFY | IN_ATTRIB | IN_CLOSE_WRITE | IN_MOVED_FROM | IN_MOVED_TO | IN_CREATE | IN_DELETE
        | IN_DELETE_SELF | IN_MOVE_SELF)
# filesystems whose every change raises an inotify event in this kernel; anything else walks
LOCAL_FS = frozenset(("ext2", "ext3", "ext4", "xfs", "btrfs", "tmpfs", "zfs", "f2fs"))
_EVENT = struct.Struct("iIII")


def mount_types() -> dict:
    """``{(major, minor): filesystem type}`` of every mount this process sees (/proc/self/mountinfo)."""
    out = {}
    with open("/proc/self/mountinfo") as f:
        for line in f:
            parts = line.split()
            try:
                major, minor = parts[2].split(":")
                out[(int(major), int(minor))] = parts[parts.index("-") + 1]
            except (IndexError, ValueError):
                continue
    return out


def _libc():
    return ctypes.CDLL(None, use_errno=True)


def arm(roots, skip_dir, skip_file) -> tuple:
    """``(state, None)`` with a watch over every tree in ``roots`` (realpaths), or ``(None, why not)``.
    ``skip_dir(name)`` and ``skip_file(name, real directory)`` name what the identity's walk leaves
    out."""
    if not sys.platform.startswith("linux"):
        return None, "the file watch needs Linux"
    try:
        libc = _libc()
        fd = libc.inotify_init1(IN_NONBLOCK | IN_CLOEXEC)
    except (OSError, AttributeError) as e:
        return None, "no inotify: %s" % e
    if fd < 0:
        return None, "no inotify: %s" % os.strerror(ctypes.get_errno())
    state = {"fd": fd, "pid": os.getpid(), "wds": {}, "anchors": {}, "skip": (skip_dir, skip_file)}
    try:
        why = _watch_trees(libc, state, roots, skip_dir, skip_file, mount_types())
    except OSError as e:
        why = "a tree could not be watched: %s" % e
    if why is not None:
        close(state)
        return None, why
    return state, None


def _add(libc, state, path: str) -> str | None:
    wd = libc.inotify_add_watch(state["fd"], os.fsencode(path), MASK)
    if wd < 0:
        return "a tree could not be watched: %s" % os.strerror(ctypes.get_errno())
    state["wds"][wd] = path
    return None


def _named(path: str):
    """``(st_dev, st_ino)`` of what ``path`` names now, symlinks followed, or None."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_dev, st.st_ino


def _read_through(path: str, real_dir: str, skip) -> tuple | None:
    """What the identity's walk reads through the symlink ``path``, in the directory whose realpath is
    ``real_dir``: the directory it follows or the file it reads, by kind and inode, or None for a dangling
    link or one the walk skips by name (``skip``: skip_dir, skip_file), such as a guide linked to a doc.
    A link's target can turn from a file into a directory or back, which changes what the walk does."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    name = os.path.basename(path)
    if stat.S_ISDIR(st.st_mode):
        return None if skip[0](name) else ("dir", st.st_dev, st.st_ino)
    return None if skip[1](name, real_dir) else ("file", st.st_dev, st.st_ino)


def _watch_trees(libc, state, roots, skip_dir, skip_file, types) -> str | None:
    seen = set()
    stack = list(roots)
    for r in roots:
        state["anchors"][r] = (None, _named(r))
    while stack:
        d = os.path.realpath(stack.pop())
        if d in seen:
            continue  # an alias the walk reads once, by its first path
        seen.add(d)
        dev = os.stat(d).st_dev
        fs = types.get((os.major(dev), os.minor(dev)))
        if fs not in LOCAL_FS:
            return ("the trees are on a filesystem of type %s, where a change may raise no event"
                    % (fs or "unknown"))
        # watched before it is listed, so an entry made after the listing raises an event
        why = _add(libc, state, d)
        if why is not None:
            return why
        with os.scandir(d) as it:
            entries = list(it)
        for e in entries:
            if e.is_symlink():
                # what it names can change, or appear, with no event here
                state["anchors"][e.path] = (d, _read_through(e.path, d, state["skip"]))
            if e.is_dir(follow_symlinks=True):
                if not skip_dir(e.name):
                    stack.append(e.path)
                continue
            if skip_file(e.name, d):
                continue  # never read by the walk, and drain counts no event on its name
            if e.is_symlink():
                if state["anchors"][e.path][1] is None:
                    continue  # dangling: its anchor sees a target made later
                linked = True
            else:
                try:
                    linked = e.stat(follow_symlinks=False).st_nlink > 1
                except OSError:
                    continue  # gone since the listing: an event in this directory
            if linked:
                # an edit through another path raises no event in this directory, only on the inode,
                # which must be on a filesystem that raises one
                dev = os.stat(e.path).st_dev
                fs = types.get((os.major(dev), os.minor(dev)))
                if fs not in LOCAL_FS:
                    return ("a file in the trees is on a filesystem of type %s, where a change may raise "
                            "no event" % (fs or "unknown"))
                why = _add(libc, state, e.path)
                if why is not None:
                    return why
    return None


def drain(state, skip_dir, skip_file) -> str | None:
    """Read every event queued since the last drain; why the trees may have changed, or None. A skipped
    directory appearing or going (a module's __pycache__, whose contents are not watched) is no change,
    as the walk never reads it, and neither is an event on a file the walk skips (a guide, a test). A
    directory symlink named like such a file, which the walk follows, raises an event with no IN_ISDIR,
    so a skipped name that is a directory now still counts, and an event on a watched file's own inode
    (no name: a hard link or a symlink's target) always counts. A skipped file name that IN_CREATE or
    IN_MOVED_TO brings into a watched directory counts too when, at this drain, it is a regular file
    with more than one hard link, since it may share a file the walk reads. No other link made
    after the arm is seen: one removed or moved out before the drain, one made in a skipped directory,
    and one made from outside the trees to a file that had a single link at the arm are left to the
    backstop walk. skip_file names an editor's swap, backup and auto-save files beside any file, and its
    temp files beside a skipped file, so saving a guide raises no counted event."""
    seen = None
    while True:
        try:
            buf = os.read(state["fd"], 1 << 16)
        except BlockingIOError:
            return seen
        except OSError as e:
            return "the file watch could not be read: %s" % e
        i = 0
        while i + _EVENT.size <= len(buf):
            wd, mask, _cookie, n = _EVENT.unpack_from(buf, i)
            # surrogate escapes, so a name that is not UTF-8 reaches the stat as the bytes it is
            name = os.fsdecode(buf[i + _EVENT.size:i + _EVENT.size + n].rstrip(b"\0"))
            i += _EVENT.size + n
            if mask & IN_Q_OVERFLOW:
                return "the file watch's queue overflowed"
            if name and mask & IN_ISDIR and skip_dir(name):
                continue
            if name and not mask & IN_ISDIR:
                d = state["wds"].get(wd)
                if d is not None and skip_file(name, d) and not os.path.isdir(os.path.join(d, name)) \
                        and not (mask & (IN_CREATE | IN_MOVED_TO) and _linked(os.path.join(d, name))):
                    continue
            seen = seen or "the file watch saw a verifier input change after this process started"


def _linked(path: str) -> bool:
    """``path`` is a regular file with another hard link. Made under a skipped name after the arm, such
    a link may share a file the walk reads, and an edit through it raises events only on the skipped
    name, so its arrival counts as a change."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_nlink > 1


def anchors_moved(state) -> str | None:
    """Why a root, or what the walk reads through a symlink in the trees, now differs from the arm, or
    None."""
    for path, (d, was) in state["anchors"].items():
        if (_named(path) if d is None else _read_through(path, d, state["skip"])) != was:
            return "a root of the verifier's trees, or a symlink in them, now names other files"
    return None


def close(state, forked: bool = False) -> None:
    """Close the watch, in the process that armed it, or a forked child's own copy of the descriptor
    (``forked``), which leaves the parent's watch as it was."""
    fd = state.pop("fd", None)
    if fd is not None and (forked or state.get("pid") == os.getpid()):
        try:
            os.close(fd)
        except OSError:
            pass
