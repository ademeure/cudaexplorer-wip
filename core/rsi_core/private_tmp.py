"""Per-user private directories under the shared temp dir. Stdlib only.

A fixed name in a shared ``/tmp`` breaks a second Unix user on the box (the first user's directory
is not writable by the second), and it lets any local user pre-create the directory and plant files
that another user's process then reads. So each directory here carries the effective uid in its
name, is created mode 0700, and is checked before use: a real directory (never a symlink), owned
by the effective uid, with no group or other permission bits, in a parent that no other user can
rename it out of. Anything else is refused with :class:`PrivateDirRefused`. It is never reused,
and never chmod-ed into shape, because a directory someone else could write before we looked may
already hold their files.

A caller that keeps the path between uses checks it again on every use with :func:`still_private`
(one ``lstat`` and one ``stat``): a temp cleaner or a person may remove it, and another user may
then create the same predictable name.

When the default temp dir is one other users can write without the sticky bit, the directory goes
under this user's own cache instead (``$XDG_CACHE_HOME`` or ``~/.cache``, in
``kg-private-tmp-<euid>``, mode 0700), provided no symbolic link leads there and no directory above
it is another user's or open to them, so no other user can rename it out. A Modal container's /tmp is like that (mode
0777, root's, not sticky, measured on the KernelBox router on 2026-10-24), and refusing it there
turned off the router's whole task store. A ``base`` the caller names is never moved.
"""
from __future__ import annotations

import os
import stat
import tempfile
from typing import Optional

#: what each refusal tells the user to do; a directory another uid owns in a sticky /tmp cannot
#: be removed by this user, so the way out is a temp dir of their own
_FIX = "point TMPDIR at a directory only this user can write (for example ~/.cache/tmp, mode 0700)"


class PrivateDirRefused(OSError):
    """A per-user temp directory that is not private to this user. ``reason`` is one of
    ``symlink``, ``not_a_directory``, ``foreign_owner``, ``open_permissions``, ``parent_owner`` or
    ``parent_open``."""

    def __init__(self, path: str, reason: str, detail: str = ""):
        self.path, self.reason, self.detail = path, reason, detail
        super().__init__(f"refusing the temp directory {path} ({reason}): {detail}; {_FIX}")

    def __reduce__(self):
        # OSError pickles its own args, which are not this __init__'s
        return (type(self), (self.path, self.reason, self.detail))


def _check_parent(path: str, euid: int) -> None:
    """Refuse a parent another user could rename ``path`` out of: one owned by another user (not
    root), or one with no sticky bit that every user can write, or that its group can write and
    that is not ours. A group-writable parent of our own is allowed, as inline_sass/srcdir.py
    allows it, because a umask of 002 (a user-private group) makes every directory so."""
    parent = os.path.dirname(os.path.abspath(path))
    st = os.stat(parent)
    if st.st_uid not in (euid, 0):
        raise PrivateDirRefused(path, "parent_owner",
                                f"its parent {parent} is owned by uid {st.st_uid}, which can "
                                "replace it")
    open_to = 0o002 if st.st_uid == euid else 0o022
    if st.st_mode & open_to and not st.st_mode & stat.S_ISVTX:
        raise PrivateDirRefused(path, "parent_open",
                                f"its parent {parent} is writable by other users "
                                f"(mode {stat.S_IMODE(st.st_mode):04o}) and not sticky, so they "
                                "can rename it and put their own in its place")


def check_private(path: str) -> None:
    """Raise :class:`PrivateDirRefused` unless ``path`` is a real directory that the effective uid
    owns, that no group or other user can reach, in a parent no other user can rename it out of.
    A missing ``path`` raises FileNotFoundError."""
    euid = os.geteuid()
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise PrivateDirRefused(path, "symlink", "it is a symbolic link")
    if not stat.S_ISDIR(st.st_mode):
        raise PrivateDirRefused(path, "not_a_directory", "it is not a directory")
    if st.st_uid != euid:
        raise PrivateDirRefused(path, "foreign_owner",
                                f"it is owned by uid {st.st_uid}, not by this process's uid {euid}")
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o077:
        raise PrivateDirRefused(path, "open_permissions",
                                f"its mode is {mode:04o}, which lets other users in (want 0700)")
    _check_parent(path, euid)
    parent = os.path.dirname(os.path.abspath(path))
    if os.path.basename(parent) == _cache_base_name(euid):
        # in the cache fallback: every directory above it, on every use, since one above the
        # parent could be renamed out after the first check. Matched by name, so a later change
        # of XDG_CACHE_HOME or HOME does not turn the check off
        _check_ancestors(parent, euid)


def _only_ours(gid: int) -> bool:
    """A group no other user is in, as a member or by their primary group: this user's own private
    group, as a umask of 002 expects."""
    try:
        import grp
        import pwd
        g = grp.getgrgid(gid)
        me = pwd.getpwuid(os.geteuid()).pw_name
        others = [p.pw_name for p in pwd.getpwall() if p.pw_gid == gid and p.pw_name != me]
    except (ImportError, KeyError):
        return False
    return gid == os.getegid() and not others and all(m == me for m in g.gr_mem)


def refuse_if_others_wrote(path: str) -> None:
    """For a directory of this user's that a caller sets back to 0700 when its mode is loose (its
    maker's, a umask's, a tool's mkdir): raise :class:`PrivateDirRefused` instead when another user
    could have written into it, because their files may already be in it and a chmod would not take
    them out. That is a write bit for other users, or for a group with another member, on a
    directory whose parent another user can enter (an x bit for group or other, or another owner)."""
    st = os.lstat(path)
    mode = stat.S_IMODE(st.st_mode)
    up = os.stat(os.path.dirname(os.path.abspath(path)))
    writers = mode & 0o002 or (mode & 0o020 and not _only_ours(st.st_gid))
    if writers and (stat.S_IMODE(up.st_mode) & 0o011 or up.st_uid not in (os.geteuid(), 0)):
        raise PrivateDirRefused(path, "open_permissions",
                                f"its mode is {mode:04o} in a parent other users can enter, so "
                                "they may have written into it")


def still_private(path: str) -> bool:
    """True when ``path`` is still private (:func:`check_private`), False when it is gone (the
    caller makes it again with :func:`private_tmp_dir`); raises when it is there but not ours."""
    try:
        check_private(path)
    except FileNotFoundError:
        return False
    return True


def lasting_tempdir() -> str:
    """The temp dir for a directory the process keeps across tasks. It is tempfile's, unless the
    process points tempfile at one task's directory at a time, as KernelScope's per-op tool sandbox
    does (lineinfo_split/toolbox.py). Then its ``gettempdir`` carries the process's own as
    ``.lasting``, so a cache made during one task never lands in that task's directory."""
    return getattr(tempfile.gettempdir, "lasting", tempfile.gettempdir)()


def private_tmp_path(stem: str, base: Optional[str] = None) -> str:
    """``<base>/<stem>-<euid>``, ``base`` defaulting to :func:`lasting_tempdir`: the name only."""
    return os.path.join(base or lasting_tempdir(), f"{stem}-{os.geteuid()}")


def _cache_base_name(euid: int) -> str:
    return f"kg-private-tmp-{euid}"


def _own_cache_path() -> str:
    """``kg-private-tmp-<euid>`` in this user's cache directory (``$XDG_CACHE_HOME`` or ``~/.cache``):
    the name only."""
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(os.path.abspath(cache), _cache_base_name(os.geteuid()))


def _check_ancestors(path: str, euid: int) -> None:
    """Refuse a fallback base that anyone else could move: one reached through a symbolic link,
    one whose cache directory its group or other users can write, or one under any directory
    another user (not root) owns or that is open to other users without the sticky bit. Whoever
    can write an ancestor can rename the whole subtree out and put their own in its place, which
    the per-use check only catches after the fact."""
    if os.path.realpath(path) != path:
        raise PrivateDirRefused(path, "parent_open", "a symbolic link leads to it")
    cache_dir = d = os.path.dirname(path)
    while True:
        try:
            st = os.stat(d)
        except FileNotFoundError:          # not made yet: what is above it decides
            st = None
        if st is not None:
            if st.st_uid not in (euid, 0):
                raise PrivateDirRefused(path, "parent_owner",
                                        f"{d} is owned by uid {st.st_uid}, which can replace it")
            # the cache directory itself takes no group writer; above it, a group-writable
            # directory of our own is allowed, as _check_parent allows it (a umask of 002)
            open_to = 0o022 if d == cache_dir or st.st_uid != euid else 0o002
            if st.st_mode & open_to and not st.st_mode & stat.S_ISVTX:
                raise PrivateDirRefused(path, "parent_open",
                                        f"{d} is writable by other users (mode "
                                        f"{stat.S_IMODE(st.st_mode):04o}) and not sticky")
        up = os.path.dirname(d)
        if up == d:
            return
        d = up


def _own_cache_base(base: Optional[str] = None) -> str:
    """:func:`_own_cache_path` (or the fallback ``base`` a caller made earlier), made 0700 and
    checked with every directory above it: the base for a default temp dir that other users can
    write without the sticky bit."""
    base = base or _own_cache_path()
    euid = os.geteuid()
    _check_ancestors(base, euid)             # before anything is made under them
    os.makedirs(os.path.dirname(base), mode=0o700, exist_ok=True)
    try:
        os.mkdir(base, 0o700)
    except FileExistsError:
        pass
    check_private(base)
    _check_ancestors(base, euid)
    return base


def private_tmp_dir(stem: str, base: Optional[str] = None, *, create: bool = True) -> str:
    """:func:`private_tmp_path`, created 0700 when missing and checked by :func:`check_private`
    either way. With no ``base``, a default temp dir that other users can write without the sticky
    bit gives way to this user's own cache (see the module's docstring)."""
    if base is not None and os.path.basename(os.path.abspath(base)) == _cache_base_name(os.geteuid()):
        # a caller re-making its directory in the fallback, which a cache cleaner may have swept:
        # made again, with every directory above it checked
        if create:
            base = _own_cache_base(os.path.abspath(base))
        else:
            base = os.path.abspath(base)
            _check_ancestors(base, os.geteuid())
    path = private_tmp_path(stem, base)
    # the parent first: in an open one, what we make could be swapped before we check it
    try:
        _check_parent(path, os.geteuid())
    except FileNotFoundError:
        if create:
            raise
    except PrivateDirRefused as open_parent:
        if base is not None or open_parent.reason != "parent_open":
            raise
        try:
            fallback = _own_cache_base() if create else _own_cache_path()
            if not create:
                _check_ancestors(fallback, os.geteuid())
            path = private_tmp_path(stem, fallback)
        except OSError:
            raise open_parent from None
    if create:
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            pass
    if create or os.path.lexists(path):
        check_private(path)
    return path
