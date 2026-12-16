"""The host kernel's Landlock ABI, and one layer of path rules, shared by tool and serve confinement."""
from __future__ import annotations

import ctypes
import os
import stat
import sys

#: Landlock's file rights (landlock.h), as a layer handles them and a rule grants them
EXECUTE, WRITE_FILE, READ_FILE, READ_DIR = 1, 1 << 1, 1 << 2, 1 << 3
REFER, TRUNCATE = 1 << 13, 1 << 14
#: every file right of ABI 3: execute, read, write, make, remove, refer, truncate
EVERY = (1 << 15) - 1
#: the rights a rule on a file (not a directory) may hold
_FILE_RIGHTS = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE
#: Landlock's scopes (ABI 6): an abstract UNIX socket, and a signal, reach only the layer's own processes
SCOPED = 3


def abi() -> int:
    """The kernel's Landlock ABI, or 0 when it has none (an old kernel, or Landlock left out of the
    boot's LSM list)."""
    if not sys.platform.startswith("linux"):
        return 0
    try:
        # landlock_create_ruleset(NULL, 0, LANDLOCK_CREATE_RULESET_VERSION), numbered alike on
        # every arch
        value = ctypes.CDLL(None, use_errno=True).syscall(444, None, ctypes.c_size_t(0), 1)
    except (OSError, AttributeError):
        return 0
    return value if value > 0 else 0


def restrict(handled: int, grants, scoped: int = 0, held=None) -> list:
    """Add one Landlock layer to this process and to everything it starts from now on. The layer handles the file
    rights ``handled``: each of them is refused everywhere but beneath a path of ``grants``, a list of
    (path, rights), which grants ``rights`` there (on a file, only the rights a file can have). A path that does not
    exist is passed over. ``held`` maps a path of ``grants`` to a descriptor its caller opened earlier, which the rule
    is made from instead of the path, so a link swapped in at the path since then is not followed; the caller keeps
    and closes it. ``scoped`` (SCOPED) keeps signals and abstract sockets inside the layer. It sets no_new_privs
    first, which a layer needs. -> the paths it granted. OSError when the kernel refuses a step."""
    held = held or {}
    libc = ctypes.CDLL(None, use_errno=True)

    class Rule(ctypes.Structure):               # struct landlock_path_beneath_attr
        _pack_ = 1
        _fields_ = [("allowed", ctypes.c_uint64), ("fd", ctypes.c_int32)]

    def checked(value):
        if value < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return value
    attr = (ctypes.c_uint64 * 3)(handled, 0, scoped)          # struct landlock_ruleset_attr: fs, net, scoped
    size = ctypes.sizeof(attr) if scoped else 8
    rules = checked(libc.syscall(444, attr, ctypes.c_size_t(size), 0))                # landlock_create_ruleset
    granted = []
    try:
        for path, allowed in grants:
            fd = held.get(path)
            if fd is None:
                try:
                    fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                except FileNotFoundError:
                    continue
            try:
                if not stat.S_ISDIR(os.fstat(fd).st_mode):
                    allowed &= _FILE_RIGHTS
                checked(libc.syscall(445, rules, 1, ctypes.byref(Rule(allowed, fd)), 0))   # landlock_add_rule
            finally:
                if path not in held:
                    os.close(fd)
            granted.append(path)
        checked(libc.prctl(38, 1, 0, 0, 0))                                             # PR_SET_NO_NEW_PRIVS
        checked(libc.syscall(446, rules, 0))                                             # landlock_restrict_self
    finally:
        os.close(rules)
    return granted
