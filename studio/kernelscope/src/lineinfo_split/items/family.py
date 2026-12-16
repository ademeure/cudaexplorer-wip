"""Continuous family leases, including helpers scheduled by a request.

Every lease also holds the stable parent-side store gate shared. Restore takes that
gate exclusively, excluding both current requests and creation of any new family.
Only flocks carry authority; there are no PID records or incarnation tokens.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import stat
import re
import threading
import time
import weakref

from . import ItemError
from ..names import TWIN_SUFFIX

LOCKS_DIR = ".kernel-locks"
EXCLUSIVE_WAIT_S = 3.0
_KERNEL = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,254}")
_COPY = re.compile(r"^(?P<base>.+)--agent-[A-Za-z0-9_]{1,32}$")
_LOCAL = threading.local()
_ALL = weakref.WeakSet()


class FamilyBusy(ItemError):
    def __init__(self, message):
        super().__init__("kernel_busy", message)


def _untwin(name):
    # every '__ref' ending of a kernel name, where kernel_of strips one: a family takes in a twin's own
    # twins too. A kernel name may hold a dot, so is_twin's reading past ".json" does not apply here.
    while name.endswith(TWIN_SUFFIX) and len(name) > len(TWIN_SUFFIX):
        name = name[:-len(TWIN_SUFFIX)]
    return name


def root(name):
    name = _untwin(name)
    match = _COPY.match(name)
    return _untwin(match.group("base")) + name[len(match.group("base")):] if match else name


def kernel_ok(name):
    return isinstance(name, str) and bool(_KERNEL.fullmatch(name)) and not name.endswith(".json")


_REAL = {}


def store_lock_path(data_dir):
    # The real path, as the serve opens its data root, so a symlink to it takes the same gate. A path
    # resolved before is reused while its real path is still a plain directory that the path reaches,
    # because every item read asks and resolving walks each component. An ancestor of the real path
    # that later becomes a symlink is not seen until the entry is dropped.
    path = os.fspath(data_dir)
    path = path if os.path.isabs(path) else os.path.join(os.getcwd(), path)
    real = _REAL.get(path)
    try:
        here = real is not None and os.lstat(real)
        same = bool(here) and stat.S_ISDIR(here.st_mode) and os.path.samestat(here, os.stat(path))
    except OSError:
        same = False
    if not same:
        real = os.path.realpath(path)
        if len(_REAL) >= 64:
            _REAL.clear()
        _REAL[path] = real
    data_dir = real
    digest = hashlib.sha256(os.fsencode(data_dir)).hexdigest()[:24]
    return os.path.join(os.path.dirname(data_dir), ".store-" + digest + ".lock")


def lock_path(data_dir, kernel):
    if not kernel_ok(kernel):
        raise ItemError("bad_head", f"bad kernel name {kernel!r}")
    return os.path.join(os.path.abspath(data_dir), "heads", LOCKS_DIR, "." + root(kernel) + ".family.lock")


def _place(data_dir):
    # A data directory whose parent went (a removed personal home) stays gone. Any other data
    # directory not there yet is the request's to lay, as a first writer lays it (items._writable).
    if not os.path.isdir(data_dir) and not os.path.isdir(os.path.dirname(os.path.abspath(data_dir))):
        raise ItemError("store_gone", "The data directory is gone.")
    try:
        os.makedirs(os.path.join(data_dir, "heads", LOCKS_DIR), exist_ok=True)
    except OSError as exc:
        raise ItemError("family_lock_unavailable", f"The family lock directory is unavailable: {exc}") from exc


def _here():
    if not hasattr(_LOCAL, "holds"):
        _LOCAL.holds, _LOCAL.scopes = {}, []
    return _LOCAL.holds


def _scopes():
    _here()
    return _LOCAL.scopes


def _end_scope(scope):
    for index in range(len(_scopes()) - 1, -1, -1):
        if _scopes()[index] is scope:
            del _scopes()[index]
            break


class _Hold:
    def __init__(self, path, fd, mode="sh", shared=None, *, borrowed=False, what=None):
        self.path, self.fd, self.mode = path, fd, mode
        self.borrowed, self.what = borrowed, what
        self.depth = 1
        self.shared = shared if shared is not None else [1]
        _ALL.add(self)

    def close(self):
        if self.fd is None:
            return
        if self.mode == "ex" and not self.borrowed:
            fcntl.flock(self.fd, fcntl.LOCK_SH)
        self.shared[0] -= 1
        os.close(self.fd)
        self.fd = None


def _open(path, mode, blocking=True):
    fd = None
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        fcntl.flock(fd, mode | (0 if blocking else fcntl.LOCK_NB))
        return fd
    except BlockingIOError:
        if fd is not None:
            os.close(fd)
        raise FamilyBusy("The kernel family is in use.") from None
    except OSError as exc:
        if fd is not None:
            os.close(fd)
        raise ItemError("family_lock_unavailable", f"The family lock is unavailable: {exc}") from exc


def _take(path, mode="sh", blocking=True, *, deadline=None):
    current = _here().get(path)
    if current:
        if mode == 'ex' and current.mode != 'ex':
            raise FamilyBusy("An existing shared request cannot become an exclusive creator.")
        current.depth += 1
        return current
    while True:
        try:
            fd = _open(path, fcntl.LOCK_SH if mode == "sh" else fcntl.LOCK_EX,
                       blocking and deadline is None)
            break
        except FamilyBusy:
            if not blocking or deadline is None or time.monotonic() >= deadline:
                raise
            time.sleep(0.025)
    current = _here()[path] = _Hold(path, fd, mode)
    return current


def _drop(hold):
    hold.depth -= 1
    if hold.depth == 0:
        _here().pop(hold.path, None)
        hold.close()


def held_here(data_dir, kernel):
    return lock_path(data_dir, kernel) in _here()


def gate_held(data_dir):
    """Whether this thread holds the store's restore gate, which a restore takes exclusively."""
    return store_lock_path(data_dir) in _here()


def held_in_process(data_dir, kernel):
    path = lock_path(data_dir, kernel) if data_dir is not None else None
    tail = "." + root(kernel) + ".family.lock"
    return any(h.fd is not None and (h.path == path if path else h.path.endswith(tail)) for h in list(_ALL))


def in_scope():
    return bool(_scopes())


def helpers(data_dir, kernels):
    """What each helper this process lent a lease to calls itself, while it still holds any of
    these families."""
    paths = {lock_path(data_dir, name) for name in kernels}
    return sorted({h.what for h in list(_ALL) if h.fd is not None and h.what and h.path in paths})


@contextlib.contextmanager
def hold(data_dir, kernels, *, what="request", blocking=True, exclusive=(), wait_s=None):
    names = sorted(set(kernels))
    for name in names:
        if not kernel_ok(name):
            raise ItemError("bad_head", f"bad kernel name {name!r}")
    taken, scope = [], []
    deadline = None if wait_s is None else time.monotonic() + max(0, wait_s)
    outer = _scopes()[0] if _scopes() else None
    try:
        # Acquire admission before creating a family lock, so restore excludes new names.
        gate = store_lock_path(data_dir)
        fresh_gate = gate not in _here()
        taken.append(_take(gate, blocking=blocking, deadline=deadline))
        if fresh_gate and outer is not None:
            outer.append(_take(gate))
        _place(data_dir)
        writable = {lock_path(data_dir, name) for name in exclusive}
        for path in sorted({lock_path(data_dir, name) for name in names}):
            fresh = path not in _here()
            taken.append(_take(path, "ex" if path in writable else "sh", blocking=blocking, deadline=deadline))
            if fresh and outer is not None:
                outer.append(_take(path))
        _scopes().append(scope)
        yield names
    finally:
        _end_scope(scope)
        for lease in reversed(scope + taken):
            _drop(lease)


@contextlib.contextmanager
def ensure(data_dir, kernel, *, what="write"):
    if held_here(data_dir, kernel):
        gate = _take(store_lock_path(data_dir))
        lease = _take(lock_path(data_dir, kernel))
        try:
            yield
        finally:
            _drop(lease)
            _drop(gate)
        return
    if _scopes():
        gate = store_lock_path(data_dir)
        if gate not in _here():
            _scopes()[0].append(_take(gate))
        _place(data_dir)
        lease = _take(lock_path(data_dir, kernel))
        _scopes()[0].append(lease)
        yield
    else:
        with hold(data_dir, [kernel], what=what):
            yield


class Lent:
    def __init__(self, holds):
        self.holds = holds
        self._finalizer = weakref.finalize(self, self._close, holds)

    @staticmethod
    def _close(holds):
        for lease in holds:
            lease.close()
        holds.clear()

    def close(self):
        self._finalizer()

    def inventory(self):
        return [(lease.path, lease.mode) for lease in self.holds]

    def descriptors(self):
        return tuple(lease.fd for lease in self.holds)

    def send(self, connection, pid):
        """Pass these same open file descriptions over the existing trusted worker pipe."""
        from rsi_core.fdpull import send_handle
        for lease in self.holds:
            send_handle(connection, lease.fd, pid)

    def join(self):
        """Keep a worker's discovered families through the parent's existing request tail."""
        if not _scopes():
            self.close()
            raise ItemError('family_scope', 'A worker reply needs its admitted request scope.')
        inherited, self.holds[:] = list(self.holds), []
        for lease in inherited:
            if lease.path in _here():
                lease.close()
            else:
                _here()[lease.path] = lease
                _scopes()[0].append(lease)

    @contextlib.contextmanager
    def adopted(self):
        own, scope = [], []
        inherited, self.holds[:] = list(self.holds), []
        for lease in inherited:
            if lease.path in _here():
                lease.close()
            else:
                _here()[lease.path] = lease
                own.append(lease)
        _scopes().append(scope)
        try:
            yield
        finally:
            _end_scope(scope)
            for lease in reversed(scope + own):
                _drop(lease)


def lend(what="helper", *, request=False):
    """Duplicate already-held leases now, closing the schedule-to-start deletion gap."""
    leases = []
    try:
        for lease in list(_here().values()):
            fd = os.dup(lease.fd)
            lease.shared[0] += 1
            # The lender alone downgrades EX when its create/delete scope ends.
            leases.append(_Hold(lease.path, fd, lease.mode if request else "sh", lease.shared,
                                borrowed=True, what=what))
        return Lent(leases)
    except BaseException:
        Lent._close(leases)
        raise


def receive(connection, inventory):
    """Adopt native descriptor duplicates; no independent flock or authority token is made."""
    from rsi_core.fdpull import recv_handle
    leases = []
    try:
        for path, mode in inventory:
            leases.append(_Hold(path, recv_handle(connection), mode, borrowed=True))
        return Lent(leases)
    except BaseException:
        Lent._close(leases)
        raise


def receive_fds(inventory, descriptors):
    """Own duplicates of descriptors already received on an existing helper channel."""
    leases = []
    try:
        if len(inventory) != len(descriptors):
            raise ItemError('family_scope', 'The helper family inventory is incomplete.')
        for (path, mode), fd in zip(inventory, descriptors):
            if mode not in ('sh', 'ex') or not isinstance(path, str) or path != os.path.abspath(path):
                raise ItemError('family_scope', 'The helper family inventory is invalid.')
            duplicate = os.dup(fd)
            os.set_inheritable(duplicate, False)
            leases.append(_Hold(path, duplicate, mode, borrowed=True))
        return Lent(leases)
    except BaseException:
        Lent._close(leases)
        raise


@contextlib.contextmanager
def exclusive(data_dir, kernels, *, what="delete", wait_s=EXCLUSIVE_WAIT_S):
    """Take the selected families exclusively, with a bounded named busy refusal."""
    names = sorted(set(kernels))
    deadline = time.monotonic() + max(0, wait_s)
    with hold(data_dir, [], what=what):
        paths = sorted({lock_path(data_dir, name) for name in names})
        created = []
        try:
            for path in paths:
                current = _here().get(path)
                if current and current.shared[0] > 1:
                    raise FamilyBusy("A scheduled helper still owns this kernel family.")
                if current and current.mode == "ex":
                    continue
                if current:
                    raise FamilyBusy("An existing shared request cannot become an exclusive creator.")
                while True:
                    try:
                        current = _take(path, "ex", blocking=False)
                        created.append(current)
                        break
                    except (BlockingIOError, FamilyBusy):
                        if time.monotonic() >= deadline:
                            raise FamilyBusy("The kernel family is in use.") from None
                        time.sleep(0.025)
            yield names
        finally:
            for lease in reversed(created):
                _drop(lease)


@contextlib.contextmanager
def restore_exclusive(data_dir, *, blocking=False, wait_s=None):
    """Exclude all families, including claims that did not exist before restore. wait_s bounds the
    wait for the requests in flight to leave."""
    path = store_lock_path(data_dir)
    current = _here().get(path)
    if current is not None and (current.mode != 'ex' or current.shared[0] > 1):
        raise ItemError("store_busy", "Restore cannot run inside an active family request.")
    try:
        lease = _take(path, "ex", blocking=blocking or wait_s is not None,
                      deadline=None if wait_s is None else time.monotonic() + max(0, wait_s))
    except FamilyBusy as exc:
        raise ItemError("store_busy", "An active request or helper prevents restore.") from exc
    try:
        yield
    finally:
        _drop(lease)


def _after_fork():
    # at the fork, because it closes the child's copies of the leases' lock files. _LOCAL is not
    # forksafe.fresh, whose renewal runs first: a lease only it holds would leave _ALL unclosed.
    for lease in list(_ALL):
        if lease.fd is not None:
            with contextlib.suppress(OSError):
                os.close(lease.fd)  # Never LOCK_UN on a parent's open file description.
            lease.fd = None
    _LOCAL.__dict__.clear()


os.register_at_fork(after_in_child=_after_fork)
