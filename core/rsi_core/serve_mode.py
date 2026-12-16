"""The mode a public server runs in, and the keep-nothing scope of one request.

CPU-only (``KG_CPU_ONLY=1``): the server offers no GPU run. The switch is one env name read on every
call, so a process and the children that inherit its environment always agree. "1" is on; unset,
empty or "0" is off; any other value raises, because a typo must never read as off. A server calls
:func:`check` at startup so a bad value refuses to start.

``KG_EPHEMERAL`` was KernelBox's ephemeral server mode, which is gone: ``kbox mcp --storeless`` is
the one server that keeps no store now. Nothing turns it on any more, so :func:`check` refuses it by
name, because a server that went on and kept data for someone who asked it to keep none would be a
wrong answer.

A serve may separately bind :func:`local_memo_scope` to the kernel that owns derived files.
This does not change history, GPU transport or private policy. An unnamed owner gets temporary
files only, and ended or raw-inherited scopes cannot be reused by a later computation. A process
that serves only that one kernel, and ends when it is deleted, says so with :func:`reside`, so
its process memos stay warm between that kernel's operations as they do outside a serve
(:func:`process_memos`).
"""
from __future__ import annotations

import collections
import contextlib
import contextvars
import functools
import os
import threading
import time
import weakref
from typing import Iterator, List, Optional

from . import forksafe

__all__ = ["EPHEMERAL_ENV", "CPU_ONLY_ENV", "EPHEMERAL_CODE", "CPU_ONLY_CODE",
           "cpu_only", "check", "retired_mode_refusal", "refusal",
           "request_scope", "keep_nothing", "remote_keep_nothing", "private_backend", "remote_scope",
           "local_memo_scope", "local_memo_owner", "local_memo_path", "local_memo_cleanup",
           "carry_local_memos", "owned_memos", "process_memos", "reside", "resident_memo",
           "resident_ram_memo", "server_trees", "server_tree", "server_tree_memo",
           "session_memo_dir", "batch_memo", "forked_child",
           "memo", "in_batch_memo", "public_env_conflicts",
           "LAST_USE_S", "LastUse", "sweep", "stamped", "mark_guest_worker", "guest_worker"]

#: The removed server mode's switch, which only :func:`retired_mode_refusal` reads now.
EPHEMERAL_ENV = "KG_EPHEMERAL"
CPU_ONLY_ENV = "KG_CPU_ONLY"
# the refusal codes a client branches on (HTTP 403 in KernelScope)
EPHEMERAL_CODE = "ephemeral_mode"
CPU_ONLY_CODE = "cpu_only"


def _flag(name: str, raw: Optional[str]) -> bool:
    value = (raw or "").strip()
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"{name}={raw!r} is invalid: use 1 for on, or 0 or unset for off")


def cpu_only() -> bool:
    """Whether this process offers no GPU run (``KG_CPU_ONLY``)."""
    return _flag(CPU_ONLY_ENV, os.environ.get("KG_CPU_ONLY"))


def retired_mode_refusal(environ=None) -> Optional[str]:
    """Why a server refuses to start because its environment still asks for the removed ephemeral
    mode (``KG_EPHEMERAL`` set to anything but empty or "0"), or None. ``environ`` defaults to
    ``os.environ``."""
    raw = (os.environ if environ is None else environ).get(EPHEMERAL_ENV)
    if (raw or "").strip() in ("", "0"):
        return None
    return (f"{EPHEMERAL_ENV}={raw!r} is refused: KernelBox's ephemeral server mode was removed, so "
            "this server would keep what you asked it to keep nothing of. Unset it. kbox mcp "
            "--storeless is the KernelBox that keeps no store")


def check() -> None:
    """Raise ValueError naming the variable when a switch has a bad value, or the environment still
    asks for the removed ephemeral mode (:func:`retired_mode_refusal`)."""
    why = retired_mode_refusal()
    if why:
        raise ValueError(why)
    cpu_only()


def refusal(what: str, hint: str = "", *, code: str = EPHEMERAL_CODE) -> dict:
    """The refusal payload for a feature this server's mode turns off: ``what`` names the
    feature in a few words."""
    if code not in (EPHEMERAL_CODE, CPU_ONLY_CODE):
        raise ValueError(f"unknown serve-mode refusal code {code!r}")
    why = ("nothing is saved on this server" if code == EPHEMERAL_CODE
           else "this server runs nothing on a GPU")
    out = {"ok": False, "code": code, "error": f"{what} is off: {why}"}
    if hint:
        out["hint"] = hint
    return out


# A per-request "keep nothing" mark, for a request that must leave nothing behind (the ISA viewer's,
# or a SASS text edit's trial). A ContextVar follows the request across ``asyncio.to_thread`` and the router's thread hops, so
# code deep in a tool (the sassedit replay cache, the verdict store, the nvdisasm store) that
# cannot see the request can still ask :func:`keep_nothing`.
_request_mark: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "kg_serve_mode_request_mark", default=False)
# Whether a keep-nothing request may still use this process's in-RAM memos (memo_in_ram).
_memory_mark: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "kg_serve_mode_memory_mark", default=False)


@contextlib.contextmanager
def request_scope(on: bool, *, memory: bool = False) -> Iterator[None]:
    """Mark the current request as keep-nothing for its duration (a server enters this for a
    person-tier guest). ``memory`` lets such a request still use this process's in-RAM memos
    (:func:`memo_in_ram`): a guest's data must not reach a disk or a log, but RAM goes with the
    process. Nested scopes restore the outer values."""
    token = _request_mark.set(bool(on))
    mem = _memory_mark.set(bool(on and memory))
    try:
        yield
    finally:
        _memory_mark.reset(mem)
        _request_mark.reset(token)


def memo_in_ram() -> bool:
    """Whether this call may keep what it derives in an in-RAM process memo: an ordinary request,
    or a keep-nothing one whose scope allows memory (a person-tier guest's)."""
    return not keep_nothing() or _memory_mark.get()


# None is an ordinary CLI/public warm-up. A bound scope without a directory knows no sole
# kernel owner: it may compute, but no lasting local memo belongs to it.
_local_memo = contextvars.ContextVar("kg_local_memo", default=None)


def local_memo_owner():
    """The local derivative owner's (directory, byte budget), or None outside serve ownership."""
    value = _local_memo.get()
    if value is not None and (value[4][0] or value[5] != os.getpid()):
        return (None, 0)                   # a copied context cannot revive an ended owner
    return value[:2] if value is not None else None


def local_memo_path(path: str) -> bool:
    """Whether path belongs to the current operation's generated derivative tree."""
    owner = local_memo_owner()
    if owner is None or owner[0] is None:
        return False
    root, path = os.path.realpath(owner[0]), os.path.realpath(path)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def local_memo_cleanup(fn) -> bool:
    """Register fn(owner) once per scope/process, returning whether it acquired a new lease.

    The callback receives (directory, byte budget) when the scope closes, before its caller
    releases the kernel lifetime hold. A copied ended scope cannot register new resources.
    """
    value = _local_memo.get()
    if value is not None and not value[4][0] and value[5] == os.getpid():
        pid = os.getpid()
        fresh = value[2].get(fn) != pid
        value[2][fn] = pid
        return fresh
    return False


def owned_memos() -> bool:
    """Whether local derivatives belong to a serve owner."""
    return local_memo_owner() is not None


# The one owner directory this process serves alone, the pid that said so, and the memos that
# live as long as it resides there (reside, resident_memo)
_RESIDENT: list = [None, None, {}]


def reside(directory: Optional[str]) -> None:
    """Say this process serves only the kernel whose derivative directory is ``directory`` and ends
    when that kernel is deleted, as the worker of one kernel's lanes does; None says it serves
    several. A fork child keeps none of it, since it is not that process."""
    _RESIDENT[:] = [directory, os.getpid(), {}]


def resident_memo(name) -> Optional[dict]:
    """The memo for site ``name`` that lives as long as this process resides in the current
    owner's directory, for state a site keeps per owner rather than in a process-wide table (the
    SASS editor's Session), or None where :func:`process_memos` is false or no owner is bound."""
    if _local_memo.get() is None or not process_memos():
        return None
    return _RESIDENT[2].setdefault(name, {})


def resident_ram_memo(name) -> Optional[dict]:
    """:func:`resident_memo` for in-RAM state that a keep-nothing request whose scope allows memory
    (:func:`memo_in_ram`) may also keep, such as a SASS check's trial apply that keeps no verdict: the
    memo for site ``name`` of the process that resides in the bound owner's directory, a process-wide
    one outside a serve owner, and None where neither holds or the request may keep nothing in RAM."""
    if not memo_in_ram():
        return None
    value = _local_memo.get()
    if value is None:
        return _PROCESS_RAM.setdefault(name, {})
    if (value[0] is not None and value[0] == _RESIDENT[0] and _RESIDENT[1] == os.getpid()
            and not value[4][0] and value[5] == os.getpid()):
        return _RESIDENT[2].setdefault(name, {})
    return None


_PROCESS_RAM: dict = {}


# A guest build's worker (kernelscope's serve/guest_build.py) serves many visitors' builds in turn, and what it keeps
# of them in RAM may live only while it is used: each table that keeps content past one build is a LastUse, and the
# worker sweeps them (sweep) before each build and at each wait for its next job, dropping what no build has used for
# LAST_USE_S. That is under the owner's 15 minutes by a 60 s build and a 30 s wait, the longest a sweep can be late.
LAST_USE_S = 13.5 * 60
#: the sweep's clock, which a test replaces
CLOCK = time.monotonic
# the pid of the process that mark_guest_worker marked, so that a fork child is none
_GUEST = [None]
_TABLES: "weakref.WeakValueDictionary" = weakref.WeakValueDictionary()   # id -> LastUse


def mark_guest_worker() -> None:
    """Say this process is a guest build's worker, which turns on its LastUse tables' expiry (and the guest behaviour
    that asks guest_worker); a process it forks is not one, and a signed-in person's worker never is."""
    _GUEST[0] = os.getpid()


def guest_worker() -> bool:
    """Whether :func:`mark_guest_worker` marked this very process."""
    return _GUEST[0] == os.getpid()


class LastUse(collections.OrderedDict):
    """An ordered table whose entries go once no one has used them for LAST_USE_S. In a guest build's worker
    (:func:`guest_worker`), or in any process when ``timed`` (the serve's own reply memo), each insert and each
    ``move_to_end`` stamps its entry, and :func:`sweep` drops, under ``lock`` (the lock the table's site holds, or a
    function that returns it), every stamped entry unused for longer, and every one inserted more than ``max_age``
    seconds ago, whatever its use since, calling ``on_drop(key, value)`` for each. Elsewhere it is a plain
    OrderedDict, so a signed-in person's table works as before. The sites promote an entry on each hit
    (:meth:`hit`), so a stamp is its last use. :meth:`put` bounds it by count and by the bytes of its values, which
    it counts in ``bytes`` (of str and bytes values) while entries come and go only by put, clear and the sweep."""

    def __init__(self, lock=None, on_drop=None, timed=False, max_age=None):
        super().__init__()
        self.lock, self.on_drop, self.timed, self.max_age = lock, on_drop, timed, max_age
        self.used, self.made, self.bytes = {}, {}, 0
        _TABLES[id(self)] = self

    def _stamp(self, key) -> None:
        if self.timed or guest_worker():
            self.used[key] = CLOCK()
            self.made.setdefault(key, self.used[key])

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._stamp(key)

    def move_to_end(self, key, last=True):
        super().move_to_end(key, last)
        self._stamp(key)

    def clear(self):
        super().clear()
        self.used.clear()
        self.made.clear()
        self.bytes = 0

    def hit(self, key):
        """The value of ``key``, promoted to the newest (a use), or None."""
        value = self.get(key)
        if value is not None:
            self.move_to_end(key)
        return value

    def put(self, key, value, max_items=None, max_bytes=None) -> None:
        """Keep ``value`` under ``key`` as the newest entry, then drop the oldest while the table holds more than
        ``max_items`` entries or more than ``max_bytes`` of their values' len()."""
        if key in self:
            self._drop(key)
        super().__setitem__(key, value)
        self._stamp(key)
        self.bytes += _size(value)
        while self and ((max_items is not None and len(self) > max_items)
                        or (max_bytes is not None and self.bytes > max_bytes)):
            self._drop(next(iter(self)))

    def _drop(self, key) -> None:
        value = super().pop(key)
        self.used.pop(key, None)
        self.made.pop(key, None)
        self.bytes -= _size(value)
        if self.on_drop is not None:
            self.on_drop(key, value)

    def drop_unused(self, before: float) -> None:
        """Drop each entry last used at or before ``before`` (CLOCK's time) or made over ``max_age`` ago, and the
        stamps of entries gone."""
        lock = self.lock() if callable(self.lock) else self.lock
        old = CLOCK() - self.max_age if self.max_age is not None else None
        with lock if lock is not None else contextlib.nullcontext():
            for key, at in list(self.used.items()):
                if key not in self:
                    del self.used[key]
                    self.made.pop(key, None)
                elif at <= before or (old is not None and self.made.get(key, at) <= old):
                    self._drop(key)


def _size(value) -> int:
    return len(value) if isinstance(value, (bytes, str)) else 0


def stamped() -> int:
    """How many entries this process's LastUse tables hold stamped, which a sweep may drop: in a guest build's worker,
    what it keeps of visitors' builds."""
    return sum(len(table.used) for table in list(_TABLES.values()))


_CLEARS: list = []          # what a sweep in a guest build's worker clears whole (clear_at_sweep)


def clear_at_sweep(clear) -> None:
    """Have each :func:`sweep` in a guest build's worker call ``clear()``: for a memo that may hold a visitor's text
    but cannot stamp its entries (a functools.lru_cache's cache_clear), so there it lasts one build. Elsewhere the
    memo keeps what it keeps."""
    _CLEARS.append(clear)


def sweep(max_idle: Optional[float] = None) -> None:
    """Drop from every :class:`LastUse` table of this process what no one has used for ``max_idle`` seconds
    (LAST_USE_S), and in a guest build's worker clear the memos :func:`clear_at_sweep` names: a guest build's worker
    sweeps before each build and at each wait for a job, and the serve for its reply memo. A table that stamps nothing
    (a signed-in person's) loses nothing."""
    before = CLOCK() - (LAST_USE_S if max_idle is None else max_idle)
    for table in list(_TABLES.values()):
        if table.used:
            table.drop_unused(before)
    if guest_worker():
        for clear in list(_CLEARS):
            clear()


def process_memos() -> bool:
    """Whether a process memo may keep what this call derives, rather than only its batch: always
    outside a serve owner, and inside one only when this process resides in that owner's directory
    (:func:`reside`) and the request keeps something. The files an owner's calls derive go to its
    directory either way (:func:`session_memo_dir`)."""
    value = _local_memo.get()
    if value is None:
        return True
    return (value[0] is not None and value[0] == _RESIDENT[0] and _RESIDENT[1] == os.getpid()
            and not value[4][0] and value[5] == os.getpid() and not keep_nothing())


# Listings of server-owned trees, the one category a scope with no sole owner may keep past its
# batch. A serve's helper start computes the workflow pool's key in such a scope
# (local_memo_scope(None)), where process_memos() is false, so the trees the key covers were listed
# whole again for every ktime: about 0.5 s of the serve's CPU on the release box. Those listings name
# only the serve's own files: its tool code, its site directories and its scheduler bundle, whose
# roots the serve fixes when it starts (server_trees), never from a request or a person's workspace.
# A directory's listing may so be kept for the serve's life (server_tree_memo) when its real path
# lies under one of those roots and under none of the directories the serve names as a person's
# (its data, work and people directories), whoever's request made the walk, one that keeps nothing
# included, because nothing in such a listing came from a request. Nothing else changes:
# process_memos() is still false in such a scope, and nothing a person owns or can influence is
# kept. A fork child keeps none of it, since it is not the serve that fixed the trees.
# The trust rule: the roots the operator's settings name at boot (the checkout, the site
# directories, $SASS_ISA_STALL and its kin) are trusted to be the serve's own, and pointing one at a
# person's folder is a misconfiguration, which nothing checks. A person acts only through the
# serve and their own workspace, which is never kept. What is kept follows no symlink: the walk
# keeps no listing that holds a symlink or names a directory outside these trees, and none it
# reached through one (kerneltools.workflow_pool._Listings).
_SERVER_TREES: list = [None, (), (), {}]   # the pid that fixed them, their roots, the never-kept, the memo


def server_trees(roots, *, never=()) -> None:
    """Fix the trees whose listings this serve may keep for its life (:func:`server_tree_memo`):
    ``roots``, its own code trees, site directories and scheduler bundle as its start finds them,
    and ``never``, the directories of what a person owns or sends, which no kept listing may come
    from even under a root. A serve calls it once, at its start, never with a path from a request.
    Each path counts by its real path now. A later call replaces the trees and empties the memo, and
    ``roots`` None unfixes them, as before any call (a test's reset)."""
    if roots is None:
        _SERVER_TREES[:] = [None, (), (), {}]
        return

    def prefixes(paths):
        return tuple(os.path.join(os.path.realpath(p), "") for p in paths if p)
    _SERVER_TREES[:] = [os.getpid(), prefixes(roots), prefixes(never), {}]


def server_tree(real_path: str) -> bool:
    """Whether a listing of the directory at ``real_path`` (a path with no symlink in it) may be
    kept in :func:`server_tree_memo`: it lies under a root :func:`server_trees` fixed in this
    process, and under no directory named there as never kept."""
    pid, roots, never, _memo = _SERVER_TREES
    if pid != os.getpid():
        return False
    path = os.path.join(real_path, "")
    return path.startswith(roots) and not path.startswith(never)


def server_tree_memo() -> Optional[dict]:
    """The memo of listings of server-owned trees, which lives as long as this serve, for the
    directories :func:`server_tree` accepts only; None where no tree was fixed in this process."""
    pid, _roots, _never, memo = _SERVER_TREES
    return memo if pid == os.getpid() else None


# How many walks over the server trees, the deploy walk's own left out, have begun in this process
# (begin_tree_walk): the deploy walk (kerneltools.workflow_pool.walk_server_trees) notes the count
# as it starts and yields once it moves, so no request's walk waits for it. One count for the
# process, because the walks that move it run on request threads and the deploy walk on its own.
_TREE_WALKS: list = [0]


def begin_tree_walk() -> None:
    """Count a walk over the server trees, a helper start's or a request's key walk, as begun in
    this process, so that a deploy walk under way yields to it (:func:`tree_walks`)."""
    _TREE_WALKS[0] += 1


def tree_walks() -> int:
    """How many walks :func:`begin_tree_walk` has counted in this process."""
    return _TREE_WALKS[0]


@contextlib.contextmanager
def local_memo_scope(directory: Optional[str], max_bytes: int = 64 << 20):
    """Bind local derivatives to one owned directory, without changing history or GPU policy.

    A None directory means the serve knows no sole owner and must persist nothing. Outside
    this scope, library callers retain their ordinary CLI caches.
    """
    if directory is not None and not os.path.isabs(directory):
        raise ValueError("a local memo owner needs an absolute directory")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise ValueError("a local memo budget must be nonnegative bytes")
    callbacks = {}
    closed = [False]
    token = _local_memo.set((directory, max_bytes, callbacks, [], closed, os.getpid()))
    try:
        yield
    finally:
        closed[0] = True
        try:
            with contextlib.ExitStack() as closing:
                for fn, pid in list(callbacks.items()):
                    if pid == os.getpid():
                        closing.callback(fn, (directory, max_bytes))
        finally:
            _local_memo.reset(token)


def carry_local_memos(fn):
    """Carry only a local memo's owner into a helper, with an independent resource lifetime, and
    the request's keep-nothing mark and whether it may keep RAM memos, which a helper's fresh context
    would otherwise drop."""
    owner = local_memo_owner()
    if owner is None:
        return fn
    mark, memory = _request_mark.get(), _memory_mark.get()

    @functools.wraps(fn)
    def run(*args, **kwargs):
        with request_scope(mark, memory=memory), local_memo_scope(*owner), batch_memo():
            return fn(*args, **kwargs)
    return run


_private_backend = False
_private_remote = contextvars.ContextVar("private_remote_policy", default=False)


def private_backend() -> None:
    """This process and its descendants permanently belong to one expiring person."""
    global _private_backend
    _private_backend = True


def is_private_backend() -> bool:
    """Whether this process belongs to one person's backend (:func:`private_backend`), whose
    workspace one size limit governs (kernelscope's serve/usage.py)."""
    return _private_backend


@contextlib.contextmanager
def remote_scope(private: bool = True):
    token = _private_remote.set(bool(private))
    try:
        yield
    finally:
        _private_remote.reset(token)


def remote_keep_nothing() -> bool:
    """The remote policy is independent of local cache ownership and local history."""
    return _private_backend or _private_remote.get()


def session_memo_dir(name: Optional[str] = None) -> Optional[str]:
    """The current serve owner's derivative directory, or None outside a :func:`local_memo_scope`.

    A serve without a sole owner, or a request that keeps nothing, receives a temporary
    directory removed at scope exit. The caller creates the selected subdirectory and keeps it
    within the owner's byte budget (:func:`local_memo_owner`).
    """
    local = _local_memo.get()
    if local is None:
        return None
    if local[4][0] or local[5] != os.getpid():
        raise OSError("the local memo owner's scope has ended")
    root = None if keep_nothing() else local[0]
    if root is None:
        # Multi-kernel/unnamed work may need files while it runs, but no directory can
        # belong to one kernel. Its scope owns a temporary tree instead of a lasting cache.
        import tempfile
        temporary = local[3]
        if not temporary or temporary[0] != os.getpid():
            import shutil
            made = tempfile.mkdtemp(prefix="kg-local-memo-")
            temporary[:] = [os.getpid(), made]
            # gone already when it was made in a directory its op removed first (a guest build's scratch), which must
            # not fail the op as it ends
            local_memo_cleanup(lambda owner: shutil.rmtree(made, ignore_errors=True))
        root = temporary[1]
    path = os.path.join(root, name) if name else root
    if local[0] is not None and os.path.realpath(path) != path:
        raise OSError("a local memo path leaves its owning directory through a symlink")
    return path


def keep_nothing() -> bool:
    """Whether nothing a user sends may be kept, from the current request's mark
    (:func:`request_scope`). This is the one question deep tool code asks before it writes a shared
    or lasting store."""
    return _request_mark.get()


# A request that keeps nothing may still memoize within one batch of work (a workflow batch, one
# sassedit verb, one Scheduler call): the scheduler classifies the same rows thousands of times
# over a batch's fills, and recomputing every answer made a keep-nothing SASS trace fill about 3.5
# times slower (fp8_dequant on the build box). The batch's memos live in this ContextVar, never in
# a module or engine, so no other request sees them, and they are cleared when the batch ends.
_batch: "contextvars.ContextVar[Optional[_Scope]]" = contextvars.ContextVar(
    "kg_serve_mode_batch_memo", default=None)
_MISS = object()
_BATCH_LOCK = forksafe.held(threading.Lock())
_BATCH_SCOPES = weakref.WeakValueDictionary()


class _Scope(dict):
    """One batch's memos by site. ``closed`` is set when the batch ends, because a context copied
    inside the batch (a thread it started) still holds this scope afterwards, and must find no
    batch open rather than fill the scope again."""

    __slots__ = ("closed", "__weakref__")

    def __init__(self):
        super().__init__()
        self.closed = False


def _empty_batch(scope):
    scope.closed = True
    for kept in list(scope.values()):
        kept.clear()
    scope.clear()


def _batch_after_fork():
    # Callers can retain a memo or a copied Context independently of the ContextVar.
    # Empty those same containers before the child can run any user computation.
    for scope in list(_BATCH_SCOPES.values()):
        _empty_batch(scope)
    _batch.set(None)
    _BATCH_SCOPES.clear()


os.register_at_fork(after_in_child=_batch_after_fork)


class _Layered(dict):
    """A batch's own row memo over the shared one: a read falls back to the shared memo (what a
    trusted warm-up or another request kept), and a write stays in the batch."""

    __slots__ = ("shared",)

    def __init__(self, shared):
        super().__init__()
        self.shared = shared

    def __missing__(self, key):
        return self.shared[key]

    def get(self, key, default=None):
        v = dict.get(self, key, _MISS)
        return self.shared.get(key, default) if v is _MISS else v

    def __contains__(self, key):
        return dict.__contains__(self, key) or key in self.shared


class _LayeredSet(set):
    """The set form of :class:`_Layered`: membership reads both, add and discard touch only the
    batch's own set."""

    __slots__ = ("shared",)

    def __init__(self, shared):
        super().__init__()
        self.shared = shared

    def __contains__(self, item):
        return set.__contains__(self, item) or item in self.shared


@contextlib.contextmanager
def batch_memo() -> Iterator[dict]:
    """Let the memos :func:`memo` hands out live until this block ends. The outermost scope wins,
    so a nested one (a verb inside a workflow batch, a Scheduler call inside a verb) shares it.
    When it ends every memo is emptied and the scope is closed, so a thread still holding one finds
    it empty, and a context copied inside the batch finds no batch open and adds nothing to it. A
    server enters it once per batch of one request's work; the threads a batch starts inherit it
    through their copied context. It yields the batch's memos by site (the outermost scope's),
    which a test reads to see what the batch kept. In a process marked by :func:`forked_child` the
    child's own batch is the outermost one, so this block nests in it and ends nothing."""
    outer = _open_batch()
    if outer is not None:
        yield outer
        return
    born = os.getpid()
    with _BATCH_LOCK:
        scope = _Scope()
        _BATCH_SCOPES[id(scope)] = scope
        token = _batch.set(scope)
    try:
        yield scope
    finally:
        if os.getpid() == born:
            with _BATCH_LOCK:
                _empty_batch(scope)
                _batch.reset(token)
                _BATCH_SCOPES.pop(id(scope), None)


# The pid of the forked child that runs one call for its parent, and that call's batch (forked_child)
_CHILD: list = [None, None]


def forked_child() -> None:
    """Say this process is a forked child that runs one call for its parent and then exits
    (rsi_core.speculate's child, ktime's forked plans). The owner scope it inherited is still open
    (its closed flag is False) but names the parent's pid, so :func:`memo` would hand it no memo,
    and every memoized answer would be computed again at each call. On G1's block (the sblk
    ``__sass__`` build, 8,128 rows, on private offline serves) each forked fill took 182
    to 197 CPU s that way against 7 to 21 CPU s with memos, and the patch's assemble step took
    177.8 s against 59.0 s. Once marked, :func:`memo` in this process, in whatever context it runs (a
    context copied in the parent, as sassedit.sched.plan_ahead's child runs its body in, included),
    hands out the memos of one batch of this process's own, the outermost batch for the rest of
    the child's life: a batch the child opens nests in it, so a plan_ahead child's fills share
    their memos. Such a memo keeps the child's writes and reads through to the shared memo it
    inherited when that is a plain dict or set. The batch lives only in the child's memory, so
    nothing the child derives reaches its parent or another request. Nothing else changes. The
    inherited scope's pid still differs, so :func:`session_memo_dir` refuses and the child makes no
    directory, with one exception: a :func:`carry_local_memos` helper the child starts opens
    ``local_memo_scope(None, 0)`` and so makes a ``kg-local-memo-*`` temporary tree, which a SIGKILL
    strands, as in any process. A process that is not marked (a fork of the child included, until it
    marks itself) gets no memo, as before. Marking a process again changes nothing, so the batch it
    handed out first stays the one a fork of it empties (_batch_after_fork)."""
    with _BATCH_LOCK:                      # one check and publication, so two threads keep one batch
        if _CHILD[0] == os.getpid():
            return
        scope = _Scope()
        _BATCH_SCOPES[id(scope)] = scope   # so a fork of the child empties it (_batch_after_fork)
        _CHILD[:] = [os.getpid(), scope]


def memo(name, shared):
    """The memo a call may fill now, for the site ``name`` (any hashable key, unique to the site
    and to whatever the memo's answers depend on that its key leaves out). Outside keep-nothing it
    is ``shared`` itself wherever :func:`process_memos` allows it (outside a serve owner, or in
    the process that resides in its directory). When the request keeps nothing, or the owner's
    process also serves other kernels, it is the open :func:`batch_memo`'s own memo for ``name``,
    which reads through to ``shared`` when ``shared`` is a plain dict or set and is empty otherwise
    (an ordered LRU, whose site reads ``shared`` first itself). With no batch open (a process
    marked by :func:`forked_child` always has its own open) it is None, and the site memoizes
    nothing. ``shared`` is a dict, a set or None, because the batch empties each memo
    it handed out with ``clear()``. A name that holds ``id()`` of an owner relies on the owner
    living through the batch (owners are cached per process), since a freed owner's id can be
    reused."""
    local = _local_memo.get()
    if local is not None and (local[4][0] or local[5] != os.getpid()):
        if local[4][0] or _CHILD[0] != os.getpid():
            return None                    # an ended scope, or another process's
    elif not keep_nothing() and process_memos():
        return shared
    if shared is not None and not isinstance(shared, (dict, set)):
        raise TypeError("serve_mode.memo(%r): a %s memo cannot be emptied when the batch ends; "
                        "pass a dict, a set or None" % (name, type(shared).__name__))
    scope = _open_batch()
    if scope is None:
        return None
    kept = scope.get(name)
    if kept is None:
        if type(shared) is dict:
            kept = _Layered(shared)
        elif type(shared) is set:
            kept = _LayeredSet(shared)
        else:
            kept = type(shared)() if shared is not None else {}
        kept = scope.setdefault(name, kept)
    return kept


def in_batch_memo() -> bool:
    """Whether a :func:`batch_memo` is open in this context, as it always is in a process marked by
    :func:`forked_child`."""
    return _open_batch() is not None


def _open_batch():
    # the context's open batch, else a marked child's own (forked_child), else None
    scope = _batch.get()
    if scope is not None and not scope.closed:
        return scope
    return _CHILD[1] if _CHILD[0] == os.getpid() else None


def public_env_conflicts(environ: Optional[dict] = None) -> List[str]:
    """Environment settings that a public server must refuse, one short line each (empty when
    clean). These are operator opt-ins that would write a user's bytes outside the user's session,
    read host files, or weaken the compile sandbox, so a public serve refuses to start with any of
    them set, rather than silently overriding the operator. ``environ`` defaults to
    ``os.environ``."""
    env = os.environ if environ is None else environ

    def _set(name: str) -> bool:
        return bool((env.get(name) or "").strip())

    out: List[str] = []
    if (env.get("KSCOPE_NVCC_FLAGS_POLICY") or "").strip().lower() == "arbitrary":
        out.append("KSCOPE_NVCC_FLAGS_POLICY=arbitrary lets a posted nvcc flag name any host path "
                   "or carry a shell metacharacter: a public serve needs the safe policy")
    if _set("KBOX_SCHED_DEBUG"):
        out.append("KBOX_SCHED_DEBUG writes a scheduler log that can quote a user's SASS to a "
                   "fixed path: unset it on a public serve")
    if _set("KBOX_SCHED_CAPTURE"):
        out.append("KBOX_SCHED_CAPTURE writes a user's instruction texts to a path: unset it on a "
                   "public serve")
    if _set("KSCOPE_WATCH_ROOTS"):
        out.append("KSCOPE_WATCH_ROOTS makes the serve read host files a user never sent: unset it "
                   "on a public serve")
    if _set("KSCOPE_IMPORT_INBOX"):
        out.append("KSCOPE_IMPORT_INBOX imports files by host path outside any session: unset it "
                   "on a public serve")
    if _set("RSI_TOOL_ENV_PASS"):
        out.append("RSI_TOOL_ENV_PASS passes extra environment, possibly credentials, into a "
                   "compile of posted code: unset it on a public serve")
    return out
