"""Per-session caches (schema, assembler, decode, file, provenance) and per-operation state.
DEFAULT is the process's Session and bound() selects another for a block; a request that keeps
nothing (rsi_core.serve_mode.keep_nothing) runs on a Session of its own. The material arch is a
ContextVar, so threads never select each other's schema; narration never replaces process streams."""
from __future__ import annotations

import contextlib
import contextvars
import os
import weakref
from typing import Iterator, Optional

from rsi_core import serve_mode
from kerneltools.sassedit.registry import DEFAULT_REGISTRY, EditContext, EngineRegistry

__all__ = ["Session", "DEFAULT", "current", "bound", "material_sm",
           "set_material_sm", "material",
           "operation", "emit", "refuse", "note", "note_append", "note_json", "note_error",
           "MEMO_MAX", "memo_put", "EngineRegistry", "EditContext"]


class Session(EditContext):
    """The caches of one SASS-edit "process view"."""

    def __init__(self, registry: EngineRegistry = DEFAULT_REGISTRY) -> None:
        super().__init__(registry=registry)
        _SESSIONS.add(self)

    def clear_files(self) -> None:
        """Forget every cached file read and derived result."""
        with self.file_lock:
            self.file_stat_keys.clear()
            self.file_bytes.clear()
            self.derived.clear()

    def clear_dump_replays(self) -> None:
        """Drop the replayable dump trees (a subprocess starts with none)."""
        import os
        import shutil
        with self.dump_replay_lock:
            slots = list(self.dump_replay_slots.values())
            self.dump_replay_slots.clear()
        for tree, _summary in slots:
            shutil.rmtree(os.path.dirname(tree), ignore_errors=True)

    def warm(self, arch: Optional[str] = None, *,
             sched_modes: tuple = ("exact",), assembler: bool = True,
             provenance: bool = True) -> dict:
        """Pay the lazy first-request costs for ``arch`` now (schemas, provenance, assembler and oracle,
        the scheduler per mode): ``{step: seconds or error text}``; never raises. ``assembler=False``
        and ``provenance=False`` skip those steps (the boot fastload bake wants only the on-disk
        scheduler tables)."""

        from kerneltools.sassedit import sched

        with bound(self):
            return sched.warm_up(arch, sched_modes=sched_modes, assembler=assembler,
                                         provenance=provenance)

    def identity(self) -> Optional[str]:
        """A key that changes whenever this session's edit machinery does (toolchain, solver sources,
        nvdisasm, the assembler server, this package's sources); SM-neutral. None: nothing may be
        memoized."""

        from kerneltools.sassedit import provenance

        with bound(self):
            # refs=False: a push or fetch elsewhere in a shared .git does not change the machinery
            dep = provenance.dependency_capabilities_key(ambient_sm=False, refs=False)
            script = provenance.workflow_script_key(refs=False)
        if dep is None or script is None:
            return None
        import hashlib
        return hashlib.sha256(repr(("sassedit-session-v1", dep, script)).encode()).hexdigest()


# every live Session, so a fork child can drop the state that names the parent
_SESSIONS: "weakref.WeakSet[Session]" = weakref.WeakSet()


def _after_fork_in_child() -> None:
    # at the fork, not on first use: a garbage collection in the child could run a parent root's
    # finalizer before any use, and each session's lock is its own, so forksafe cannot hold them
    for s in list(_SESSIONS):
        # a parent thread may have held any session cache lock at the fork: renew every lock so the
        # child starts free while keeping pure cached answers
        s._reinit_locks_after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


# created at import: construction only makes empty containers and locks
DEFAULT = Session()

_BOUND: "contextvars.ContextVar[Optional[Session]]" = contextvars.ContextVar(
    "kerneltools.sassedit.session", default=None)
_MATERIAL_SM: "contextvars.ContextVar[Optional[int]]" = contextvars.ContextVar(
    "kerneltools.sassedit.material_sm", default=None)
# A request that keeps nothing caches a user's bytes (timings, file bytes, dumped cubins, assembled
# words) in a Session of its own, never in DEFAULT: its open batch's, else one made on its first use
# in the request's context, so every cache dies with the request. A fresh Session costs a request
# about 0.15 to 0.2 s of warm-up per call.
_REQUEST: "contextvars.ContextVar[Optional[Session]]" = contextvars.ContextVar(
    "kerneltools.sassedit.request_session", default=None)


def current() -> Session:
    """The session this call runs on: the one bound() made current, else a serve owner's own (one
    for as long as this process resides in the owner's directory, rsi_core.serve_mode.resident_memo,
    else one for the batch), else, when the request keeps nothing, its open batch's (a marked
    forked child's own batch included, which a fork of the child empties) or its context's, else
    DEFAULT. An owner's Session is never DEFAULT, whose reports a warm parent may have made outside
    any owner."""
    session = _BOUND.get()
    if session is not None:
        return session
    local = serve_mode.local_memo_owner()
    if local is not None:
        memo = (serve_mode.resident_memo("sassedit.session") if serve_mode.process_memos()
                else serve_mode.memo(("sassedit.local-session", local), None))
        if memo is None:
            return Session()
    elif not serve_mode.keep_nothing():
        return DEFAULT
    else:
        memo = serve_mode.memo("sassedit.request-session", None)
        if memo is None:                   # no batch open
            session = _REQUEST.get()
            if session is None:
                session = Session()
                _REQUEST.set(session)
            return session
    session = memo.get("session")
    # setdefault: a helper thread and the operation may both make the first one
    return session if session is not None else memo.setdefault("session", Session())


@contextlib.contextmanager
def request_batch() -> Iterator[None]:
    """A batch of one request's work (a workflow batch, or a verb outside one): the scheduler's
    memos for the batch (rsi_core.serve_mode.batch_memo), which hold the Session of a request that
    keeps nothing (current), so it ends with the batch. So such a request leaves nothing in a
    context that outlives its batch: a warm worker's, whose warm-up made a Session first, or a pool
    thread's, which runs the next request's batch too."""
    with serve_mode.batch_memo():
        yield


@contextlib.contextmanager
def bound(session: Optional[Session]) -> Iterator[Session]:
    """Make ``session`` current for the block (``None`` keeps the current one)."""
    if session is None:
        yield current()
        return
    token = _BOUND.set(session)
    try:
        yield session
    finally:
        _BOUND.reset(token)


def material_sm() -> Optional[int]:
    """The SM of the material this call processes (a cubin's ELF header, a JSONL header's schema), or
    None."""
    return _MATERIAL_SM.get()


def set_material_sm(sm: Optional[int]) -> None:
    """Set this call's material SM; None clears it, so SM-less material never keeps the previous file's
    arch."""
    _MATERIAL_SM.set(sm)


@contextlib.contextmanager
def material(sm: Optional[int]) -> Iterator[Optional[int]]:
    """Process material of SM ``sm`` for the block, then restore the caller's SM whatever ran inside."""
    token = _MATERIAL_SM.set(sm)
    try:
        yield sm
    finally:
        _MATERIAL_SM.reset(token)


# What one in-process call produced: a caller in another unit runs a workflow verb in-process and
# needs its result (report, scheduler tier, line-map outcome, gate verdict, refusal and kind).
# Each verb runs inside operation() with an explicit result instead of capturing fds 1 and 2.

_OPERATION_PID = contextvars.ContextVar("kerneltools.sassedit.operation_pid", default=None)

_DIAGNOSTICS = contextvars.ContextVar("kerneltools.sassedit.diagnostics", default=None)

_RECORD: "contextvars.ContextVar[Optional[object]]" = contextvars.ContextVar(
    "kerneltools.sassedit.result", default=None)


_STDOUT_TO_STDERR = contextvars.ContextVar("kerneltools.sassedit.stdout_to_stderr", default=False)
_EMISSION_OBSERVERS = contextvars.ContextVar("kerneltools.sassedit.emission_observers", default=())
_NOTE_OBSERVERS = contextvars.ContextVar("kerneltools.sassedit.note_observers", default=())


@contextlib.contextmanager
def stdout_to_stderr():
    token = _STDOUT_TO_STDERR.set(True)
    try:
        yield
    finally:
        _STDOUT_TO_STDERR.reset(token)


@contextlib.contextmanager
def _emission_activity():
    said = []
    token = _EMISSION_OBSERVERS.set(_EMISSION_OBSERVERS.get() + (said,))
    try:
        yield said
    finally:
        _EMISSION_OBSERVERS.reset(token)


def _emission_happened():
    for observer in _EMISSION_OBSERVERS.get():
        observer.append(True)


@contextlib.contextmanager
def _note_activity():
    """A list that gains an entry for each fact, report or refusal the current call records inside."""
    noted = []
    token = _NOTE_OBSERVERS.set(_NOTE_OBSERVERS.get() + (noted,))
    try:
        yield noted
    finally:
        _NOTE_OBSERVERS.reset(token)


def _noted():
    for observer in _NOTE_OBSERVERS.get():
        observer.append(True)


def emit(*values, sep=" ", end="\n", file=None, flush=False) -> None:
    """Emit narration to the current operation's result, or to the caller's stream; other writes keep
    their streams."""
    import builtins
    import sys
    if file is not None and file is not sys.stdout and file is not sys.stderr:
        builtins.print(*values, sep=sep, end=end, file=file, flush=flush)
        return
    sep = " " if sep is None else sep
    end = "\n" if end is None else end
    if not isinstance(sep, str) or not isinstance(end, str):
        raise TypeError("sep and end must be strings or None")
    text = sep.join(str(value) for value in values) + end
    if text:
        _emission_happened()
    stream = "stderr" if file is sys.stderr or _STDOUT_TO_STDERR.get() else "stdout"
    result = _RECORD.get() if _OPERATION_PID.get() == os.getpid() else None
    if result is None:
        builtins.print(text, end="", file=sys.stderr if stream == "stderr" else sys.stdout, flush=flush)
    else:
        result.write(stream, text, flush=flush)


def refuse(message: str, *, rc: int = 1, kind=None, file=None) -> int:
    """Publish the refusal as data and narration at its owning boundary."""
    exc = ValueError(message)
    if kind is not None:
        exc.kind = kind
    note_error(exc)
    emit(message, file=file)
    return rc


@contextlib.contextmanager
def _diagnostic_context():
    with contextlib.ExitStack() as scopes:
        token = _DIAGNOSTICS.set((scopes, set()))
        try:
            yield
        finally:
            _DIAGNOSTICS.reset(token)


@contextlib.contextmanager
def operation(result):
    """Bind the explicit result and lazily entered diagnostic scopes."""
    with _diagnostic_context():
        token = _RECORD.set(result)
        pid_token = _OPERATION_PID.set(os.getpid())
        try:
            yield result
        finally:
            _OPERATION_PID.reset(pid_token)
            _RECORD.reset(token)
            result.log = result._out.getvalue()
            result.stdout = result._streams["stdout"].getvalue()
            result.stderr = result._streams["stderr"].getvalue()


def _route_scheduler_diagnostics(stall):
    """Route the warnings of the scheduler in ``stall`` (already on sys.path, sched.stall_on_path) to
    the current operation."""
    context = _DIAGNOSTICS.get()
    if context is None:
        return
    scopes, entered = context
    if stall in entered:
        return
    import sys
    import sass_sched   # not sched._sass_sched(), whose stall_on_path call would bring us back here
    scopes.enter_context(sass_sched.diagnostic_scope(lambda message: emit(message, file=sys.stderr)))
    entered.add(stall)


def note(key: str, value) -> None:
    """Record a named result of the current call (no-op outside an operation)."""
    rec = _RECORD.get()
    if rec is not None:
        rec.facts[key] = value
        _noted()


def note_drop(key: str):
    """Forget a named result of the current call and return it (None
    outside an operation): a refusal a later attempt of the same call
    overcame, or a fact moved under another name."""
    rec = _RECORD.get()
    if rec is not None:
        _noted()
        return rec.facts.pop(key, None)
    return None


def note_append(key: str, value) -> None:
    """Append to a list-valued result of the current call."""
    rec = _RECORD.get()
    if rec is not None:
        rec.facts.setdefault(key, []).append(value)
        _noted()


def note_json(obj) -> None:
    """Record a JSON report the current call emits."""
    rec = _RECORD.get()
    if rec is not None:
        rec.reports.append(obj)
        _noted()


def note_error(exc: BaseException) -> None:
    """Record the refusal the current call exits with. Its kind is the
    ``kind`` attribute the raise site set (common.refusal), never a guess
    from the words."""
    rec = _RECORD.get()
    if rec is not None and rec.error is None:
        rec.error = str(exc)
        rec.error_kind = getattr(exc, "kind", None)
        _noted()


from kerneltools.operator_lines import (OPERATOR_PREFIX, operator_stream_of, without_operator_lines)


# the grant (sass_sched.Grant) of ``run(argv, unsafe_measured=<grant>)``: the one door to a lowering
# (hardware, nvidia_mimicry+rows); its label travels in the record, and every caller without one is
# refused
_UNSAFE_GRANT: "contextvars.ContextVar[Optional[object]]" = contextvars.ContextVar(
    "kernelbox_sassedit_unsafe_grant", default=None)


def unsafe_grant():
    """The active grant, or None."""
    g = _UNSAFE_GRANT.get()
    return g if g is not None and _RECORD.get() is not None else None


def unsafe_ok() -> bool:
    return unsafe_grant() is not None


@contextlib.contextmanager
def allow_unsafe(grant) -> Iterator[None]:
    token = _UNSAFE_GRANT.set(grant)
    try:
        yield
    finally:
        _UNSAFE_GRANT.reset(token)


_RELAXED: "contextvars.ContextVar[tuple]" = contextvars.ContextVar(
    "kernelbox_sassedit_relaxed", default=())


@contextlib.contextmanager
def relaxed(reason: str) -> Iterator[None]:
    """A check is relaxed for the calls inside (--allow-hazard's LDGSTS rule, --force): the one flag
    every relaxing context sets, and nothing written inside is recorded verified."""
    token = _RELAXED.set(_RELAXED.get() + (str(reason),))
    try:
        yield
    finally:
        _RELAXED.reset(token)


def relaxations() -> tuple:
    """The checks relaxed in this context, outermost first."""
    return _RELAXED.get()


# entries a per-content memo keeps: a resident serve runs verbs on every cubin it builds
MEMO_MAX = 64


def memo_put(cache: dict, key, value, cap: int = MEMO_MAX, on_evict=None):
    """``cache[key] = value``, dropping the oldest entries beyond ``cap`` and calling ``on_evict(key)``
    for each. A memo is pure: a dropped entry is recomputed. Returns ``value``."""
    cache[key] = value
    while len(cache) > cap:
        try:
            old = next(iter(cache))
            cache.pop(old)
        except (StopIteration, RuntimeError, KeyError):  # another thread got there
            break
        if on_evict is not None:
            on_evict(old)
    return value
