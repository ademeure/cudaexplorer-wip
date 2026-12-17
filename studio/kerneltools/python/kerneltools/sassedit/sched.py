"""The package's one bridge to the scheduler of record, sass_sched: the workflow's pending-row fill and
sass_reschedule's whole-kernel plans. Where its checkout or bundle does not resolve, nothing ships."""
from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import json
import os
import re
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Optional

from kerneltools.sassedit import cubin as _cubin
from kerneltools.sassedit import session as _session
from kerneltools.sassedit import common as _common
from kerneltools.sassedit import fd_window as _fd_window
from kerneltools.sassedit import suspension as _suspension
# The scheduling presets' names and their resolution live in _sched_modes.py. Callers and tests reach them
# as this module's, as before the split, so the ones this file does not use itself are imported too.
from kerneltools.sassedit._sched_modes import (  # noqa: F401  (re-exported)
    BELOW_CONTRACT_MODES,
    DEFAULT_SCHED_MODE,
    ENGINE_MODES,
    HARDWARE_MODE,
    REFERENCE_WAIT_MODES,
    SCHED_MODES,
    SchedChoice,
    UNSAFE_MODE,
    VERIFIED_MODE,
    _UNSAFE_ENGINE,
    canonical_mode,
    edit_report,
    parse_mode,
    pinned_choice,
    preset_line,
    resolve_mode,
)

from rsi_core import ctrl as _ctrl
from rsi_core import idwalk as _idwalk
from rsi_core import sched_presets as _presets
from rsi_core import speculate as _speculate


_ENGINE = "sass_sched.Scheduler.verify"
_ENGINE_PLAN = "sass_sched.Scheduler"


_REUSE_MASK = _ctrl.field_mask("reuse", hi=True)

# A reschedule can publish the hardware scheduler's whole kernel, but no other lowering.
RESCHEDULE_MODES = ("nvidia_mimicry", "conservative", "conservative_edits", "exact", "hardware")


def lowering_refusal(sched_: "_presets.Sched", sm) -> Optional[str]:
    """Why one edit on SM ``sm`` cannot run ``sched_``'s lowering, or None (no lowering included). The
    edit's label names every read it puts below NVIDIA's contract, so hardware needs NVIDIA's position
    census on the arch, as an inline block does, and the measured rows need a row for the arch; an
    arch without them refuses rather than run another preset."""
    if not sched_.lowerings:
        return None
    arch = _sched_arch_for_sm(sm)
    head = f"{sched_.spelling} cannot run on {arch or 'SM %s' % sm} for one edit"
    tail = ("; nothing written. Name nvidia_mimicry for NVIDIA's own spacing, which needs no "
            "below_contract label")
    if arch is None or not stall_on_path():
        return head + ": the scheduler of record does not resolve here" + tail
    try:
        if "law" in sched_.lowerings:
            served = list(_sass_sched().census_arches())
            if arch not in served:
                return (head + ": its label must name every read it puts below NVIDIA's contract, "
                        f"and only {', '.join(served) or 'no arch'} has NVIDIA's position census "
                        "to find them (sass-isa timing/contract_positions.json)" + tail)
        if "rows" in sched_.lowerings:
            have = sorted({r["arch"] for r in _sass_sched().load_unsafe_rows()})
            if arch not in have:
                return (head + f": no measured row names it (unsafe_rows.json covers "
                        f"{', '.join(have) or 'no arch'}), so it would lower nothing" + tail)
    except Exception as e:      # fail closed: no list, no lowering
        return head + f": which arches it covers cannot be read ({type(e).__name__}: {e})" + tail
    return None


# fill_partial mutates the cached Scheduler's floors, and MCP worker threads reach this bridge
_ENGINE_LOCK = threading.RLock()


# KBOX_SCHED_SPECULATE: forks a call needed only later beside other work (rsi_core.speculate). Unset, only
# a kernel of SPEC_MIN_ROWS rows or more forks (ACCEPT_BESIDE_MIN_ROWS for the accept rule's two fills):
# a fork of a resident engine costs ~0.05 s and its
# copy-on-write faults slow the parent's next calls, so a 351-row ktime shard's apply took 1.0 s with its
# four forks and 0.44 s without, while the 8,392-row Llama shard's took 49 s with them and 100 s without.
# "0": never; any other value: always. A serve that says its ops may not fork now (rsi_core.speculate.allowed,
# fair forks) overrides both.
_SPEC_MIN_FREE = None  # None: speculate.room_needed()
_SPEC_STALL_S = _speculate.STALL_S
SPEC_MIN_ROWS = 2000
#: The accept rule's seamed fill and the reference attempt fork beside the additive attempt from this
#: many rows, though the kernel is under SPEC_MIN_ROWS. An inline SASS patch asks for both whenever the
#: additive attempt fails, and each is a whole fill of the kernel: about 1.2 s apiece on a 728-row
#: sm_103a kernel. There, with the mode diff's partner fill forked from the same size, a warm patch took
#: about 4.0 s with all three in process and 3.4 to 3.6 s forked; the mode diff's share was about
#: 0.25 s (docs/perf/EDIT_LOOP.md, "Forked fills"). The other speculations keep SPEC_MIN_ROWS.
ACCEPT_BESIDE_MIN_ROWS = 600
#: how far from a patched row the accept rule's first fill may still touch a compiler row's control word
ACCEPT_SEAM_ROWS = 8


def _spec_enabled(rows: int | None = None, min_rows: int | None = None) -> bool:
    """Whether a call may fork now: ``rows`` (the kernel's) at least ``min_rows`` (SPEC_MIN_ROWS by
    default), unless KBOX_SCHED_SPECULATE says otherwise, and the fair-forks words allow it."""
    knob = os.environ.get("KBOX_SCHED_SPECULATE")
    least = SPEC_MIN_ROWS if min_rows is None else min_rows
    if knob == "0" or (knob is None and rows is not None and rows < least):
        return False
    # the fair-forks words last: a serve's check opens the CPU pressure file, which took up to a second
    # on a busy host, and a small kernel's answer is no without it
    return _speculate.allowed()


def _fork_locks() -> list:
    """The locks a forked fill or gate may take: this module's engine lock, the verifier identity's,
    and the scheduler's own (sass_sched.fork_locks: its posture, timing and row-reading locks). A
    scheduler not loaded yet holds no lock anyone could hold."""
    from kerneltools.sassedit import identity as _identity
    ss = sys.modules.get("sass_sched")
    return [_ENGINE_LOCK, _identity._LOCK] + (list(ss.fork_locks()) if ss is not None else [])


def _Speculation(fn, rows: int | None = None, keep_fds=(), min_rows: int | None = None):
    """``rsi_core.speculate.Speculation(fn)``, forked only while this thread can hold every lock a
    fill may take (_fork_locks), never waiting for one. A lock another thread held at the fork would
    stay held in the child, which then stalls _SPEC_STALL_S before the call runs here (the mode
    diff's engine warm-up holds the posture lock on its own thread)."""
    enabled = _spec_enabled(rows, min_rows)
    with contextlib.ExitStack() as held:
        for lock in _fork_locks() if enabled else ():
            if not lock.acquire(blocking=False):
                enabled = False
                break
            held.callback(lock.release)
        return _speculate.Speculation(fn, enabled=enabled, min_free=_SPEC_MIN_FREE,
                                      stall_s=_SPEC_STALL_S, keep_fds=keep_fds)


# Fills planned ahead (plan._assemble_workspace_rows): a forked child plans a later kernel of the apply
# beside the parent's kernels before it and sends each fill_ladder answer back by its exact call
# (_fill_key) the moment it has it. The parent still plans every kernel in order and takes an answer only
# for the very same call, so the session record, the narration and every refusal stay the serial ones. A
# fill is about 80 % of a megakernel kernel's plan (8 of 12 s in a py-spy of the serve). The read-only
# steps after the fill go the same way (ahead_call): the waiver's verdict on a failed tier and the
# final gates' passes, about 4 to 7 s of the next kernel's plan.
_AHEAD: "contextvars.ContextVar[object | None]" = contextvars.ContextVar(
    "kbox_fills_ahead", default=None)
# the later kernels' children to start at this kernel's first fill, once its engine is loaded
_START: "contextvars.ContextVar[object | None]" = contextvars.ContextVar(
    "kbox_fills_ahead_start", default=None)
#: how many later kernels plan ahead at once, each in its own fork of this process: one keeps the
#: kernels overlapped, since a child takes about as long as the kernel it overlaps, and leaves the
#: memory admission room for the ladder's own speculation
AHEAD_MAX = 1
# a fill's capture or debug file would get the child's lines too
_AHEAD_OFF_KNOBS = ("KBOX_SCHED_CAPTURE", "KBOX_SCHED_DEBUG")


class FillAheadDiffers(BaseException):
    """SASS_SCHED_SHARE_CHECK=1 found an answer kept ahead (a fill's or a step's) that a fresh call does
    not give: the key misses something the call reads. A BaseException, so no fail-closed
    ``except Exception`` on the way up turns it into a quiet refusal."""


#: the packages whose classes a fill record may hold, besides the flat modules beside sass_sched
_FILL_RECORD_PACKAGES = ("sass_sched", "kerneltools", "rsi_core")


def _fill_record_module(module: str):
    """The module a fill record's class may come from, else None. A module of _FILL_RECORD_PACKAGES
    counts only when this process has loaded it, and is never imported here: kerneltools.sassedit.__main__
    and kerneltools.compose.fuzz.__main__ run a command line as they import. A flat module whose file is in
    the folder that holds the sass_sched package (sass-isa tools/stall, where sched_constraints and
    barrier_rules live) is imported when this process has not loaded it yet, since a fills-ahead child may
    have imported it after the fork, unless it is a command-line script (_command_script). A test module
    this process already loaded is admitted too, for a test's fake answers. A ``__main__`` module never
    counts, and an import that raises anything, SystemExit included, admits nothing."""
    import importlib
    import importlib.util
    parts = module.split(".")
    if not all(p.isidentifier() for p in parts) or parts[-1] == "__main__":
        return None
    if parts[0] in _FILL_RECORD_PACKAGES:
        return sys.modules.get(module)
    if len(parts) > 1:
        return None
    if module.startswith("test_"):
        return sys.modules.get(module)
    try:
        home = importlib.util.find_spec("sass_sched")
        spec = importlib.util.find_spec(module)
        if home is None or spec is None or not home.origin or not spec.origin:
            return None
        beside = os.path.join(os.path.dirname(os.path.dirname(home.origin)), module + ".py")
        if not (os.path.isfile(beside) and os.path.isfile(spec.origin)
                and os.path.samefile(beside, spec.origin)):
            return None             # the name finds another file first: never imported
        if module in sys.modules:
            return sys.modules[module]
        if _command_script(beside):
            return None
    except (ImportError, ValueError, OSError):
        return None
    try:
        return importlib.import_module(module)
    except KeyboardInterrupt:
        raise
    except BaseException:  # noqa: BLE001 - one that does not import, or exits as it does, admits nothing
        return None


def _command_script(path: str) -> bool:
    """Whether the module at ``path`` is a command-line script, one with a top-level ``if __name__ ==
    "__main__":`` block. Every such script in tools/stall keeps its command under that block, so importing
    one would run none, but the reader still never imports one: a fills-ahead answer that names a class of
    one this process has not loaded is computed here instead (_read_kept)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return any(line.startswith("if __name__") for line in f)


_FILL_CALLABLE_CLASSES = frozenset({
    ("analyze_deps", "RegSet"),
    ("analyze_deps", "BankReads"),
    ("analyze_deps", "Units"),
    ("analyze_deps", "FrozenMetas"),
})


def _unpickle_internal(blob: bytes):
    """Unpickle an in-memory or fork-pipe fill record through ``plain_pickle.Unpickler``: it makes
    plain data and the classes a fill answer holds (_fill_record_module's), never an exception and never
    a function. A class is admitted only under its own module and name, so a class another module
    defined and an admitted module merely imports is refused."""
    import io
    import pickle
    from rsi_core import plain_pickle

    class _FillUnpickler(plain_pickle.Unpickler):
        def find_class(self, module, name):
            cls = self.table.get((module, name))
            if isinstance(cls, type):
                return self.admit(cls)
            mod = _fill_record_module(module) if "." not in name else None
            cls = vars(mod).get(name) if mod is not None else None
            if (isinstance(cls, type) and (cls.__module__, cls.__qualname__) == (module, name)
                    and not issubclass(cls, BaseException)):
                return self.admit(cls, called=(module, name) in _FILL_CALLABLE_CLASSES)
            raise pickle.UnpicklingError(
                f"the pickle names {module}.{name}, which its reader does not admit"
            )

    return _FillUnpickler(io.BytesIO(blob), plain_pickle.class_table()).load()


def _same_answer(kept: bytes, fresh) -> bool:
    """Whether ``fresh`` is the answer pickled in ``kept``: the same values, whatever objects each shares.
    A hazard read back from a kept pristine fact holds its own copy of a string that a fresh one shares
    with its neighbours, so the bytes can differ while every value is equal; both are then compared
    pickled without a memo. A cycle cannot be pickled that way and counts as a difference."""
    import io
    import pickle
    if pickle.dumps(fresh, protocol=pickle.HIGHEST_PROTOCOL) == kept:
        return True

    def flat(v):
        buf = io.BytesIO()
        p = pickle.Pickler(buf, protocol=pickle.HIGHEST_PROTOCOL)
        p.fast = True  # no memo: a shared object is written out at each place it appears
        p.dump(v)
        return buf.getvalue()
    try:
        return flat(_unpickle_internal(kept)) == flat(fresh)
    except (ValueError, RecursionError, pickle.PicklingError, pickle.UnpicklingError):
        return False


class _Unkeyed(Exception):
    """A fill argument that is not plain data."""


# the exact scalar types by id: a test by id runs no code of the class of whatever a caller passed
# (a set of the types would hash that class, and a tuple of them would compare it)
_PLAIN_IDS = frozenset(map(id, (type(None), bool, int, float, str, bytes)))


def _plain(v):
    """``v`` as plain data in one order, so equal arguments give equal keys. The first two tests
    are a fast path for the exact types nearly every argument has, and what follows them is the
    whole rule."""
    tv = type(v)
    if id(tv) in _PLAIN_IDS:
        return v
    if tv is list or tv is tuple:
        if all(id(type(x)) in _PLAIN_IDS for x in v):
            return (tv.__name__,) + tuple(v)
        return (tv.__name__,) + tuple(_plain(x) for x in v)
    if isinstance(v, (bool, int, float, str, bytes)):
        return v
    if isinstance(v, (list, tuple)):
        return (tv.__name__,) + tuple(_plain(x) for x in v)
    if isinstance(v, (set, frozenset)):
        return ("set",) + tuple(sorted(_plain(x) for x in v))
    if isinstance(v, dict):
        return ("dict",) + tuple(sorted((_plain(k), _plain(x)) for k, x in v.items()))
    raise _Unkeyed(tv.__name__)


def _fill_key(engine, args, kw, sink) -> str | None:
    """The exact fill_ladder call: the engine object (a fork child holds its parent's at the same
    address), what the fill reads beyond its arguments (the environment, the jump-table landings and
    traps of sass_sched.cfg.context_key, the LDGSTS switch, the repair walk budget in force and whether
    the fill's optional attempts have spent theirs: sass_sched.repair_walk_state) and every argument
    but ``speculate``; None when a part is not plain data. So an answer from a forked child or from the
    kept fills stands only for a call the serial run would answer the same way. ``speculate`` only says
    whether a tier's unpruned retry forks beside its pruned fill, which never changes the words, so a
    fills-ahead child and its parent that saw different fork words (fair forks) still share one key."""
    import hashlib
    import pickle
    try:
        if not stall_on_path():
            return None
        from sass_sched import cfg as _scfg, repair_walk_state
        ctx, budget = _scfg.context_key(), repair_walk_state()
    except Exception:  # noqa: BLE001 - no key, so nothing is kept
        return None
    try:
        parts = (id(engine), type(engine).__module__, type(engine).__qualname__,
                 getattr(engine, "arch", None), getattr(engine, "mode", None),
                 sorted(os.environ.items()), _plain(ctx), bool(_ALLOW_UNFILLED.get()),
                 _plain(budget), sink is None, _plain(list(args)),
                 _plain({k: v for k, v in kw.items() if k != "speculate"}))
        return hashlib.sha256(pickle.dumps(parts, protocol=4)).hexdigest()
    except (_Unkeyed, TypeError, ValueError, RuntimeError, pickle.PicklingError):
        return None


def _call_key(kind: str, parts) -> str | None:
    """The exact call of a read-only step ahead_call shares: what a fill reads beyond its arguments
    (_fill_key's environment, sass_sched.cfg context and LDGSTS switch), the step's kind and ``parts``,
    every input the step reads; None when a part is not plain data."""
    import hashlib
    import pickle
    try:
        if not stall_on_path():
            return None
        from sass_sched import cfg as _scfg
        ctx = _scfg.context_key()
    except Exception:  # noqa: BLE001 - no key, so nothing is kept
        return None
    try:
        whole = (kind, sorted(os.environ.items()), _plain(ctx), bool(_ALLOW_UNFILLED.get()), _plain(parts))
        return hashlib.sha256(pickle.dumps(whole, protocol=4)).hexdigest()
    except (_Unkeyed, TypeError, ValueError, RuntimeError, pickle.PicklingError):
        return None


def share_identity() -> str | None:
    """The verifier identity a shared step reads beyond its arguments, as JSON; None when it cannot be
    named or this process's code is stale (nothing is shared then)."""
    from kerneltools.sassedit import identity as _identity
    ident = verifier_identity()
    if ident is None or _identity._stale_process() is not None:
        return None
    got = json.dumps(ident, sort_keys=True, default=str)
    seen = _BLOCK_IDENTITY.get()
    if seen is not None and not seen:
        seen.append(got)
    return got


#: the first verifier identity read inside the outermost block of this module's share_scope, one per
#: kernel (share_identity), which the block's floor memo keys on. KernelScope's sass_sched.share_scope
#: around a whole patch sets none, so each kernel's block inside it reads its own. It is the identity a
#: fill forked inside the block was forked under, so neither the forked children nor the parent ask it
#: again (each ask took 31 to 70 ms on the build box). The block closes the list when it ends, so a
#: context copied inside it (a thread's) asks afresh after that. The identity holds for the block, as
#: share_scope's contract has it: telling a stale process on every reuse would cost about 6 ms each
#: (identity._stale_process, measured).
_BLOCK_IDENTITY: "contextvars.ContextVar[list | None]" = contextvars.ContextVar(
    "kbox_block_identity", default=None)
_CLOSED = object()


def _block_identity() -> str | None:
    seen = _BLOCK_IDENTITY.get()
    return seen[0] if seen and seen[0] is not _CLOSED else share_identity()


# Whether a block printed, told on fds 1 and 2 of any kind (fd_window): a fill is kept only when it did not.
_written, _printed = _fd_window.written, _fd_window.printed


class _FillRecorder:
    """The child's side: each fill answer that narrated and printed nothing, pickled as it returned and
    appended to the channel the parent reads (a length, then the pickled key and answer)."""

    def __init__(self, chan: int):
        self.owner = os.getpid()
        self.chan = chan
        self.unshared = False

    def _quiet(self, key, run):
        """``run()``, and whether its answer may be sent: it narrated, printed and recorded nothing (each
        is the parent's to give, so the parent computes such a step) and took no fallback (not_shared)."""
        outer, self.unshared = self.unshared, False
        try:
            with _printed() as printed, _session._emission_activity() as said, \
                    _session._note_activity() as noted:
                got = run()
            ok = (key is not None and not said and not noted and not self.unshared
                  and printed == [False])
        finally:
            self.unshared = outer or self.unshared
        return got, ok

    def fill(self, engine, args, kw, sink):
        key = _fill_key(engine, args, kw, sink)
        rec = None if sink is None else []
        got, ok = self._quiet(key, lambda: engine.fill_ladder(*args, failed_results=rec, **kw))
        if ok and not _raised((got, rec)):
            self._send(key, (got, rec))
        if sink is not None:
            sink.extend(rec)
        return got

    def call(self, key, compute):
        """``compute()``, a read-only step (ahead_call), sent like a fill answer when it was quiet; a
        raise is never sent."""
        got, ok = self._quiet(key, compute)
        if ok:
            self._send(key, got)
        return got

    def _send(self, key, answer) -> None:
        import pickle
        try:
            blob = pickle.dumps((key, pickle.dumps(answer, protocol=pickle.HIGHEST_PROTOCOL)),
                                protocol=pickle.HIGHEST_PROTOCOL)
            view = memoryview(len(blob).to_bytes(8, "little") + blob)
            while view:
                view = view[os.write(self.chan, view):]
        except Exception:  # noqa: BLE001 - not sent
            pass


_UNREAD = object()


def _read_kept(kept: bytes | None):
    """The answer a fills-ahead child pickled in ``kept``, else _UNREAD: when the child sent none, or its
    answer names a class this process does not admit (the child may have loaded a module after the fork
    that this process has not, and _fill_record_module imports none of _FILL_RECORD_PACKAGES), so the caller
    computes the answer itself, as the serial run does."""
    import pickle
    if kept is None:
        return _UNREAD
    try:
        return _unpickle_internal(kept)
    except pickle.UnpicklingError:
        return _UNREAD


class _FillsAhead:
    """The parent's side: the answers the child has sent so far. A call it does not hold yet waits while
    the child still runs and moves, then runs here."""

    def __init__(self, spec, chan):
        self.owner = os.getpid()
        self.spec, self.chan = spec, chan
        self.table: dict = {}
        self.off = 0

    def _read(self) -> None:
        import pickle
        if self.chan is None:
            return
        while True:
            head = os.pread(self.chan.fileno(), 8, self.off)
            if len(head) < 8:
                return
            n = int.from_bytes(head, "little")
            body = os.pread(self.chan.fileno(), n, self.off + 8)
            if len(body) < n:
                return                      # the rest of it is still being written
            key, kept = _unpickle_internal(body)
            self.table[key] = kept
            self.off += 8 + n

    def _kept(self, key):
        """The child's answer to ``key``, waiting for it while the child runs and moves; None when the
        child ended, stalled or was never started without sending it."""
        self._read()
        spec = self.spec
        last, idle = None, time.monotonic()
        while key not in self.table and spec is not None and spec.pid is not None:
            try:
                done, _status = os.waitpid(spec.pid, os.WNOHANG)
            except ChildProcessError:
                done = spec.pid
            if done:
                self._read()
                self.cancel()
                break
            ticks = _speculate.cpu_ticks(spec.pid)
            now = time.monotonic()
            if ticks is None or ticks != last:
                last, idle = ticks, now
            elif now - idle > _SPEC_STALL_S:
                self.cancel()
                break
            time.sleep(0.01)
            self._read()
        return self.table.get(key)

    def fill(self, engine, args, kw, sink):
        key = _fill_key(engine, args, kw, sink)
        kept = self._kept(key) if key is not None else None
        answer = _read_kept(kept)
        if answer is _UNREAD:
            # what the child did not send, or sent unreadable here, this process may have kept
            # (_kept_fill), as with no child
            return _kept_fill(engine, args, kw, sink,
                              lambda s: engine.fill_ladder(*args, failed_results=s, **kw))
        got, rec = answer
        if os.environ.get("SASS_SCHED_SHARE_CHECK") == "1":
            fresh_rec = None if sink is None else []
            fresh = engine.fill_ladder(*args, failed_results=fresh_rec, **kw)
            if not _same_answer(kept, (fresh, fresh_rec)):
                raise FillAheadDiffers("a fill answer kept ahead differs from a fresh call's: its key "
                                       "misses something the fill reads")
        if sink is not None:
            sink.extend(rec)
        return got

    def call(self, key, compute):
        """The child's answer to the very same read-only step (ahead_call), else ``compute()`` here."""
        kept = self._kept(key) if key is not None else None
        got = _read_kept(kept)
        if got is _UNREAD:
            return compute()
        if os.environ.get("SASS_SCHED_SHARE_CHECK") == "1":
            fresh = compute()
            if not _same_answer(kept, fresh):
                raise FillAheadDiffers("a step's answer kept ahead differs from a fresh call's: its "
                                       "key misses something the step reads")
        return got

    def cancel(self) -> None:
        if self.spec is not None:
            self.spec.cancel()
            self.spec = None

    def close(self) -> None:
        self.cancel()
        if self.chan is not None:
            self.chan.close()
            self.chan = None


class _Starter:
    """Start the later kernels' children once, at this kernel's first fill."""

    def __init__(self, start):
        self.owner = os.getpid()
        self.start = start

    def fire(self) -> None:
        start, self.start = self.start, None
        if start is not None:
            start()


#: the LEPC spelling of the scheduler's texts (text._sched_texts): CUDA Explorer's decoder writes an LEPC's
#: literal as its displacement from the LEPC's own pc, and rsi_core.sass_text.absolute_targets leaves it
#: so. The engine follows the return of each system call it proves in that spelling (CFG.md "System calls")
SCHED_LEPC = "displacement"
#: the LEPC spelling of an nvdisasm listing's texts once rsi_core.sass_text.resolve_labels has made
#: its labels pcs (reschedule.rows_from_sass): nvdisasm writes an LEPC's literal as the pc it names
NVDISASM_LEPC = "absolute"


def _lepc_kw(engine, method: str = "fill_ladder", spelling: Optional[str] = None) -> dict:
    """``{"lepc": spelling}`` when the engine's ``method`` takes it (an older engine or a test's
    stand-in may not), else ``{}``. ``spelling`` defaults to SCHED_LEPC as it is when called."""
    if spelling is None:
        spelling = SCHED_LEPC
    return {"lepc": spelling} if _takes_kwarg(engine, "lepc", method) else {}


def _fire_starter() -> None:
    """Start the later kernels' children (fills_ahead) now, if this kernel has not yet."""
    starter = _START.get()
    if starter is not None and starter.owner == os.getpid():
        starter.fire()


def _fill_ladder(engine, *args, failed_results=None, **kw):
    """``engine.fill_ladder``, through the fills planned ahead for this kernel when there are any, else
    through the fills this process kept (``_kept_fill``). This kernel's first fill starts the later
    kernels' children, so each is cut from a process whose engine is loaded, and the memory admission
    counts it. The texts are the scheduler's, so the fill reads their LEPCs in SCHED_LEPC's spelling."""
    kw = {**_lepc_kw(engine), **kw}
    _fire_starter()
    box = _AHEAD.get()
    if box is None or box.owner != os.getpid():
        return _kept_fill(engine, args, kw, failed_results,
                          lambda sink: engine.fill_ladder(*args, failed_results=sink, **kw))
    return box.fill(engine, args, kw, failed_results)


# Fills kept for a later request of the same process: a sass_textedit check runs the apply it
# answers for as a trial, and the apply that follows on the same input made the very same fill calls
# again, about 80 s of an 84 s apply of the 9,860-row t003_b2_z3. A fill answer is kept, pickled, under
# its exact call (_fill_key) and the verifier identity, only when it narrated, noted and printed nothing
# and took no fallback of this process's own (not_shared), as a fill planned ahead is; it lives in RAM
# in the process that serves the kernel (rsi_core.serve_mode.resident_ram_memo). Only a fill that
# placed its rows is kept, and none of whose tiers raised (sass_sched's fill_ladder turns a raised
# MemoryError into a failure entry, which a retry must not replay). What is kept is at most
# _KEPT_FILLS_MAX answers and _KEPT_FILLS_BYTES pickled bytes per process, the least recently used
# dropped first, each the fill's result and the records it reported; the cap holds every fill of one
# apply, since an apply asks for them in the order its trial kept them. Nothing is written to disk,
# and nothing outlives the process: a KernelScope worker keeps them until it is reaped after 15 idle
# minutes (KSCOPE_WORKER_IDLE_REAP_S) or its kernel is deleted. SASS_SCHED_SHARE_CHECK=1 computes
# every kept answer again and raises FillAheadDiffers when it differs.
_KEPT_FILLS_MAX = 32
_KEPT_FILLS_BYTES = 256 << 20
_RAISED = "fill_partial raised:"
#: an optional attempt's failure entry when it stopped at the repair walk budget
#: (sass_sched.RepairBudgetExceeded.failure): no raise, but the spend is this process's to make
_SKIPPED = "repair_walk_budget:"
_UNSHARED: "contextvars.ContextVar[list | None]" = contextvars.ContextVar("kbox_kept_fill_unshared",
                                                                          default=None)


def _kept_fills_slot(engine, args, kw, sink, identity):
    """``(store, key)`` where this fill's answer is kept, or None when it may not be kept. ``identity()``
    is the verifier identity: share_identity, or the one answer a batch of forked fills shares
    (_FillBeside)."""
    from rsi_core import serve_mode
    from kerneltools.sassedit import sched_waiver as _waiver
    store = serve_mode.resident_ram_memo("sassedit.kept_fills")
    if store is None or any(os.environ.get(k) for k in _AHEAD_OFF_KNOBS):
        return None
    eng = _waiver._engine_key(engine)
    ident = identity() if eng is not None else None
    key = _fill_key(engine, args, kw, sink) if eng is not None and ident is not None else None
    if key is None:
        return None
    import hashlib
    return store, hashlib.sha256(json.dumps([key, ident, eng], default=str).encode()).hexdigest()


def _kept_fill(engine, args, kw, sink, compute):
    """``compute(sink)``, or the answer this process kept for the very same fill call. The records
    reach ``sink`` only when ``compute`` returns, so a fill that raises leaves none, kept or not."""
    slot = _kept_fills_slot(engine, args, kw, sink, share_identity)
    kept = None if slot is None else _kept_get(*slot)
    if kept is not None:
        return _replay_fill(kept, sink, compute)
    rec = None if sink is None else []
    got, quiet = _quiet_call(lambda: compute(rec)) if slot is not None else (compute(rec), False)
    if quiet:
        _keep_fill(*slot, (got, rec))
    if sink is not None:
        sink.extend(rec)
    return got


def _kept_get(store, key):
    """The answer kept under ``key``, made the most recently used, or None."""
    kept = store.pop(key, None)
    if kept is not None:
        store[key] = kept
    return kept


def _placed(answer) -> bool:
    """Whether a fill_ladder answer ``((result, tier, failures), records)`` placed its rows with no
    tier raising on the way."""
    return not _raised(answer) and bool(getattr(answer[0][0], "ok", False))


def _raised(answer) -> bool:
    """Whether a fill_ladder answer ``((result, tier, failures), records)`` is not plainly one, or one of
    its tiers raised or stopped at the walk budget: fill_ladder turns a raise (a MemoryError included)
    into a failure entry, and a raise may be one process's alone; a stop spends the fill's optional
    budget, which only the process that runs the attempt does."""
    got = answer[0]
    if not (isinstance(got, tuple) and len(got) == 3):
        return True
    return any(str(m).startswith((_RAISED, _SKIPPED)) for _, ms in (got[2] or ()) for m in ms)


def _keep_fill(store, key, answer) -> None:
    import pickle
    if not _placed(answer):
        return
    try:
        blob = pickle.dumps(answer, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:  # noqa: BLE001 - not kept
        return
    if len(blob) > _KEPT_FILLS_BYTES:
        return
    store.pop(key, None)
    store[key] = blob
    while len(store) > _KEPT_FILLS_MAX or sum(map(len, store.values())) > _KEPT_FILLS_BYTES:
        store.pop(next(iter(store)))


def _replay_fill(kept: bytes, sink, compute):
    got, rec = _unpickle_internal(kept)
    if os.environ.get("SASS_SCHED_SHARE_CHECK") == "1":
        fresh_rec = None if sink is None else []
        if not _same_answer(kept, (compute(fresh_rec), fresh_rec)):
            raise FillAheadDiffers("a kept fill answer differs from a fresh call's: its key misses "
                                   "something the fill reads")
    if sink is not None:
        sink.extend(rec)
    return got


class _FillBeside:
    """A fill_ladder call that the serial order makes only after an earlier fill, forked beside that
    fill (rsi_core.speculate) so its answer is ready when it is asked for (the accept rule's
    seamed fill and the reference attempt each took 25 to 60 s of a block's apply on a 10,600-row
    kernel, after the additive attempt's fill; the reference-free ladder goes the same way). The parent
    takes the child's answer only for the very same call (_beside_key) from a child that was quiet
    (_quiet_call), printed nothing and met no raise (_raised). Any other call or any doubt runs here
    through _fill_ladder, so only when the work happens changes: the answer, its records, the session
    record and the kept fills are the serial run's.

    ``identity()`` is the verifier identity the fill is forked and looked up under, one answer for every
    fill an attempt forks together (attempt). Nothing is taken or kept under it here: fill() names the
    identity afresh before it takes the child's or the kept answer, and keeps the child's only when that
    fresh one is this one, so a save landing after the fork is seen there as before."""

    def __init__(self, engine, args, kw, rows, identity, min_rows=None):
        self.engine, self.spec, self.slot, self.key, self.kept = engine, None, None, None, None
        box = _AHEAD.get()
        if box is not None and box.owner == os.getpid():
            return  # this kernel's fills are planned ahead (fills_ahead), or sent from here
        kw = {**_lepc_kw(engine), **kw}  # as _fill_ladder calls it, so the slot is the one it reads
        self.key = _beside_key(engine, args, kw, identity)
        if self.key is None:
            return
        self.slot = _kept_fills_slot(engine, args, kw, [], identity)
        if self.slot is not None:
            # kept: held here, so an eviction before the call is asked for cannot lose it
            self.kept = _kept_get(self.slot[0], self.slot[1])
            if self.kept is not None:
                return
        self.spec = _Speculation(lambda: _quiet_call(lambda: self._run(args, kw)), rows, min_rows=min_rows)

    def _run(self, args, kw):
        """In the child: the fill, its records, and the floor answers it kept for the parent."""
        rec: list = []
        got = _fill_ladder(self.engine, *args, failed_results=rec, **kw)
        return got, rec, _sass_sched().floor_memo.taken()

    def fill(self, args, kw, sink: list):
        """``_fill_ladder(engine, *args, failed_results=sink, **kw)``, from the child when it ran this
        very call."""
        kw = {**_lepc_kw(self.engine), **kw}
        spec, self.spec = self.spec, None
        kept, self.kept = self.kept, None
        got = None
        try:
            same = (spec is not None or kept is not None) and \
                _beside_key(self.engine, args, kw, share_identity) == self.key
            if kept is not None and same:
                return _replay_fill(kept, sink, lambda s: self.engine.fill_ladder(*args, failed_results=s, **kw))
            if spec is not None and same:
                got = spec.answer()
        finally:
            if spec is not None:
                spec.cancel()  # reaps the child when the key check or the wait was interrupted
        if got is None or got[1] or got[2] or not got[0][1] or _raised(got[0][0]):
            return _fill_ladder(self.engine, *args, failed_results=sink, **kw)
        *answer, taken = got[0][0]
        _sass_sched().floor_memo.merge(taken)
        answer = tuple(answer)
        if self.slot is not None:
            _keep_fill(self.slot[0], self.slot[1], answer)
        if os.environ.get("SASS_SCHED_SHARE_CHECK") == "1":
            import pickle
            return _replay_fill(pickle.dumps(answer, protocol=pickle.HIGHEST_PROTOCOL), sink,
                                lambda s: self.engine.fill_ladder(*args, failed_results=s, **kw))
        sink.extend(answer[1])
        return answer[0]

    def cancel(self) -> None:
        self.kept = None
        if self.spec is not None:
            self.spec.cancel()
            self.spec = None


def _first_answer(identity):
    """``identity`` asked until it answers, then that answer for good. None (a stale process, or an
    identity that could not be read) is never kept: a fill forked under None would be taken by a later
    check that also read None, though the two were not the same state."""
    answer = []

    def first():
        if not answer:
            got = identity()
            if got is None:
                return None
            answer.append(got)
        return answer[0]
    return first


def _beside_key(engine, args, kw, identity):
    """What a fill forked beside must share with the call that takes its answer: the exact call
    (_fill_key), the verifier identity (``identity()``), the engine's posture, the predictor policy
    each of its calls runs under (sass_sched.posture), and whether it refuses reference-free fills
    (a held answer must not stand in for a ReferenceFreeError). None when one cannot be named, the
    identity included: a fill forked under an unreadable identity would be taken by a later check that
    also read None, though the two were not the same state (_first_answer)."""
    key = _fill_key(engine, args, kw, [])
    if key is None:
        return None
    try:
        ident = identity()
        if ident is None:
            return None
        return (key, ident, _plain(getattr(engine, "posture", None)),
                bool(getattr(engine, "reference_free", False)))
    except _Unkeyed:
        return None


def _quiet_call(run):
    """``(run(), quiet)``: quiet when it narrated, noted and printed nothing and took no fallback of this
    process's own (not_shared). A call inside another hands its fallback on to the outer one, as the
    session's emission and note observers do. Whether it printed is told on any fds 1 and 2 (_printed)."""
    flag: list = []
    outer = _UNSHARED.get()
    tok = _UNSHARED.set(flag)
    try:
        with _printed() as printed, _session._emission_activity() as said, _session._note_activity() as noted:
            got = run()
        quiet = not said and not noted and not flag and printed == [False]
    finally:
        _UNSHARED.reset(tok)
        if flag and outer is not None:
            outer.append(True)
    return got, quiet


def ahead_call(kind: str, parts, compute):
    """``compute()``, a read-only step after the fill whose answer depends only on ``parts`` and what a
    fill reads beyond its arguments (_call_key): in the child that plans a later kernel ahead it is sent
    to the parent, and the parent planning that kernel takes the very same call's answer instead of
    computing it. ``parts`` may be a function giving them, called only where a step can be shared, so a
    serial run builds no key. ``parts`` None shares nothing. A step that raises, narrates, records a
    fact or calls not_shared is never shared, so the parent meets every refusal and fallback itself."""
    box = _AHEAD.get()
    if box is None or box.owner != os.getpid():
        return compute()
    if callable(parts):
        parts = parts()
    if parts is None:
        return compute()
    return box.call(_call_key(kind, parts), compute)


def not_shared() -> None:
    """The step running now reached its answer on a fallback that may be this process's alone (a walk
    that raised, a verdict made of an exception): the child that plans ahead does not send it, so the
    parent computes that step itself. A no-op anywhere else."""
    box = _AHEAD.get()
    if isinstance(box, _FillRecorder) and box.owner == os.getpid():
        box.unshared = True
    flag = _UNSHARED.get()
    if flag is not None:
        flag.append(True)


def plan_ahead(plan, rows: int | None = None, ctx: contextvars.Context | None = None):
    """Run ``plan()``, a later kernel's plan, in a forked child that sends its fill answers back as it
    makes them, and return the handle the parent plans that kernel under (``fills_ahead``); None when the
    kernel does not speculate (_spec_enabled), a fill's capture or debug file is on, or no child started.
    The child plans in ``ctx`` (the context that kernel's serial plan starts in) when given, narrates into
    a copy of its record, so its narration never reaches a stream, and a refusal there ends it with the
    answers it sent before."""
    import tempfile
    if any(os.environ.get(k) for k in _AHEAD_OFF_KNOBS) or not _spec_enabled(rows):
        return None
    try:
        chan = tempfile.TemporaryFile()
    except OSError:
        return None

    def body():
        rec = _session._RECORD.get()
        copy = dataclasses.replace(rec) if dataclasses.is_dataclass(rec) else None
        tok = _AHEAD.set(_FillRecorder(chan.fileno()))
        try:
            with (_session.operation(copy) if copy is not None else contextlib.nullcontext()):
                plan()
        except Exception:  # noqa: BLE001 - the parent plans it again and meets the refusal itself
            pass
        finally:
            _AHEAD.reset(tok)
        return True

    def child():
        # the recorder and the record copy are set inside the kernel's own context
        return ctx.run(body) if ctx is not None else body()
    # no engine call is mid-way in another thread when the child is cut from this process
    with _ENGINE_LOCK:
        spec = _Speculation(child, rows, keep_fds=(chan.fileno(),))    # the answers go back through chan
    if spec.pid is None:
        chan.close()
        return None
    return _FillsAhead(spec, chan)


@contextlib.contextmanager
def fills_ahead(box, start=None):
    """Plan one kernel under the fills a child planned ahead for it (``plan_ahead``; None: none), and
    start the later kernels' children with ``start()`` at its first fill."""
    atok = _AHEAD.set(box) if box is not None else None
    stok = _START.set(_Starter(start)) if start is not None else None
    try:
        yield
    finally:
        if stok is not None:
            _START.reset(stok)
        if atok is not None:
            _AHEAD.reset(atok)
            box.close()


# engines are shared by every caller in the process (sass_sched.load), so --allow-hazard's switch is a
# context variable the engine reads
_ALLOW_UNFILLED: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "kbox_allow_unfilled_ldgsts", default=False)


class _LdgstsSwitch:
    def __bool__(self) -> bool:
        return bool(_ALLOW_UNFILLED.get())

    def __repr__(self) -> str:
        return "allow_unfilled_ldgsts(%s)" % bool(self)


@contextlib.contextmanager
def allow_unfilled_ldgsts(on: bool = True):
    """Engine calls inside skip the LDGSTS fill rule; nothing built inside is recorded verified."""
    tok = _ALLOW_UNFILLED.set(bool(on))
    try:
        with (_session.relaxed("allow_unfilled_ldgsts") if on else contextlib.nullcontext()):
            yield
    finally:
        _ALLOW_UNFILLED.reset(tok)


def _bundle_dir() -> str:
    from rsi_core import paths
    return paths.sched_data_dir()


def _set_override(*folders: str) -> Optional[str]:
    """The first set env name that picks sass-isa's tree, of the folder overrides ``folders`` and then
    the root's (rsi_core.paths.UNITS, canonical first, KBOX_SASS_ASSEMBLER_DIR among them), or None."""
    from rsi_core import paths
    return next((n for n in (*folders, *paths.UNITS["sass-isa"].env)
                 if (os.environ.get(n) or "").strip()), None)


def stall_dir(*, required: bool = False) -> Optional[str]:
    """sass-isa's tools/stall (rsi_core.paths.stall_dir), or None without a solver checkout. A set
    override that does not prove itself is refused (rsi_core.paths.Unresolved names it), and
    ``required`` refuses a missing checkout too, with a SystemExit that says where the walk looked."""
    from kerneltools.sassedit import identity as _identity
    _identity.note_import_env()
    try:
        from rsi_core import paths
    except ImportError:
        if required:
            raise
        return None
    try:
        return paths.stall_dir()
    except paths.Unresolved as exc:
        if _set_override("SASS_ISA_STALL", "SASS_ISA_TOOLS"):
            raise
        if required:
            raise SystemExit(f"could not find sass-isa tools/stall: {exc}") from None
        return None


# stall_on_path and tools_on_path are the only places kerneltools puts sass-isa on sys.path
# (catalogue 12.14), so what it imports from there comes from the folders rsi_core.paths resolves,
# the ones the verifier identity hashes. A folder already on sys.path keeps its place.
def _on_path(d: str) -> str:
    if d not in sys.path:
        sys.path.insert(0, d)
    return d


def stall_on_path(*, required: bool = False) -> Optional[str]:
    """stall_dir(required=...) on sys.path, with the scheduler's diagnostics routed to the current
    operation, or None without a solver checkout."""
    stall = stall_dir(required=required)
    if stall:
        _on_path(stall)
        _session._route_scheduler_diagnostics(stall)
    return stall


def tools_on_path() -> str:
    """sass-isa's tools/ (rsi_core.paths.tools_dir: SASS_ISA_TOOLS, else the sass-isa root's) on
    sys.path; rsi_core.paths.Unresolved without one."""
    from rsi_core import paths
    return _on_path(paths.tools_dir())


def _notice(reason: str) -> str:
    return ("verification unavailable — the scheduler-of-record did not "
            "run, so nothing ships (%s)" % reason)


def _reference_free_key() -> tuple:
    """A Scheduler reads SASS_SCHED_REFERENCE_FREE once, at construction, so its value keys the engine
    (sass_sched.loader.key) and the prewarm slot."""
    v = os.environ.get("SASS_SCHED_REFERENCE_FREE", "").strip()
    return () if v in ("", "0") else ("reference-free=" + v,)


def _sass_sched():
    """The sass_sched package of the solver checkout: the one door to tools/stall (catalogue 12.13)."""
    if not stall_on_path():
        raise _common.refusal("sched", "no solver checkout found: sass-isa's tools/stall, which holds "
                                       "sass_sched, did not resolve (set SASS_ISA_STALL or "
                                       "SASS_ISA_ROOT, or run inside the monorepo)")
    import sass_sched
    return sass_sched


def unsafe_grant(holder: str):
    """A sass_sched Grant naming ``holder``, the path that writes the below_contract label."""
    from kerneltools.sassedit import analyze as _analyze
    law = _analyze._timing_resolver()
    if law is None:
        raise _common.refusal("sched", "a lowering's grant reads the timing law, and no "
                                       "sass-isa timing/resolve.py was found")
    return _sass_sched().Grant(holder, law=law)


def is_grant(obj) -> bool:
    return isinstance(obj, _sass_sched().Grant)


def verifier_identity(arch: str | None = None, *, capture: bool = False) -> dict | None:
    """The default verifier's identity (kerneltools.sassedit.identity), or None."""
    from kerneltools.sassedit import identity as _identity
    return _identity.identity(arch, capture=capture)


def law_digest() -> str | None:
    """The timing law's digest (sass-isa timing/resolve.py), or None."""
    try:
        from kerneltools.sassedit import analyze as _analyze
        return _analyze._timing_resolver().law_digest()
    except Exception:
        return None


#: The kernel being filled had its jump tables dropped: landings_by_addr's ``landings.Dropped``, which
#: names why and the added control row it was, set over the kernel's scheduler calls
#: (jump_table_landings); a budget refusal reads it
_LANDINGS_DROPPED: "contextvars.ContextVar[object | None]" = contextvars.ContextVar(
    "kbox_landings_dropped", default=None)


@contextlib.contextmanager
def jump_table_landings(by_addr: dict | None, words: list[int]):
    """Scope the jump tables' proven landings ({BRX address: targets}) over one kernel's scheduler calls,
    filed under ``words``' texts. A sass_sched without that context resolves no BRX (fail closed)."""
    tok = _LANDINGS_DROPPED.set(by_addr if hasattr(by_addr, "added_row") else None)
    try:
        with jump_table_landings_for_texts(by_addr, _text._sched_texts(words)):
            yield
    finally:
        _LANDINGS_DROPPED.reset(tok)


@contextlib.contextmanager
def share_scope():
    """sass_sched.share_scope: one kernel's engine calls and checks share their whole-kernel
    analyses until the block ends, and the floor chain's answers are kept beyond it under the first
    verifier identity read inside the block (_block_identity); without the solver checkout, nothing
    is shared."""
    scope = None
    if stall_on_path():
        try:
            from sass_sched import share_scope as scope
        except ImportError:
            scope = None
    if scope is None:
        yield
        return
    seen = _BLOCK_IDENTITY.get()
    block = [] if seen is None or (seen and seen[0] is _CLOSED) else None
    token = None if block is None else _BLOCK_IDENTITY.set(block)
    try:
        with scope(identity=_block_identity):
            yield
    finally:
        if token is not None:
            block[:] = [_CLOSED]
            _BLOCK_IDENTITY.reset(token)


def reference_jump_table_landings(by_addr: dict | None, reference_words: list[int] | None):
    """The pre-edit kernel's own jump tables (the cubin's records, at its own pcs), filed under its texts for the
    scheduler's vouch alone (sass_sched vouch.reference_landings, under a key no program's own reader matches):
    the vouch proves the reference's local calls with sass_sched's return-address proof and holds a pristine
    region's switches to the reference's, and no other analysis of those texts reads them, so the edited
    kernel's dropped-tables fact and every other walk stay as they were, while every kept answer keys on them.
    No tables clear those an enclosing scope filed for these texts; a no-op without sass_sched."""
    if reference_words is None or not stall_on_path():
        return contextlib.nullcontext()
    try:
        from sass_sched.vouch import reference_landings
    except ImportError:
        return contextlib.nullcontext()
    return reference_landings(by_addr or {}, _text._sched_texts(reference_words))


@contextlib.contextmanager
def jump_table_landings_for_texts(by_addr: dict | None, texts: list[str]):
    jtl = None
    if stall_on_path():
        try:
            from sass_sched.cfg import jump_table_landings as jtl
        except ImportError:
            jtl = None
    if jtl is None:
        yield
        return
    with jtl(by_addr, list(texts)):
        yield


def load_scheduler(arch: str, mode: str = DEFAULT_SCHED_MODE, *, unsafe_measured=None):
    """(Scheduler, None) or (None, why-not): the process's engine from sass_sched.load, the one loader
    every caller shares (one engine per arch, engine string, bundle and knobs). An old name loads the
    engine of its new one. An unknown mode raises ValueError."""
    sched_ = parse_mode(mode, where="the scheduler")
    mode, engine_mode = sched_.spelling, sched_.engine
    if unsafe_measured is not None and not is_grant(unsafe_measured):
        raise ValueError('invalid below-contract grant')
    grant = (unsafe_measured or _session.unsafe_grant()) if sched_.lowerings else None
    if sched_.lowerings and grant is None:
        raise _common.refusal(
            "sched", f"{mode} goes below NVIDIA's own spacing, so only a path that writes the "
            f"below_contract label may run it: an inline-SASS block's sched({mode}) "
            f"(lineinfo-split inline-sass), or one text-edit or insert that names it "
            f"(--sched {mode}, or the MCP sched argument)"
            + (", or a whole-kernel hardware reschedule" if mode == HARDWARE_MODE else ""))
    if engine_mode != _UNSAFE_ENGINE:
        # the session's grant opens the door to hardware too, but sass_sched takes a grant only for
        # the measured rows' engine, whose whitelist it names
        grant = None
    if not stall_on_path():
        return None, ("no solver checkout found — set KBOX_SASS_ASSEMBLER_DIR "
                      "or SASS_ISA_ROOT, or run inside the monorepo")
    data = _bundle_dir()
    try:
        import sass_sched
        # by the table's engine string, the one key every product caller uses for this preset
        sched = sass_sched.resident(arch, engine_mode, data, grant=grant)
        if sched is None:
            # a build reloads process-global tables: never beside another engine call
            with _ENGINE_LOCK:
                sched = sass_sched.load(arch, engine_mode, data, grant=grant,
                                        diagnostic=lambda message:
                                        _session.emit(message, file=sys.stderr))
    except Exception as e:
        return None, "engine failed to load: %s" % e
    # the engine's own record of the knobs it was built under, and any set in this process now: an
    # engine built later would read them too
    knobs = tuple(dict.fromkeys(tuple(getattr(sched, "research_knobs", None) or ())
                                + _presets.research_knobs()))
    if knobs:
        # a research option changes the engine's floors for the whole process: no product ships its words
        raise _common.refusal("sched", (
            "the %s scheduler was built under the research option%s %s (%s); KernelBox and "
            "KernelScope never ship words from such an engine. Unset %s and start a fresh process: "
            "sass_sched reads them once, at import" % (
                arch, "s" if len(knobs) > 1 else "",
                ", ".join(_presets.research_setting(k) for k in knobs),
                "; ".join("%s: %s" % (k, _presets.RESEARCH_KNOBS.get(k, "research only"))
                          for k in knobs), " and ".join(knobs))))
    if not isinstance(getattr(sched, "allow_unfilled_ldgsts", None), _LdgstsSwitch):
        # first sight here (another caller may have built it): the switch, and the identity it ran under
        sched.allow_unfilled_ldgsts = _LdgstsSwitch()
        try:
            from kerneltools.sassedit import identity as _identity
            _identity.engine_loaded((arch, engine_mode, data) + _reference_free_key())
        except Exception:
            pass
    return sched, None


def _resident_sched_engine(arch: str, mode: str):
    """The engine ``load_sched_engine(arch, mode)`` returns when this process already holds it (another
    caller, such as KernelScope's prewarm, may have loaded it), else None; never loads one, never
    raises."""
    try:
        sched_ = parse_mode(mode, where="the scheduler")
        mod = sys.modules.get("sass_sched")
        if sched_.lowerings or mod is None:
            return None
        sched = mod.resident(arch, sched_.engine, _bundle_dir(), grant=None)
        if sched is None or tuple(getattr(sched, "research_knobs", None) or ()) + _presets.research_knobs():
            return None
        return sched
    except Exception:  # noqa: BLE001 - no engine
        return None


def engine_loads() -> dict:
    """{"<arch>/<mode>": {"tables", "rw_synth", "load_s"}} of every engine this process built
    (sass_sched.engines); no solver import."""
    return getattr(sys.modules.get("sass_sched"), "engines", dict)()


def prewarm_scheduler(sm: int, mode: str = DEFAULT_SCHED_MODE) -> None:
    """Load ``sm``'s engine on a daemon thread, once per slot, so the first check skips the ~15 s load."""
    import contextvars

    arch = _sched_arch_for_sm(sm)
    if arch is None:
        return
    # one slot per engine: an old name warms its new one's engine
    mode = parse_mode(mode, where="the prewarm").spelling
    slot = (arch, mode) + _reference_free_key()
    sess = _session.current()
    with sess.prewarm_lock:
        if slot in sess.prewarming:
            return
        sess.prewarming.add(slot)

    def _go():
        done = False
        try:
            with _session._diagnostic_context():
                with _ENGINE_LOCK:
                    sched, _ = load_scheduler(arch, mode)
                    if sched is not None:
                        sched.prewarm()
                        from kerneltools.sassedit import rust_refill
                        rust_refill.prewarm(arch, mode)
                if sched is not None:
                    done = _prewarm_rows(arch, sched)
                    if not done:
                        _SKIPPED_ROWS[slot] = (arch, sched, sess)
        except Exception:
            pass  # the foreground call reports it
        finally:
            if not done:  # a failed or unfinished prewarm may be retried
                with sess.prewarm_lock:
                    sess.prewarming.discard(slot)
    try:
        # the thread loads into this caller's session
        ctx = contextvars.copy_context()
        threading.Thread(target=lambda: ctx.run(_go), daemon=True,
                         name="sched-prewarm-%s-%s" % (arch, mode)).start()
    except Exception:
        with sess.prewarm_lock:
            sess.prewarming.discard(slot)


def _prewarm_rows(arch: str, sched) -> bool:
    """The prewarm's last step: the pristine waiver's register reads and writes, which a first check would
    load (~0.5 s), outside the engine lock, since they need only the bundle. -> False when it skipped them,
    which happens only in the process that turned prewarm_skips_cold_row_rw on, while a bake of the fleet's
    row evidence is pending (row_evidence_pending). Where no bake would run (the evidence is ready, an
    .unbaked record refuses it, the bundle is not the installed one), it reads them at once, as before. After
    a skip the prewarm records its slot in _SKIPPED_ROWS for read_skipped_rows and leaves the slot open, so a
    worker forked before they are read reads them in its own prewarm."""
    if _PREWARM_SKIPS_COLD_ROW_RW_PID == os.getpid() and row_evidence_pending(sched):
        return False
    with contextlib.suppress(Exception):
        row_rw(arch, sched)
    return True


#: the pid of the process that turned prewarm_skips_cold_row_rw on, or None
_PREWARM_SKIPS_COLD_ROW_RW_PID: Optional[int] = None

#: {prewarm slot: (arch, engine, session)} of each prewarm that skipped its rows (_prewarm_rows), until
#: read_skipped_rows reads them
_SKIPPED_ROWS: dict = {}


def prewarm_skips_cold_row_rw() -> None:
    """Make this process's scheduler prewarm read no rows while a bake of the fleet's row evidence is pending
    (row_evidence_pending), so its thread never waits one to two and a half minutes for row_rw's bake. A
    serve's warm parent turns it on before its prewarm, because it joins every thread before it forks, and
    its front bakes the evidence meanwhile. The parent reads the skipped rows before a later fork, once no
    bake is pending (read_skipped_rows), so the workers it forks after the bake inherit the reader. If the
    front's bake keeps failing without leaving a record (a part killed at a memory cap, say), the bake stays
    pending: the parent keeps skipping, and each worker it forks tries the bake itself in its own prewarm.
    Before, the parent tried the bake once, and its workers inherited a reader that loaded the fleet on its
    first untrusted row. The switch holds in this process alone: a fork of it, such as a worker, prewarms as
    every other process does, where nothing waits for its threads."""
    global _PREWARM_SKIPS_COLD_ROW_RW_PID
    _PREWARM_SKIPS_COLD_ROW_RW_PID = os.getpid()


def read_skipped_rows() -> bool:
    """Read on this thread the rows this process's prewarm skipped (prewarm_skips_cold_row_rw), once no bake
    of the fleet's row evidence is pending, and mark each slot's prewarm done. -> whether it read any now. A
    serve's warm parent calls it before each fork, on its one thread, so every worker it forks after the bake
    inherits the reader, as one did when the prewarm read the rows, and the first fork after the bake waits
    for the read (~0.5 s). It reads a slot's rows only once row_evidence_pending says no bake would run, so
    row_rw finds none to run, and it reads with row_rw's bake off, so it never bakes and starts no thread,
    even when the fast-load sweep removes the evidence between that check and the read (the read then fails and
    the slot waits for the next call). With no slot skipped, a call costs one dictionary
    check. While a bake is pending, it costs one row_evidence_pending per skipped slot, which builds nothing:
    it stats the inputs of each arch with an rw_synth artifact (about six files each, their digests memoized),
    hashes rowrw.py, fails to open the missing evidence file and looks for its .unbaked record, a few
    milliseconds by estimate (not measured). It raises nothing, and a slot whose read fails stays skipped, for
    the next call."""
    read = False
    for slot, (arch, sched, sess) in list(_SKIPPED_ROWS.items()):
        if row_evidence_pending(sched):
            continue
        try:
            with _session._diagnostic_context():
                row_rw(arch, sched, bake=False)
        except (Exception, SystemExit):  # noqa: BLE001 - left for the next call
            continue
        del _SKIPPED_ROWS[slot]
        with sess.prewarm_lock:
            sess.prewarming.add(slot)
        read = True
    return read


def record_fence_test():
    """``sass_sched.fast.is_fence`` from the engine's stall dir, or None."""
    return _stall_fn("is_fence", "fast")


def _fence_nop_test():
    """``sass_sched.words.is_fence_nop`` (ptxas 13.5's waiting NOP) from the engine's stall dir, or None."""
    return _stall_fn("is_fence_nop", "words")


def _stall_fn(name, module):
    memo = _session.current().fence_tests
    if name not in memo:
        try:
            if not stall_on_path():
                return None
            import importlib
            fn = getattr(importlib.import_module("sass_sched." + module), name)
        except (Exception, SystemExit):
            return None
        memo[name] = fn
    return memo[name]


def fence_check(sched, texts, new_order, addrs=None, his=None):
    """None when ``new_order`` keeps every row on its side of each fence, else the refusal. ``his`` (each
    row's high control word) lets a NOP that waits count as the fence it is. Never raises."""
    try:
        hit = sched.fence_crossing(list(texts), list(new_order), list(addrs) if addrs else None,
                                   his=list(his) if his is not None else None)
    except Exception as e:  # noqa: BLE001 - a refusal, never a raise
        return "the fence check failed: %r" % (e,)
    if hit is None:
        return None
    f, r = hit[0], hit[1]
    why = hit[2] if len(hit) > 2 else "a fence"
    if f == r:
        return "row %d (%s) may not move: %s" % (f, texts[f].strip(), why)
    return "row %d (%s) moved across row %d (%s): %s" % (r, texts[r].strip(), f, texts[f].strip(), why)


def manual_reorder_crossing(origins: list[str], words: list[int],
                            original_bytes: bytes, sm: int | None = None) -> str | None:
    """The refusal when a hand edit moves a kept row across a fence of the original kernel, else None."""
    orig = [int.from_bytes(original_bytes[i:i + 16], "little")
            for i in range(0, len(original_bytes) - 15, 16)]
    at = []
    for o in origins:
        try:
            a = None if o == "new" else _project._parse_map_uint(o, 32)
        except Exception:  # noqa: BLE001 - not a kept row
            a = None
        at.append(a if a is not None and a % 16 == 0 and a // 16 < len(orig) else None)
    kept = [(i, a // 16) for i, a in enumerate(at) if a is not None]
    if [k for _i, k in kept] == sorted(k for _i, k in kept):
        return None
    is_fence = record_fence_test()
    if is_fence is None:
        return ("a reorder of the compiler's rows cannot be checked against "
                "its fences: no scheduler-of-record checkout")
    import importlib
    fast = importlib.import_module(is_fence.__module__)
    from rsi_core.sass_text import PCREL_RE

    def body(t):
        m = PCREL_RE.match(t or "")
        return (m.group("head") + "<target>") if m else t
    otexts = decode_texts(orig, sm)
    ntexts = decode_texts(list(words), sm)
    # replaced rows ride like new rows; their branch landings, old and new, still bound the kept rows
    keep = [(i, k) for i, k in kept if body(ntexts[i]) == body(otexts[k])]
    if [k for _i, k in keep] == sorted(k for _i, k in keep):
        return None
    k_of = {i: k for i, k in kept}

    def orig_addr(j):
        for jj in range(max(j, 0), len(words)):
            if jj in k_of:
                return 16 * k_of[jj]
        return 16 * len(orig)
    extra = []
    kept_keys = {k for _i, k in keep}
    for i, k in kept:
        if k in kept_keys:
            continue
        for t, at_new in ((otexts[k], False), (ntexts[i], True)):
            root, full = fast._opcode(t)
            tgt = fast._landing(t, root, full)
            if tgt is False:
                return ("the replaced row %r branches to a target no literal "
                        "names: a reorder around it cannot be checked" % t.strip())
            if tgt is not None:
                extra.append(orig_addr(tgt // 16) if at_new else tgt)
    src = sorted(k for _i, k in keep)
    pos = {k: j for j, k in enumerate(src)}
    texts = [otexts[k] for k in src]
    order = [pos[k] for _i, k in keep]
    try:
        cross = fast.fence_crossing(texts, order, [16 * k for k in src], landings=extra,
                                    his=[orig[k] >> 64 for k in src])
    except Exception as e:  # noqa: BLE001 - a refusal
        return "the fence check failed: %r" % (e,)
    if cross is None:
        return None
    f, r, why = cross
    if f == r:
        return ("the compiler's row at %#x (%s) moved: %s" % (16 * src[f], texts[f].strip(), why))
    return ("the compiler's row at %#x (%s) moved across its row at %#x (%s): %s"
            % (16 * src[r], texts[r].strip(), 16 * src[f], texts[f].strip(), why))


def fence_reorder_refusal(label, why, how="--sched-allow-fence-reorder", also=None):
    """A hand reorder's refusal; ``how`` is the override flag (None for MCP), ``also`` another refusal."""
    tail = ("%s writes it anyway (stamped)" % how) if how else "no override writes it"
    more = (". Also refused: %s" % also) if also else ""
    return _common.refusal("sched",
        f"{label}: {why}. A reorder may not cross a fence: no floor or "
        f"scoreboard gate sees what it changes; {tail}{more}")


def gate_manual_reorder(origins, words, original_bytes, *, sm, label, allow=False, also=None):
    """Refuse a hand reorder across a fence unless ``allow``, which stamps the output instead."""
    why = manual_reorder_crossing(origins, words, original_bytes, sm)
    if why is None:
        return
    if not allow:
        raise fence_reorder_refusal(label, why, also=also() if also else None)
    _session.note_append("fence_reorder_allowed", {"label": label, "why": why})
    _session.emit("fence-reorder-allowed: " + json.dumps({"label": label, "why": why}))


def _stall_sum(his) -> int:
    return sum(_ctrl.get(h, "stall", hi=True) for h in his)


def plan_kernel_schedule(texts: list, his: list, addrs: list,
                         new_order: list, region: tuple, arch: str,
                         reference: Optional[tuple] = None,
                         rungs: str = "auto", mode: str = DEFAULT_SCHED_MODE, free=None) -> dict:
    """The control words of a reordered kernel from the scheduler of record. ``texts`` are an nvdisasm
    listing's, its labels made pcs (reschedule.rows_from_sass), so an LEPC's literal is the pc it names
    (NVDISASM_LEPC). ``new_order[p]`` is the original row at position p; ``region`` the reordered
    (lo, hi). ``reference`` must be NVIDIA's own words: the fill mines them as floors, so a broken
    kernel would bless its own spacing. Hardware schedules every row in the proposed order at once.
    Its caller must keep the whole plan and its label together.
    Returns one of these, or raises a refusal no rung planned around (the suspended-arch refusal as a sched refusal)
    or a rung's bug:
      {"status": "ok", "his", "stalls", "yields", "cycle_delta", "tier", "engine", "notes", "baseline_invalid"}
      {"status": "infeasible", "detail": [...]} or {"status": "unavailable", "notice": ...}
    ``his`` covers every position. ``baseline_invalid``: an identity order preserve refused. ``free``: the
    positions the fill frees (default: all of ``region``); every other row starts from its given word,
    which the fill's ladder may still change, so a caller that keeps those words verifies the result."""
    with _ENGINE_LOCK:
        return _plan_kernel_schedule_locked(texts, his, addrs, new_order, region, arch, reference, rungs,
                                            mode, free)


@_suspension.as_refusal
def _plan_kernel_schedule_locked(texts, his, addrs, new_order, region, arch, reference, rungs,
                                 mode=DEFAULT_SCHED_MODE, free=None):
    sched, why = load_scheduler(arch, mode)
    if sched is None:
        if mode == HARDWARE_MODE:
            raise _common.refusal("sched", f"hardware is unavailable on {arch}: {_notice(why)}")
        return {"status": "unavailable", "notice": _notice(why)}
    n = len(texts)
    try:
        perm = (len(his) == n and len(addrs) == n and len(new_order) == n
                and sorted(int(x) for x in new_order) == list(range(n)))
    except (TypeError, ValueError):
        perm = False
    if not perm:
        return {"status": "infeasible", "engine": _ENGINE_PLAN,
                "detail": ["new_order is not a permutation of the %d rows (or "
                           "texts / his / addrs differ in length): refused" % n]}
    lo, hi = region
    detail = []
    notes = []
    identity = all(new_order[p] == p for p in range(n))
    baseline_invalid = False
    # no operand names a fence's state, so no rung sees a row moved across it: refuse first
    if not identity:
        hit = fence_check(sched, texts, new_order, addrs, his)
        if hit is not None:
            return {"status": "infeasible", "engine": _ENGINE_PLAN, "detail": [hit]}

    if mode == HARDWARE_MODE:
        # The hardware scheduler cannot preserve or fill part of a kernel. Give its wait guard the
        # original rows even when the new order has renamed operands and cleared reuse flags.
        ordered = [his[j] for j in new_order]
        original = reference if reference is not None else (texts, his, addrs)
        try:
            result = sched.schedule_kernel(
                [texts[j] for j in new_order], ordered, list(addrs), want_barriers=True,
                ptxas=(*original[:3], list(new_order)))
            words = result.packed_his(ordered)
        except (ValueError, RuntimeError) as exc:
            # the could-not-judge words hardware.py uses for the same failure (modal_smoke.SCHED_UNJUDGED)
            raise _common.refusal(
                "sched", f"hardware mode could not schedule this kernel (whole kernel, {arch}): {exc}") from exc
        return {"status": "ok", "engine": _ENGINE_PLAN + ".schedule_kernel", "tier": "whole-kernel",
                "his": words, "stalls": list(result.stalls), "yields": list(result.yields),
                "cycle_delta": _stall_sum(words) - _stall_sum(his),
                "hardware": sched.unsafe.lowered(), "law_digest": sched.unsafe.law_digest}

    if rungs in ("auto", "preserve"):
        try:
            pr = sched.preserve_reschedule(
                list(texts), list(his), list(new_order), list(addrs),
                max_window_frac=1.0)
        except (ValueError, RuntimeError) as e:
            # the types of its refusals (a mode's ValueError; GuessedRWError, TryAllocDrainUnknown,
            # ArtifactError, ContractUnavailable, ReferenceFreeError, SuspendedEditError), after which the
            # fill rung answers, most often with the same refusal; any other raise is a bug, which that
            # rung would hide as ok
            pr = None
            detail.append("preserve_reschedule raised: %r" % e)
        if pr is not None and pr.ok:
            stalls = [_ctrl.get(h, "stall", hi=True) for h in pr.words]
            ylds = [_ctrl.get(h, "yield", hi=True) for h in pr.words]
            return {"status": "ok", "engine": _ENGINE_PLAN
                    + ".preserve_reschedule", "tier": "preserve-%s" % pr.tier,
                    "baseline_invalid": False,
                    "his": list(pr.words), "stalls": stalls, "yields": ylds,
                    "cycle_delta": pr.cycle_delta,
                    "notes": notes + [pr.summary()]}
        if pr is not None:
            detail.append("preserve: %s" % pr.reason)
            # only an identity order's refusal judges the input words; preserve absent or raising proves
            # nothing
            baseline_invalid = identity
        if rungs == "preserve":
            return {"status": "infeasible", "engine": _ENGINE_PLAN, "detail": detail}
    return _plan_fill_rung(sched, texts, his, addrs, new_order, (lo, hi), reference,
                           detail, notes, baseline_invalid, free)


def _plan_fill_rung(sched, texts, his, addrs, new_order, region, reference, detail,
                    notes, baseline_invalid, free=None):
    n = len(texts)
    lo, hi = region
    ptexts = [texts[j] for j in new_order]
    free = set(range(lo, hi + 1)) if free is None else set(free)
    # free rows drop barrier bits (inlined so a fake engine needs no sass_sched): a stale wait would mark
    # the floor windows dirty and suppress the unknown-pair fallback floors
    barrier_mask = (_ctrl.field_mask("wait", hi=True) | _ctrl.field_mask("rbar", hi=True)
                    | _ctrl.field_mask("wbar", hi=True))
    no_barrier = _ctrl.pack({"wbar": _ctrl.BARRIER_NONE, "rbar": _ctrl.BARRIER_NONE}, hi=True)
    # but a fence NOP (ptxas 13.5) keeps its wait: it is program meaning, and no dependency puts it back.
    # Without the test a freed fence NOP would silently lose its wait, so the rung refuses, as
    # region_bail_reason and manual_reorder_crossing do without their fence test
    fence_nop = _fence_nop_test()
    if fence_nop is None:
        return {"status": "unavailable", "notice": _notice(
            "the scheduler-of-record checkout predates sass_sched.words.is_fence_nop, which keeps a "
            "freed fence NOP waiting; update it")}
    wait_mask = _ctrl.field_mask("wait", hi=True)
    fhis = []
    for p in range(n):
        h = his[new_order[p]]
        if p in free:
            keep = wait_mask if fence_nop(ptexts[p], h) else 0
            h = (((h & ~barrier_mask) | no_barrier) & ~_REUSE_MASK) | keep
        fhis.append(h)
    ref = None
    if reference is not None:
        ref = (list(reference[0]), list(reference[1]),
               list(reference[2]) if len(reference) > 2 else list(addrs))
        if len(ref[0]) == n:
            # each reference row's edited row (sass_sched.vouch.own_rows): original row new_order[p]
            # now sits at p
            at = {int(j): p for p, j in enumerate(new_order)}
            ref += ({"rows": [at.get(q) for q in range(n)]},)
    # the engine owns the ladder; this bridge reports its recipes under the old tier labels
    labels = {"minimal-pin": "fill", "barrier-realloc": "fill-rebar"}
    # the cleared rows' barriers are still ptxas's: the engine keeps those a wait relies on for an
    # ordering no checked dependency explains (sass_sched.wait_keep), read in ptxas's own order. The
    # texts are nvdisasm's (reschedule.rows_from_sass), so the fill reads their LEPCs as pcs
    r, tier, failures = sched.fill_ladder(
        ptexts, fhis, list(addrs), free=free, reference=ref,
        tiers=("minimal-pin", "barrier-realloc"), **_lepc_kw(sched, spelling=NVDISASM_LEPC),
        **_ptxas_kw(sched, (list(texts), list(his), list(addrs), [int(j) for j in new_order])))
    # the caller promises "exact uncoverable dependencies": never truncate
    detail.extend("%s: %s" % (labels.get(t, t), "; ".join(msgs)
                              or "no pin-respecting schedule exists")
                  for t, msgs in failures)
    if r is None:
        return {"status": "infeasible", "engine": _ENGINE_PLAN, "detail": detail}
    words = r.packed_his(fhis)
    # a reorder disturbs reuse latches from lo-1 on; DEPBAR's bits 58-61 are its scoreboard immediate
    for p in range(max(lo - 1, 0), n):
        t = ptexts[p].split(";")[0].strip()
        if t.startswith("@"):
            t = t.split(None, 1)[-1]
        if not t.startswith("DEPBAR"):
            words[p] &= ~_REUSE_MASK
    return {"status": "ok", "engine": _ENGINE_PLAN + ".fill_partial",
            "tier": labels.get(tier, tier),
            "baseline_invalid": baseline_invalid,
            "his": words, "stalls": list(r.stalls),
            "yields": list(r.yields),
            "cycle_delta": _stall_sum(words) - _stall_sum(his),
            "notes": notes + [r.summary()]}


def _ptxas_kw(engine, ptxas) -> dict:
    """``{"ptxas": ptxas}`` when the engine's fill_ladder takes ptxas's program (sass_sched.wait_keep),
    else nothing (an older engine or a test's stand-in)."""
    import inspect
    try:
        params = inspect.signature(engine.fill_ladder).parameters
    except (TypeError, ValueError, AttributeError):
        return {}
    if "ptxas" in params or any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return {"ptxas": ptxas}
    return {}


def _takes_kwarg(engine, name, method: str = "fill_ladder") -> bool:
    """The engine's ``method`` takes ``name`` (an older engine or a test's stand-in may not)."""
    import inspect
    try:
        params = inspect.signature(getattr(engine, method)).parameters
    except (TypeError, ValueError, AttributeError):
        return False
    return name in params


def _ptxas_of(texts, origins, reference_words, copy_of=None):
    """ptxas's program for a fill of ``texts`` (sass_sched.wait_keep): the reference words, and each
    row's original row from its origin address, or for a new row that copies one (ktime's dual copy,
    ``copy_of`` {row: original pc}) the row it copies, else None; None when either is missing."""
    if reference_words is None or origins is None or len(origins) != len(texts):
        return None
    orig = _text._sched_texts(reference_words)
    rows = []
    for i, o in enumerate(origins):
        a = None if o == "new" else _project._parse_map_uint(o, 32)
        if a is None and copy_of and copy_of.get(i) is not None:
            a = int(copy_of[i])
        rows.append(a // 16 if a is not None and a % 16 == 0 and a // 16 < len(orig) else None)
    return (orig, [w >> 64 for w in reference_words], [16 * i for i in range(len(orig))], rows)


def verify_emitted(texts: list, encs: list, addrs: list, arch: str,
                   mode: str = DEFAULT_SCHED_MODE, reference: tuple | None = None,
                   producers: list | None = None,
                   reference_words: list[int] | None = None) -> dict:
    """Floor-check an emitted schedule under ``mode``'s engine; ``status`` clean, hazards or
    unavailable. Never raises. On the engine-planned path this is a redundant assertion.
    ``reference``: the pre-edit ``(texts, his, addrs)``, which vouch for the TRY_ALLOC drain
    windows they hold unchanged, as the engine's fill does. ``reference_words``: full 128-bit
    words for the pre-edit kernel (forwarded to ``sched.verify`` when supported). ``producers``: a
    list that receives each finding's producer row as the verifier's own record names it, in the
    findings' order (_verified_producers), None where it names none."""
    with _ENGINE_LOCK:
        return _verify_emitted_locked(texts, encs, addrs, arch, mode, reference, producers,
                                      reference_words=reference_words)


def _verified_producers(sched, hazards, texts, his, stalls, ylds, addrs) -> list:
    """Each of ``hazards``' producer rows from the verifier's own records (Scheduler._verify_impl's
    routes, the walk verify runs), or None for every one when that walk's findings are not
    ``hazards`` (a reference, a reference-free engine) or the engine cannot say."""
    routes: list = []
    try:
        own = sched._verify_impl(list(texts), his, stalls, ylds, list(addrs), routes=routes)
    except Exception:  # an engine without the walk's routes: no producer is known
        own = None
    if own != hazards or len(routes) != len(hazards):
        return [None] * len(hazards)
    return [p if isinstance(p, int) and 0 <= p < len(texts) else None for p, _route in routes]


def _has_bad_ref_texts(ref_texts) -> bool:
    return ref_texts is None or not isinstance(ref_texts, (list, tuple)) or any(
        not isinstance(t, str) or not t.strip() or t.strip().startswith(("<no-variant>", "<undecoded>"))
        for t in ref_texts
    )


def _verify_emitted_locked(texts, encs, addrs, arch, mode=DEFAULT_SCHED_MODE, reference=None,
                           producers=None, reference_words: list[int] | None = None):
    sched, why = load_scheduler(arch, mode)
    if sched is None:
        return {"status": "unavailable", "schedule": "unchecked", "notice": _notice(why)}
    his = [int.from_bytes(e[8:16], "little") for e in encs]
    words = [int.from_bytes(e[:16], "little") for e in encs]
    ctrls = [_cubin.decode_control(e) for e in encs]
    stalls = [c["stall"] for c in ctrls]
    ylds = [c["yield"] for c in ctrls]
    vkw = {}
    if reference is not None:
        ref_texts = reference[0] if isinstance(reference, (tuple, list)) and len(reference) >= 1 else None
        if _has_bad_ref_texts(ref_texts):
            return {"status": "unavailable", "schedule": "unchecked",
                    "notice": _notice("reference contains undecoded instruction text for %r" % (arch,))}
        vkw["reference"] = reference
    elif reference_words is not None:
        m = re.search(r"(\d+)", str(arch))
        ref_sm = int(m.group(1)) if m is not None else None
        ref_texts = None
        if ref_sm is not None:
            try:
                ref_texts = decode_texts(list(reference_words), ref_sm)
            except Exception:  # noqa: BLE001 -- fail closed below
                ref_texts = None
        if _has_bad_ref_texts(ref_texts):
            return {"status": "unavailable", "schedule": "unchecked",
                    "notice": _notice("cannot decode reference_words for %r" % (arch,))}
        vkw["reference"] = (
            ref_texts,
            [int(w) >> 64 for w in reference_words],
            [16 * idx for idx in range(len(reference_words))],
        )
    if reference_words is not None and _takes_kwarg(sched, "reference_words", "verify"):
        vkw["reference_words"] = list(reference_words)
    if _takes_kwarg(sched, "words", "verify"):
        vkw["words"] = words
    try:
        hazards = sched.verify(list(texts), his, stalls, ylds, list(addrs), **vkw)
    except Exception as e:
        return {"status": "unavailable", "schedule": "unchecked",
                "notice": _notice("engine error: %r" % e)}
    if producers is not None and hazards:
        producers.extend(_verified_producers(sched, hazards, texts, his, stalls, ylds, addrs)
                         if (reference is None and reference_words is None) else [None] * len(hazards))
    if hazards:
        return {"status": "hazards", "schedule": "hazards", "engine": _ENGINE,
                "hazards": ["%s %s->%s on %s @0x%x: spacing %d < floor %d"
                            % (h.kind, h.producer, h.consumer, h.reg,
                               h.addr, h.spacing, h.floor) for h in hazards],
                # the same findings as fields, for a caller that matches them to the input's
                "findings": [(h.kind, h.addr, h.producer, h.consumer, h.reg, h.spacing, h.floor)
                             for h in hazards]}
    return {"status": "clean", "schedule": "verified", "engine": _ENGINE, "n": len(texts)}


def verify_written(texts: list, words: list, addrs: list, arch: str, mode: str = DEFAULT_SCHED_MODE):
    """The blocking scoreboard records (``Scheduler.verify_barriers``: rules S1 to S7 and X3, along every
    path) of ``words`` shipped as written, or a notice saying why the scheduler of record cannot check them.
    Never raises."""
    with _ENGINE_LOCK:
        sched, why = load_scheduler(arch, mode)
        if sched is None:
            return _notice(why)
        vbkw = {"words": list(words)} if _takes_kwarg(sched, "words", "verify_barriers") else {}
        try:
            return list(sched.verify_barriers(list(texts), [int(w) >> 64 for w in words], list(addrs), **vbkw))
        except Exception as e:
            return _notice("engine error: %r" % e)


def refill_losses(texts: list, before: list, after: list, addrs: list, arch: str, mode: str = DEFAULT_SCHED_MODE):
    """What ``after`` lost of ``before``'s barriers that no verifier asks for (``Scheduler.refill_losses``: the rule
    this module's own fills keep them by), both full words of the same rows, or a notice saying why the scheduler of
    record cannot check them."""
    with _ENGINE_LOCK:
        sched, why = load_scheduler(arch, mode)
        if sched is None:
            return _notice(why)
        try:
            return sched.refill_losses(list(texts), [int(w) >> 64 for w in before], [int(w) >> 64 for w in after],
                                       list(addrs))
        except Exception as e:
            return _notice("engine error: %r" % e)


_SCHED_EXPLICIT_FLAGS_HINT = (
    "install the sass_sched artifact bundle (SASS_SCHED_DATA, default: the checkout's scheduler/) "
    "or pin the inserted rows' control words yourself (a control span such as '{S4 W1}', "
    "or the raw stall, scoreboard and wait-mask fields); "
    "refusing to apply the assembler's placeholder stall-1 control word"
)


# escalation order, checked against sass_sched's LADDER_TIERS; only minimal-pin keeps untouched SETs
SCHED_LADDER_TIERS = ("minimal-pin", "barrier-realloc", "full-refill")


def _sched_tiers_for_max(max_tier: str | None) -> tuple[str, ...] | None:
    return _sched_tiers_for(None, max_tier)


def _sched_tiers_for(min_tier: str | None, max_tier: str | None) -> tuple[str, ...] | None:
    """The ladder slice [min_tier .. max_tier]; None is the full ladder."""
    if min_tier is None and max_tier is None:
        return None
    for name, tier in (("--sched-min-tier", min_tier), ("--sched-max-tier", max_tier)):
        if tier is not None and tier not in SCHED_LADDER_TIERS:
            raise ValueError(
                f"unknown scheduling tier {tier!r}; {name} takes one of "
                f"{', '.join(SCHED_LADDER_TIERS)}"
            )
    lo = 0 if min_tier is None else SCHED_LADDER_TIERS.index(min_tier)
    hi = (len(SCHED_LADDER_TIERS) - 1 if max_tier is None else SCHED_LADDER_TIERS.index(max_tier))
    if lo > hi:
        raise ValueError(
            f"--sched-min-tier {min_tier!r} is deeper than --sched-max-tier "
            f"{max_tier!r}; the ladder runs "
            + " -> ".join(SCHED_LADDER_TIERS)
        )
    return SCHED_LADDER_TIERS[lo:hi + 1]


def _sched_stall_dir() -> Path:
    """The engine loader's stall dir, so sass_rw and the engine share a checkout; SystemExit without
    one (stall_dir(required=True))."""
    return Path(stall_dir(required=True))


def _sched_data_dir() -> Path:
    return Path(os.path.expanduser(_bundle_dir()))


def _sched_arch_for_sm(sm: int | None) -> str | None:
    if sm is None:
        return None
    return f"sm_{sm}a" if sm >= 90 else f"sm_{sm}"


def sched_unavailable_reason(*, deep: bool = True) -> str | None:
    """Why the scheduler is unavailable. The default opens the bundle;
    deep=False checks required files before attempting optional acceleration."""
    why = _sched_engine_missing_reason()
    if why is not None:
        return why
    data = str(_sched_data_dir())
    try:
        stall_on_path()
        import sass_sched
        return sass_sched.bundle_problem(data, deep=deep)
    except Exception as e:
        return f"sass_sched artifact bundle at {data} does not load: {e}"


def _sched_engine_missing_reason() -> str | None:
    try:
        stall = _sched_stall_dir()
    except SystemExit as e:  # no solver checkout resolves: a reason, not an exit
        return f"sass_sched engine not found: {e} (set SASS_ISA_STALL)"
    if not (stall / "sass_sched" / "api.py").is_file():
        return f"sass_sched engine not found at {stall} (set SASS_ISA_STALL)"
    return None


def may_branch(text: str) -> bool:
    """Ask the scheduler of record whether this row may transfer control (sass_sched.may_branch)."""
    if not stall_on_path():
        raise _common.refusal("sched", "no solver checkout found: cannot read which rows transfer control")
    from sass_sched import may_branch as classify_transfer
    return classify_transfer(text)


def junction_need(texts, his, row, *, arch, mode=DEFAULT_SCHED_MODE):
    """The smallest stall ``row`` needs in the scheduler's ``texts`` (``_sched_texts``: every branch
    target absolute, row ``i`` at ``16 * i``, hidden descriptor pairs named) with every other stall held,
    by ``mode``'s engine, or None when the model cannot see every path through the row. Call it inside
    the fill's jump_table_landings and share_scope.

    None for an absolute JMP, whose relocation the model does not carry, for a jump table (BRX, JMX)
    whose landings the context does not file (outside jump_table_landings the model walks no landing
    path and reads a short need), for a row whose register reads are a guess, for a path the model
    cannot resolve, and on an arch whose texts leave the descriptor reads unnamed
    (``hidden_desc.hides_reads``: sm_86 and sm_87), so its junctions keep the fill's stall."""
    from .common import JMP_ABS_RE
    from .hidden_desc import hides_reads
    if hides_reads(arch):
        return None
    from .noppad import _root
    if not 0 <= row < len(texts) - 1:
        return None  # no row issues after it, so no window crosses it
    roots = [_root(t.strip().rstrip(";")) for t in texts]
    if any(JMP_ABS_RE.match(t.strip().rstrip(";")) for t in texts):
        return None
    engine = load_sched_engine(arch, mode)
    jumps = [i for i, r in enumerate(roots) if r in ("BRX", "BRXU", "JMX", "JMXU")]
    if jumps:
        from sass_sched.cfg import proven_landings
        proven = proven_landings(list(texts), roots, {16 * i: i for i in range(len(texts))})
        if any(i not in proven for i in jumps):
            return None
    try:
        need = engine.required_stall(list(texts), list(his), row)
    except ValueError as exc:
        if str(exc).startswith('junction_model: unresolved'):
            return None
        raise
    except RuntimeError as exc:
        # sass_rw's GuessedRWError, matched by name as inline SASS's binder does
        if type(exc).__name__ != 'GuessedRWError':
            raise
        return None
    return int(need)


def junction_walks(texts, his, *, arch, mode=DEFAULT_SCHED_MODE):
    """The rows ``junction_need`` may not lower in the scheduler's ``texts`` (sass_sched
    ``junction.recorded_walks``): every row on a walk between the producer and consumer of a
    window the words record as short, since a short path through such a row could hide behind
    that record. None when the model cannot read the function, which leaves every junction to
    the fill. Call it inside the fill's jump_table_landings and share_scope."""
    engine = load_sched_engine(arch, mode)
    try:
        return engine.junction_walks(list(texts), list(his))
    except RuntimeError as exc:
        # sass_rw's GuessedRWError, matched by name as junction_need does
        if type(exc).__name__ != 'GuessedRWError':
            raise
        return None


def load_sched_engine(arch: str, mode: str = DEFAULT_SCHED_MODE, *, unsafe_measured=None):
    mode = parse_mode(mode, where="the scheduler").spelling
    reason = sched_unavailable_reason()
    if reason is not None:
        raise _common.refusal("sched", f"scheduler-of-record unavailable: {reason}; {_SCHED_EXPLICIT_FLAGS_HINT}")
    engine, why = (load_scheduler(arch, mode, unsafe_measured=unsafe_measured)
                   if unsafe_measured is not None else load_scheduler(arch, mode))
    if engine is None:
        raise _common.refusal("sched",
            f"scheduler-of-record failed to load for {arch} ({mode}): {why}; "
            f"{_SCHED_EXPLICIT_FLAGS_HINT}"
        )
    # the CLI's tier choices must be the engine's own ladder
    ladder = getattr(sys.modules.get("sass_sched"), "LADDER_TIERS", None)
    if ladder is not None and tuple(ladder) != SCHED_LADDER_TIERS:
        raise _common.refusal(
            "sched",
            f"scheduler-of-record ladder {tuple(ladder)} does not match kernelbox's "
            f"SCHED_LADDER_TIERS {SCHED_LADDER_TIERS}; update kerneltools/sassedit/sched.py "
            "to the engine's tier names"
        )
    return engine


_ARCH_SM_RE = re.compile(r"^sm_(\d+)a?$")


def warm_up(arch: str | None = None, *,
            sched_modes: tuple[str, ...] = ("exact",),
            assembler: bool = True, provenance: bool = True) -> dict[str, object]:
    """Pay a resident worker's lazy first-request costs for ``arch`` now (a cold first ktime edit took
    4.1 s). ``assembler=False`` skips the ~0.7 GB assembler server; ``provenance=False`` skips the
    toolchain-report probe (~20 s cold) when the caller wants only the on-disk scheduler tables.
    With an engine loaded, the ``floors`` step loads the tables its first fill reads. -> {step: seconds
    or error}; never raises, but for a shadow-strict difference (rsi_core.idwalk.ShadowMismatch)."""
    out: dict[str, object] = {}
    m = _ARCH_SM_RE.match(str(arch or ""))
    sm = int(m.group(1)) if m else None

    def _step(name, fn):
        t0 = time.perf_counter()
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 — reported, but for a shadow-strict difference
            if isinstance(exc, _idwalk.ShadowMismatch):
                raise
            out[name] = f"{type(exc).__name__}: {exc}"[:200]
        else:
            out[name] = round(time.perf_counter() - t0, 3)

    with _session.material(sm):
        def _schema():
            _root, schema, _rt, _sd, synthlib, _sa = _tools._load_nv(require_freeform=False)
            _tools._router_for_schema(schema, synthlib)
            _tools._load_nv(require_freeform=True)

        _step("schema", _schema)

        def _reports():
            # the verbs read the report at two SMs: a dump's lock (none yet) and apply-project's (the
            # cubin's)
            with _session.material(None):
                _provenance._dependency_capabilities()
            if sm is not None:
                _provenance._dependency_capabilities()
            # every workflow lock also names the workflow's own checkout: two git calls
            # when its disk entry misses, as it does once another checkout moves the shared refs
            _provenance._workflow_script_report()

        from rsi_core import nvdisasm as _nvd
        # nvdisasm's slot line is per thread: the side thread keeps the caller's (a background
        # warm-up's stays off the slot kept for a person), which it would otherwise read from
        # NVDISASM_PRIORITY
        line = _nvd.is_interactive()

        def _beside():
            # mostly waits on git and on the assembler server's own process, so they run beside the
            # engine loads; in this order on one thread, since each schema load selects the
            # process-global arch the oracle reads
            with _nvd.interactive(line):
                if provenance:
                    _step("provenance", _reports)
                if assembler:
                    _step("assembler+oracle", lambda: _asm._assemble_sass_word_quiet("EXIT"))

        side = threading.Thread(target=contextvars.copy_context().run, args=(_beside,),
                                name="warm-up", daemon=True)
        side.start()
        try:
            if sm is not None:
                sched_arch = _sched_arch_for_sm(sm)
                engines: list = []
                for mode in sched_modes:
                    _step(f"sched:{mode}", lambda mode=mode: engines.append(
                        load_sched_engine(sched_arch, mode)))
                engines = [e for e in engines if e is not None]
                if engines:
                    _step("floors", lambda: _warm_floors(sched_arch, engines))
        finally:
            side.join()
    order = (["schema", "provenance", "assembler+oracle"] + [f"sched:{m}" for m in sched_modes]
             + ["floors"])
    return {k: out[k] for k in order if k in out}


def _warm_floors(arch: str, engines: list) -> None:
    """Load the tables that an engine load leaves to its first fill: the verify chain's pair floors
    (0.2 s), NVIDIA's contract floors for ``arch`` (1.0 s), the silicon rules the barrier generator
    reads (0.1 s), the timing law the WAW law reads and the def-use check's sass_rw (measured on
    sm_120a). Each is a process-wide or session memo of files and env knobs, so a request reads the
    very tables it would have built itself."""
    for engine in engines:
        chain = getattr(engine, "_verify_chain", None)
        if chain is not None:
            chain()
    if not stall_on_path():
        return
    ss = _sass_sched()
    # the guard's first refresh would empty a cache filled before it, as every fill refreshes first
    ss.contract_refresh()
    # an empty kernel: the arch's floors and the walk's modules load, and no read is judged
    ss.contract_violations(arch, [], [], [], [], [])
    ss.silicon_rules_data()
    law = ss.timing_module("resolve")
    law.law()
    law.identical()
    _defuse._load_sass_rw()


# A small kernel for warm_fill: no memory access, so it reads the same on every arch the scheduler
# fills, and a junction at row 5 with rows on both sides.
_WARM_FILL_TEXTS = ("S2R R0, SR_TID.X ;", "S2R R3, SR_CTAID.X ;", "IMAD R0, R3, UR4, R0 ;",
                    "ISETP.GE.AND P0, PT, R0, UR5, PT ;", "@P0 EXIT ;", "FMUL R5, R0, UR7 ;",
                    "FADD R6, R5, R0 ;", "EXIT ;", "BRA 0x80 ;")
_WARM_FILLED: "weakref.WeakSet" = weakref.WeakSet()
_WARM_FILL_LOCK = threading.Lock()


def warm_first_fill(arch: str | None, mode: str = DEFAULT_SCHED_MODE) -> None:
    """warm_fill with ``arch``'s engine in ``mode``, loading it if need be; never raises. Only for a
    process that runs no request, such as a serve's warm parent: the fill holds _ENGINE_LOCK for about
    a second, which a request's own fill would wait out, and its verifier checks write content-digest
    memos under XDG_CACHE_HOME, which in a person's process is their storage."""
    m = _ARCH_SM_RE.match(str(arch or ""))
    sched_arch = _sched_arch_for_sm(int(m.group(1))) if m else None
    if sched_arch is None:
        return
    try:
        engine = load_sched_engine(sched_arch, mode)
    except (Exception, SystemExit):
        return
    warm_fill(sched_arch, engine)


#: warm_settle decodes a kernel of at most WARM_SETTLE_MAX_ROWS rows, sized from its section before
#: anything is read, and stops once it has decoded WARM_SETTLE_DECODE_ROWS rows, failed decodes included.
#: It walks at most WARM_SETTLE_ROWS rows of the kernels ``wanted`` picks: first those it proves hold a
#: marker, then those it could not read, in the build's order. ptxas puts a build's kernels in reverse
#: order of definition, so plain kernels, and switch kernels the predicate cannot read, often come before
#: the one a patch changes. Each of its two engine calls on a kernel holds sass_sched's posture lock for
#: its whole walk, and a patch that starts meanwhile waits for that call to end (its fills fork only
#: while no thread holds the lock, _fork_locks). Cold on a 728-row sm_103a kernel, the walks took 0.57 s
#: and the junction's need 0.30 s, and a patch's walks that started 0.1 s into the warm's took 0.60 s,
#: against 0.57 s with no warm-up. The row cap keeps each call near that length, and ``quiet`` is asked
#: before each one.
WARM_SETTLE_MAX_ROWS = 1000
WARM_SETTLE_DECODE_ROWS = 10000
WARM_SETTLE_ROWS = 2000


def warm_settle(cubin: bytes, arch: str | None, mode: str = DEFAULT_SCHED_MODE, quiet=None,
                wanted=None) -> int:
    """In a lane worker's warm-up, before a kernel's first inline SASS patch: the junction settle's
    first engine calls (junction_walks, and one junction's need) on the kernels of its current build
    ``cubin``, so the timing law's answers they read for the kernel's own instruction forms are kept
    when the patch's settle asks for them (about 0.7 s of a warm 728-row sm_103a kernel's first
    patch, which warm_fill's small kernel cannot cover). ``wanted(kernel name, texts)`` says of each
    decoded kernel whether a patch changes it: True, False, or None when it cannot tell, and such a
    kernel is walked after the proven ones (None for ``wanted``: every kernel is proven). The row limits
    above bound the decode and the walks. For a kernel with a jump table only the walk is warmed: the
    junction's need runs here outside jump_table_landings, so it answers None before it reads the law.
    ``quiet()`` runs before each kernel's decode and before each engine call, and an exception it raises
    that is not an Exception (as the serve's stand-down) stops the warm.

    It writes no file that outlives the process. It starts what the first patch's decode would start:
    the decoder's ``sass serve`` child and that client's spilled schema in the tool scratch directory
    (schema_decode's ``schema_decode_engine_<pid>_*.json``, removed when the process exits). -> how
    many kernels it walked; never raises but ``quiet``'s."""
    m = _ARCH_SM_RE.match(str(arch or ""))
    sm = int(m.group(1)) if m else None
    sched_arch = _sched_arch_for_sm(sm) if sm is not None else None
    if sched_arch is None:
        return 0
    try:
        program = _cubin.CubinText(bytes(cubin))
        kernels = [(kernel, program.rows(kernel)) for kernel in program.kernel_names()]
    except (Exception, SystemExit):  # noqa: BLE001 - nothing to warm
        return 0
    quiet = quiet or (lambda: None)
    decode_left, picked = WARM_SETTLE_DECODE_ROWS, []
    for order, (kernel, rows) in enumerate(kernels):
        if rows > WARM_SETTLE_MAX_ROWS:
            continue
        if rows > decode_left:
            break
        decode_left -= rows
        quiet()
        try:
            with _session.material(sm):
                words = [int.from_bytes(e, "little") for _i, _o, e in program.instructions(kernel)]
                texts = _text._sched_texts(words, sm)
                proven = True if wanted is None else wanted(kernel, texts)
        except (Exception, SystemExit):  # noqa: BLE001 - nothing to warm in it
            continue
        if proven is not False:
            picked.append((proven is not True, order, kernel, rows, texts, [w >> 64 for w in words]))
    budget, walked = WARM_SETTLE_ROWS, 0
    for _unproven, _order, kernel, rows, texts, his in sorted(picked, key=lambda p: p[:2]):
        if rows > budget:
            continue
        budget -= rows
        quiet()
        try:
            with _session.material(sm), share_scope():
                junction_walks(texts, his, arch=sched_arch, mode=mode)
                quiet()
                junction_need(texts, his, len(texts) // 2, arch=sched_arch, mode=mode)
            walked += 1
        except (Exception, SystemExit):  # noqa: BLE001 - this kernel's first patch loads it itself
            continue
    return walked


def warm_fill(arch: str, engine) -> None:
    """Pay what a first fill and its first verdict read besides the floors step's tables, all of it
    process-wide, so a worker forked after this inherits it; never raises. Once per engine, it fills a
    small kernel and asks one junction's need: the exact tier's twin and its floor pickles, the junction
    window's tables and the law identities, which took 0.6 to 0.7 s of a first fill on sm_120a. Then,
    on every call, the contract audit's law pins and table facts and the verifier identity's checks of
    each module loaded so far, which a first verdict reads. All of it runs under _ENGINE_LOCK, as every
    engine call does, so no speculation fork (which takes that lock) is cut from this process while
    the engine's posture lock or the identity's lock is held here."""
    with _ENGINE_LOCK:
        try:
            with _WARM_FILL_LOCK:
                first = engine not in _WARM_FILLED
        except TypeError:          # an engine that cannot be weakly referenced: fill it each time
            first = True
        if first:
            texts = list(_WARM_FILL_TEXTS)
            his = [0] * len(texts)
            warmed = False
            if hasattr(engine, "prewarm"):
                try:
                    engine.prewarm()
                    warmed = True
                except Exception:  # noqa: BLE001 -- warm_fill never raises; retry on next call if warming failed
                    pass
            try:
                engine.schedule_kernel(texts, his, [16 * i for i in range(len(texts))],
                                       want_barriers=True)
                warmed = True
            except Exception:  # noqa: BLE001 -- warm_fill never raises; Rust engines require words=
                pass
            with contextlib.suppress(Exception):
                engine.required_stall(texts, his, 5)
            if warmed:
                with contextlib.suppress(TypeError):
                    with _WARM_FILL_LOCK:
                        _WARM_FILLED.add(engine)
        with contextlib.suppress(Exception, SystemExit):
            _audit._contract_guard(arch)
        from kerneltools.sassedit import identity as _identity
        _identity.warm()


def _rows_deciding_branches(texts: list[str], rows) -> list[int]:
    """The rows of ``rows`` that may decide where a branch of ``texts`` sends lanes: each
    writes a register a branch's operand is computed from, or is a store when one is loaded from
    memory (sass_sched.vouch.rows_deciding_branches). Every row when they cannot be read."""
    try:
        from sass_sched import cfg as _scfg, vouch as _vouch
        return _vouch.rows_deciding_branches(texts, _scfg.metas_for(texts), rows)
    except Exception:  # noqa: BLE001 -- fail closed: the scheduler judges every such row
        return list(rows)


def _texts_schedule_neutral(old_sass: str, new_sass: str) -> bool:
    """Whether a text change provably alters no scheduling fact (sass_rw.schedule_neutral); doubt
    regenerates."""
    try:
        rw_mod = _defuse._load_sass_rw()  # no artifact-bundle load
    except Exception:
        return False
    return rw_mod.schedule_neutral(old_sass, new_sass)[0]


# roots whose cache and eviction hints an edit changes
_HINT_ROOTS = frozenset({"LDG", "STG", "LD", "ST", "LDL", "STL", "LDS", "STS"})


def _texts_modifier_only(old_sass: str, new_sass: str) -> bool:
    """A modifier-only change of a plain load or store (``LDG.E.EF.128`` -> ``LDG.E.128``): the fill
    tries the compiler's word first."""
    try:
        rw_mod = _defuse._load_sass_rw()
    except Exception:
        return False

    def split(t):
        g, m = rw_mod._sched_head(t)
        body = t.strip()
        if g:
            body = body[len(g):].strip()
        ops = body[len(m):].strip().rstrip(";").strip()
        return g, m, " ".join(ops.split())

    try:
        go, mo, oo = split(old_sass)
        gn, mn, on = split(new_sass)
        if go != gn or oo != on or mo == mn or not mo or not mn:
            return False
        if mo.split(".", 1)[0] != mn.split(".", 1)[0]:
            return False
        if mo.split(".", 1)[0] not in _HINT_ROOTS:
            return False
        ro, rn = rw_mod.classify(old_sass), rw_mod.classify(new_sass)
        if ro.unknown or rn.unknown:
            return False
        return ro.reads == rn.reads and ro.writes == rn.writes
    except Exception:
        return False


def modifier_only_rows(words: list[int], origins: list[str], rows,
                       original_words: list[int]) -> frozenset[int]:
    """The SCHED rows whose text differs from their origin row only in modifiers. A new, moved (E4-1) or
    undecoded row never is; any failure gives none."""
    try:
        return _modifier_only_rows(words, origins, rows, original_words)
    except Exception:
        return frozenset()


def _modifier_only_rows(words, origins, rows, original_words):
    at = [None if o == "new" else _project._parse_map_uint(o, 32) for o in origins]
    moved = _text._reordered_origins(
        [str(a) for a in at if a is not None],
        [str(16 * k) for k in range(len(original_words))])
    cand = []
    for i in rows:
        k = at[i] if i < len(at) else None
        if k is None or k % 16 or not 0 <= k // 16 < len(original_words) or str(k) in moved:
            continue
        cand.append((i, k // 16))
    if not cand:
        return frozenset()
    # a PC-relative operand reads the same slot on both sides
    new_t = _text._sched_texts([words[i] for i, _k in cand])
    old_t = _text._sched_texts([original_words[k] for _i, k in cand])
    return frozenset(i for (i, _k), nt, ot in zip(cand, new_t, old_t)
                     if "<no-variant>" not in (nt, ot)
                     and _texts_modifier_only(ot, nt))


def _label_kernel(label: str) -> str:
    name = os.path.basename(str(label))
    for ext in (_common.WORKSPACE_SASS_JSONL_EXT, _common.WORKSPACE_HUMAN_SASS_EXT, ".sass"):
        if name.endswith(ext):
            return name[:-len(ext)]
    return name


@_suspension.as_refusal
def reschedule_pending_rows(
    words: list[int], rows: list[int], *, sm: int | None, label: str,
    explicit_rows: frozenset[int] = frozenset(), origins: list[str] | None = None,
    tiers: tuple[str, ...] | None = None, mode: str = DEFAULT_SCHED_MODE,
    yield_prefs: dict[int, int] | None = None, reference_words: list[int] | None = None,
    wait_report: dict | None = None, prune_stale: bool = False, stale_report: dict | None = None,
    merge_opt: bool = False, inserted_windows: bool = False, refusal_sink: dict | None = None,
    accept_pairs: bool = False,
    seed_rows: frozenset[int] = frozenset(), pristine_words: list[int] | None = None,
    waive_floors: bool = False, inserted_stores_private: bool = False,
    waived_sink: dict | None = None, copy_of: dict[int, int] | None = None,
    outcome: dict | None = None, pre_edit_words: list[int] | None = None,
    raise_reference: bool = True, force_unproven: bool = False, freed_stall_floor: bool = False,
    kept_words: bool = False, stall_exact: frozenset[int] = frozenset(),
    bar_exact: frozenset[int] = frozenset(),
) -> tuple[list[int], str]:
    """Regenerate SCHED rows' control words with the scheduler of record -> (words, tier); raises
    ValueError when unavailable or infeasible. ``seed_rows`` are tried pinned first (never reference,
    O6). ``pristine_words`` lets a tier ship when its only blockers are hazards the pre-edit program has
    no better covered; waived pairs go to ``waived_sink["keys"]``. ``copy_of`` judges ktime's copy rows.
    ``outcome["additive"]``: the words that ship are the additive tier's (its tier is minimal-pin).
    ``outcome["forced"]``: the ``label`` and ``kernel`` of the ``sched-forced:`` line force printed
    for these words, or None (a caller that replaces them withdraws the line).
    ``pre_edit_words``: the pre-edit kernel when ``reference_words`` is not given, read only to tell
    which reference rows are their own pre-edit rows and which of those a run reaches.
    ``raise_reference`` False keeps minimal-pin from raising the compiler's stalls, for an audit that
    reads what a raise would have padded as a finding.
    ``force_unproven`` (apply-project's ``--sched-force-unproven``): when no tier proves and
    the waiver ships nothing, a failed minimal-pin result whose every blocker is a pair of the
    compiler's own rows, or one compiler row of a form sched_waiver names, ships as it is
    (``_PendingFill.force``); anything else still refuses.
    ``freed_stall_floor`` (apply-project's ``--sched-freed-stall-floor``, which only ktime's
    repair and reschedule pass): a pending row whose whole word is still its pre-edit word
    (``_freed_rows``: a recipe freed it with ``schedule: true``) keeps its stall as a floor every
    tier may raise but never lower (sass_sched's fill_ladder ``stall_floor``), while its barriers
    are the fill's. Without it nothing changes.
    ``kept_words``: try the kept-words record first (kept_words.py), as apply-project does for every
    SASS edit a person or agent writes (a text edit, a resize, a recipe edit, a hand-edited dump) unless the
    caller passes ``--no-sched-kept-words``, as ktime, SASS Trace, inline SASS and regflow
    do, and unless it arms the pristine waiver, its floors, the accept rule, force or the vouch for
    inserted windows (plan.kept_words_asked turns it off there, because the kept-words record writes none of their notes and runs none of their refusals).
    False, this function's own default, runs today's record. textedit_cubin's edit of one function passes
    True itself (linked_edit.py).
    ``stall_exact`` rows (PIN_STALL) keep their stall and yield while the fill gives their barriers and
    waits. Only an S1 whose next row waits on a board it sets may become S2.
    ``bar_exact`` rows (PIN_BAR) are the mirror: they keep their write and read
    barriers and wait mask while the fill gives their stall and yield."""
    tiers = _fill_tiers(tiers, label)
    try:
        mode = parse_mode(mode, where="--sched-mode").spelling
    except ValueError as e:
        raise ValueError(f"{label}: {e}") from None
    arch = _sched_arch_for_sm(sm)
    if arch is None:
        raise _common.refusal("sched",
            f"{label}: cannot schedule inserted instruction(s): cubin SM unknown; "
            f"{_SCHED_EXPLICIT_FLAGS_HINT}"
        )
    texts = _text._sched_texts(words)
    undecoded = [idx for idx, text in enumerate(texts) if text == "<no-variant>"]
    if undecoded:
        raise _common.refusal("sched",
            f"{label}: cannot schedule inserted instruction(s): instruction(s) "
            f"{undecoded} did not decode with the active schema; "
            f"{_SCHED_EXPLICIT_FLAGS_HINT}"
        )
    # hardware schedules whole kernels only (sass_sched refuses its fill_partial): the rows are filled in
    # nvidia_mimicry, then lowered under the hardware engine's own checks (hardware.py)
    fill_mode = VERIFIED_MODE if mode == HARDWARE_MODE else mode
    engine = load_sched_engine(arch, fill_mode)
    floor = (_freed_rows(words, rows, origins,
                         reference_words if reference_words is not None else pre_edit_words)
             if freed_stall_floor else frozenset())
    exact = frozenset(stall_exact) - frozenset(explicit_rows)
    if exact:
        if not exact.issubset(rows):
            raise _common.refusal("sched", f"{label}: a stall-only pin requires a pending row")
        seed_rows = frozenset(seed_rows) - exact
        floor -= exact
    if floor and not _takes_kwarg(engine, "stall_floor"):
        raise _common.refusal("sched",
            f"{label}: --sched-freed-stall-floor needs a scheduler whose fill_ladder keeps a stall "
            f"floor (stall_floor), and this one has none, so the freed rows' stalls are unguarded"
        )
    if exact and not _takes_kwarg(engine, "stall_exact"):
        raise _common.refusal("sched",
            f"{label}: stall-only pins need a scheduler whose fill_ladder supports stall_exact"
        )
    bars = frozenset(bar_exact) - frozenset(explicit_rows)
    if bars:
        if not bars.issubset(rows):
            raise _common.refusal("sched", f"{label}: a scoreboards-only pin requires a pending row")
        if bars & exact:
            raise _common.refusal("sched", f"{label}: rows {sorted(bars & exact)[:8]} pin both their stall "
                                           "and their scoreboards; a row that pins both is a full pin")
        seed_rows = frozenset(seed_rows) - bars
        if not _takes_kwarg(engine, "bar_exact"):
            raise _common.refusal("sched",
                f"{label}: scoreboards-only pins need a scheduler whose fill_ladder supports bar_exact"
            )
    options = _fill_options(prune_stale=prune_stale, merge_opt=merge_opt, inserted_windows=inserted_windows,
                            rows=len(words), stall_floor=floor, stall_exact=exact, bar_exact=bars)
    original = reference_words if reference_words is not None else pre_edit_words
    ss = _sass_sched()
    # the kept-words path first: the edit's rows planned, ptxas's words kept on every other row. It walks
    # in a repair budget of its own, so a declined attempt leaves today's record every attempt it had
    from kerneltools.sassedit import kept_words as _kept_words
    declined = (_kept_words.NOT_ASKED if not kept_words else
                _kept_words.declines(mode, rows=rows, original=original, origins=origins, tiers=tiers,
                                     seed_rows=seed_rows, stall_floor=floor, raise_reference=raise_reference,
                                     stall_exact=exact, bar_exact=bars))
    path = {"why": declined}
    if declined is None:
        try:
            with ss.repair_walk_budget(REPAIR_WALK_BUDGET, REPAIR_OPTIONAL_BUDGET), _ENGINE_LOCK:
                kept, path = _kept_words.fill(
                    engine, words, rows, texts=texts, arch=arch, mode=fill_mode, origins=origins,
                    original=original, explicit_rows=explicit_rows, options=options,
                    raise_reference=raise_reference, yield_prefs=yield_prefs, label=label)
        except ss.RepairBudgetExceeded as e:
            kept, path = None, {"why": "the kept-words fill walked past its repair budget: %s" % e}
        if kept is not None:
            if outcome is not None:
                outcome.update(record_path=path, additive=False, forced=None)
            return kept, _kept_words.TIER
    if outcome is not None:
        outcome["record_path"] = {"path": "full record", **path}
    try:
        with ss.repair_walk_budget(REPAIR_WALK_BUDGET, REPAIR_OPTIONAL_BUDGET):
            eligible = exact
            promoted = frozenset()
            while True:
                if promoted:
                    # As with a round replaced by NOP pads, only the final fill may report its changes.
                    from kerneltools.sassedit import plan as _plan
                    marks = {k: _plan._fact_list_len(k) for k in (
                        "sched_raised", "sched_restalled", "sched_seed_kept", "sched_law_kept",
                        "sched_accepted", "sched_waived", "sched_forced")}
                fill = _PendingFill(
                    engine, words, rows, texts=texts, arch=arch, label=label, mode=fill_mode,
                    tiers=tiers, explicit_rows=explicit_rows, origins=origins,
                    reference_words=reference_words, copy_of=copy_of, options=options,
                    pristine_words=pristine_words, waive_floors=waive_floors,
                    pre_edit_words=pre_edit_words, raise_reference=raise_reference)
                fill.capture(os.environ.get("KBOX_SCHED_CAPTURE"))
                waive = None
                if pristine_words is not None:
                    def waive(failed, quiet=False, keep=True):
                        return fill.waive(sink=waived_sink, stores_private=inserted_stores_private,
                                          copy_of=copy_of, failed=failed, quiet=quiet, keep=keep,
                                          accept=accept_pairs)
                # the additive tier (minimal-pin keeping ptxas's SETs and waits) is judged by the waiver before
                # minimal-pin runs as without it and the ladder escalates, so a waivable additive result ships
                # rather than a renumbered one
                try:
                    fill.attempt(seed_rows, waive=waive, accept=accept_pairs)
                    # the last round asks for the seamed fill when the additive attempt left no record to judge
                    if fill.result is None and waive is not None:
                        waive(None)
                finally:
                    fill.cancel_beside()
                # Each pin can be promoted once and restored once. Every retry keeps all pins exact.
                if fill.result is None and eligible:
                    setters = _stall_only_set_to_wait(fill, words, eligible)
                    if setters:
                        eligible -= setters
                        promoted |= setters
                        words = [_ctrl.put(w, "stall", 2) if i in setters else w for i, w in enumerate(words)]
                        continue
                if fill.result is None and force_unproven:
                    fill.force(one_row=mode != HARDWARE_MODE)
                if fill.result is None:
                    break
                filled, tier = fill.filled_words(yield_prefs, wait_report)
                # The winning allocation may use different boards. The engine must judge the restored S1.
                restore = {i for i in promoted if not _set_to_wait_mask(filled, i)}
                if not restore:
                    break
                if fill.forced:
                    _session.emit("sched-forced-dropped: " + json.dumps(fill.forced, sort_keys=True))
                for key, length in marks.items():
                    _plan._fact_list_truncate(key, length)
                promoted -= restore
                words = [_ctrl.put(w, "stall", 1) if i in restore else w for i, w in enumerate(words)]
                if waived_sink is not None:
                    waived_sink.clear()
                if wait_report is not None:
                    wait_report.clear()
            fill.debug_log(os.environ.get("KBOX_SCHED_DEBUG"))
            if prune_stale and stale_report is not None:
                fill.report_stale(stale_report)
            if outcome is not None:
                outcome["additive"] = fill.result is not None and fill.additive
                outcome["forced"] = fill.forced
            if fill.result is not None:
                if mode == HARDWARE_MODE:
                    from kerneltools.sassedit import hardware as _hardware
                    filled = _hardware.lower(filled, rows, texts=texts, arch=arch, sm=sm, label=label,
                                             explicit_rows=explicit_rows | exact)
                for i in exact:
                    if any(_ctrl.get(words[i], field) != _ctrl.get(filled[i], field) for field in ("stall", "yield")):
                        raise _common.refusal("sched", f"{label}: fill changed the pinned stall or yield at row {i}")
                # the mirror: a PIN_BAR row keeps its barriers, and its waits may only grow (the fill adds a wait a
                # hazard needs, as on any pinned row)
                for i in bars:
                    pinned_wait, wait = _ctrl.get(words[i], "wait"), _ctrl.get(filled[i], "wait")
                    if (any(_ctrl.get(words[i], f) != _ctrl.get(filled[i], f) for f in ("wbar", "rbar"))
                            or pinned_wait & ~wait):
                        raise _common.refusal("sched", f"{label}: fill changed the pinned scoreboards at row {i}")
                return filled, tier
            fill.refuse(refusal_sink)
    except ss.RepairBudgetExceeded as e:
        raise _budget_refusal(e, label) from None


def _set_to_wait_mask(words: list[int], i: int) -> int:
    """Return the bits the next row waits on that row i sets."""
    if i + 1 >= len(words):
        return 0
    sets = (1 << _ctrl.get(words[i], "wbar")) | (1 << _ctrl.get(words[i], "rbar"))
    return sets & _ctrl.get(words[i + 1], "wait")


def _stall_only_set_to_wait(fill, words: list[int], exact) -> frozenset[int]:
    """The stall-only rows (``exact``, a bare {S1}) at stall 1 that some failed attempt of ``fill`` found setting a
    scoreboard the very next row waits on, the scheduler's S7 set-to-wait rule: with yield 1 the board shows only
    about 2 cycles after issue, so the setter needs stall 2 (sass_sched/README.md, "Silicon correctness
    constraint"). A scoreboard record keeps its consumer in ``i`` and its producer in ``j``."""
    out = set()
    for _tier, result in list(fill.rec_ref) + list(fill.rec_ladder):
        for inf in getattr(result, "infeasibilities", None) or ():
            if inf.rule != "scoreboard" or getattr(inf, "walk_rule", None) != "S7":
                continue
            producer, consumer = int(inf.j), int(inf.i)
            if producer in exact and consumer == producer + 1 and _ctrl.get(words[producer], "stall") == 1:
                out.add(producer)
    return frozenset(out)


def _or_failed(name: str, call):
    """``call()``, a fill_ladder answer ``(result, tier, failures)``. An optional attempt (the seed, the
    additive, reference and accept-rule fills: another attempt follows each) whose repair walks past its
    budget has failed, as after any other failure, so the attempts after it still run; only the last
    attempt, the reference-free ladder, refuses by name."""
    ss = _sass_sched()
    try:
        with ss.repair_optional_attempt():
            return call()
    except ss.RepairBudgetExceeded as e:
        return None, None, [(name, [e.failure()])]


def is_budget_refusal(e: BaseException) -> bool:
    """Whether ``e`` is the sched refusal of a fill whose repair walked past its budget
    (_budget_refusal): a caller that reads a failed fill as data passes it on instead."""
    return getattr(e, "repair_walk_budget", None) is not None


#: Rows one stall repair (predict_stall.repair_schedule) inside a patch's fill may walk before the
#: fill refuses (repair_parts.walk_budget). Rows, not seconds, so the refusal does not depend on load.
#: Measured with the native walk: the largest call of the z0, ld3, z4 and epi patches walks
#: 105,533 rows, about 4 s; s1 with its jump table dropped walks 5.3 M rows in its first call (about
#: 190 s), so the budget has 19 times the fixtures' headroom and ends s1's call at about 70 s.
REPAIR_WALK_BUDGET = 2_000_000
#: Rows one repair call of an optional attempt (the seed, a pruned or additive attempt, the reference
#: and accept-rule fills: another attempt follows each) may walk, about five times the largest
#: fixture call. The first optional attempt past it spends the fill's optional budget, and every later
#: optional attempt then fails at its entry. Both budgets are per repair call, and nothing caps a
#: fill's total: one fill_partial makes several repair calls (its solve's and the constrained one),
#: the attempt that spends goes on to its own unpruned retry, and each tier's plain attempt gets the
#: full budget. That is accepted because rows per call keep a refusal the same under any load and
#: fork, and the ladder's attempts are a fixed, short list, so the total is bounded, if loosely.
REPAIR_OPTIONAL_BUDGET = REPAIR_WALK_BUDGET // 4


def _budget_refusal(e, label: str) -> ValueError:
    """The ``sched`` refusal of a fill whose repair walked past REPAIR_WALK_BUDGET: what made the
    kernel's graph dear (the repair's counts and this kernel's dropped jump tables) and a route."""
    drop = _LANDINGS_DROPPED.get()
    words = [f"{label}: cannot schedule inserted instruction(s): {e}.", *_dropped_words(drop)]
    if drop is None or drop.added_row is None:  # else _dropped_words named the route
        words.append("Route: give every row the patch adds its own whole control (a span such as "
                     "{S2 W- R- B-} on each __sass__ row; {S2} alone leaves W, R and B to the "
                     "scheduler), so no row waits for the scheduler: the fill then keeps "
                     "every stall as written and skips the whole-kernel solve whose repair ran past "
                     "the budget." if not e.facts.get("constrained") else
                     "No route the tool offers makes this walk cheaper: it is the repair over the "
                     "compiler's own stalls, which walks the whole kernel's control flow whatever the "
                     "patch holds.")
    facts = {"walked": e.walked, "limit": e.limit, "rounds": e.rounds, **e.facts,
             "landings_dropped": None if drop is None else drop.why,
             "added_control_row": None if drop is None else drop.added_row}
    _session.note("repair_walk_budget", facts)
    exc = _common.refusal("sched", " ".join(words))
    exc.repair_walk_budget = facts  # type: ignore[attr-defined]
    return exc


def _dropped_words(drop) -> list:
    """The sentences that name a kernel's dropped jump tables (``drop``, _LANDINGS_DROPPED's
    landings.Dropped) and, when a control row the patch added dropped them, the route; [] for None.
    The budget refusal gives them, and so does a pin-plan refusal (_PendingFill.refuse), because the
    branches a dropped table leaves opaque can also make the barrier plan fall back."""
    if drop is None:
        return []
    words = ["The kernel's jump tables were dropped, so the walk treats their branches as landing "
             f"anywhere: {drop.why}."]
    if drop.added_row is not None:
        words.append(f"Route: write the block without branches of its own (row {drop.added_row} of "
                     "the patched kernel, counted from 0, is one). A control row a patch adds keeps "
                     "the tables only inside a closed region added before the kernel's first row, and "
                     "a kernel that keeps its tables has far fewer backward edges for the walk to "
                     "settle.")
    return words


def _fill_tiers(tiers, label):
    if tiers is None:
        return None
    tiers = tuple(tiers)
    lo = (SCHED_LADDER_TIERS.index(tiers[0]) if tiers and tiers[0] in SCHED_LADDER_TIERS else -1)
    if not tiers or lo < 0 or tiers != SCHED_LADDER_TIERS[lo:lo + len(tiers)]:
        raise ValueError(
            f"{label}: scheduling tiers {tiers} must be a non-empty "
            f"contiguous slice of {SCHED_LADDER_TIERS} "
            f"(use --sched-min-tier/--sched-max-tier)"
        )
    return tiers


def _freed_rows(words, rows, origins, pre_edit) -> frozenset:
    """The pending ``rows`` whose word, instruction and control, is still the pre-edit word at
    their origin, apart from the operand-reuse bits, which is what a recipe's ``schedule: true``
    leaves (ktime's repair and reschedule). The reuse bits are left out because ktime's emitter clears
    a kernel row's .reuse flags (``clear_reuse``) and frees the same row, and that row's stall is
    still the compiler's. Empty without origins or a
    pre-edit program to read them against."""
    if origins is None or pre_edit is None or len(origins) != len(words):
        return frozenset()
    keep = ~_ctrl.REUSE_MASK
    out = set()
    for i in rows:
        a = None if origins[i] in (None, "new") else _project._parse_map_uint(origins[i], 32)
        if (a is not None and a % 16 == 0 and a // 16 < len(pre_edit)
                and words[i] & keep == pre_edit[a // 16] & keep):
            out.add(i)
    return frozenset(out)


def _fill_options(*, prune_stale, merge_opt, inserted_windows, rows, stall_floor=frozenset(),
                  stall_exact=frozenset(), bar_exact=frozenset()) -> dict:
    kw = {name: True for on, name in ((prune_stale, "prune_stale"), (merge_opt, "merge_opt"),
                                      (inserted_windows, "inserted_windows")) if on}
    if prune_stale and _spec_enabled(rows):
        # each tier's unpruned retry starts beside its pruned fill
        kw["speculate"] = True
    if stall_floor:
        kw["stall_floor"] = frozenset(stall_floor)
    if stall_exact:
        kw["stall_exact"] = frozenset(stall_exact)
    if bar_exact:
        kw["bar_exact"] = frozenset(bar_exact)
    return kw


def law_kept_lines(pairs, where=""):
    """The lines that report a fill's law_kept ``pairs``: the compiler words kept below the law, which may be
    law bugs, apart from the pairs the unproven-reach rule kept. ``where``: " in <kernel>", or empty."""
    def rows(xs):
        return ", ".join("row %d->%d at %s (law %s)" % (x["producer"], x["consumer"], x["spacing"],
                                                        x["law"]) for x in xs[:8]) + (
            ", ..." if len(xs) > 8 else "")
    reach = [x for x in pairs if x.get("rule") == UNPROVEN_REACH]
    law = [x for x in pairs if x.get("rule") != UNPROVEN_REACH]
    out = []
    if law:
        out.append("kept %d compiler word pair(s)%s below the timing law, as NVIDIA wrote them "
                   "(possible law bugs): %s" % (len(law), where, rows(law)))
    if reach:
        out.append("kept %d pair(s)%s at NVIDIA's spacing, as main does: the scheduler could not "
                   "prove their windows NVIDIA's own and could not raise them to the law: %s"
                   % (len(reach), where, rows(reach)))
    return out


# law_kept's "rule" for a pair the unproven-reach rule kept (sass_sched.results.UNPROVEN_REACH)
UNPROVEN_REACH = "unproven-reach"


def _fill_reference(texts, his, origins, free, explicit_rows, reference_words, cache=None):
    """The pre-edit kernel as fill evidence: kept rows neither freed nor pinned, at their original
    addresses. Unknown pairs then inherit ptxas's spacing instead of the rootmax floor (sm_89 fp8_gemv:
    a WAR floor of 20 where ptxas emitted 2). ``cache``: the fill's waiver cache, where the reach is kept
    (_kept_reach). With ``reference_words``, a fourth element holds:

    - "original": the whole pre-edit program's scheduler texts, row q at pc 16 * q, and
      "origin": each edited row's pre-edit row, None for a row the edit added (_origin_rows),
      which rule (b)'s test reads (sass_sched.cfg.control_flow_change); both are left out when an
      origin names no pre-edit row;
    - "edited": each reference row's edited row, the edit's own correspondence, unfiltered;
    - "held": the reference rows a run of the pre-edit kernel reaches;
    - "held_if_returns": those it reaches if every call that may return does;
    - "held_past_traps": those it reaches if every trap resumes as well;
    - "rows": "edited" on "held", None elsewhere, the only rows the window vouch reads as a
      window's own (sass_sched.vouch).

    By the narrow form of the reach rule, a pair whose window is NVIDIA's own word for
    word on the looser rows, and which only the reach stands against, keeps NVIDIA's spacing when
    no raise to its floor fits, and only while the edit leaves the program's control flow as it
    was (vouch.drop_vouched's reach_kept). The scheduler derives every looser map from "edited",
    so none can name a row the edit's correspondence does not, and reads "original" and "origin"
    only when they agree with it. A row behind a branch over it is held by none."""
    n = len(his)
    if origins is None or len(origins) != n:
        return None
    ref_rows = [
        (i, _project._parse_map_uint(origins[i], 32))
        for i in range(n)
        if origins[i] != "new" and i not in free
        and i not in explicit_rows
    ]
    ref_rows = [(i, a) for i, a in ref_rows if a is not None]
    # each program in its own frame; a kept row the edit changed is left out
    ref_texts = _text._targets_at(texts, [i for i, _ in ref_rows], [a for _, a in ref_rows])
    if reference_words is not None:
        orig = _text._sched_texts(reference_words)

        def as_original(k, i, a):
            # the row as the original spells it at pc a, else None. A MOV above a CALL whose literal
            # only looks like a moved return bake (a data MOV the edit left as it was) stays as written
            want = orig[a // 16] if a % 16 == 0 and a // 16 < len(orig) else None
            if ref_texts[k] == want or (texts[i] == want and _text._return_literals_at(texts, i, a) == ref_texts[k]):
                return want
            return None
        kept = [(k, as_original(k, i, a)) for k, (i, a) in enumerate(ref_rows)]
        ref_rows = [ref_rows[k] for k, t in kept if t is not None]
        ref_texts = [t for _k, t in kept if t is not None]
    if not ref_rows:
        return None
    reference = (ref_texts, [his[i] for i, _ in ref_rows], [a for _, a in ref_rows])
    if reference_words is None:
        return reference
    maps = []
    for kw in ({}, {"calls_return": True}, {"calls_return": True, "traps_resume": True}):
        # each looser walk only when the one before leaves a reference row out
        reach = (maps[-1] if maps and all(a // 16 in maps[-1] for _i, a in ref_rows)
                 else _original_reach(orig, texts, origins, **kw) if kw
                 else _kept_reach(orig, texts, origins, cache))
        maps.append(reach)
    held = [[q for q, (_i, a) in enumerate(ref_rows) if a // 16 in reach] for reach in maps]
    rows = _origin_rows(origins, len(orig))
    return reference + ({"rows": [i if a // 16 in maps[0] else None for i, a in ref_rows],
                         "edited": [i for i, _a in ref_rows], "held": held[0],
                         "held_if_returns": held[1], "held_past_traps": held[2],
                         **({"original": list(orig), "origin": rows} if rows is not None else {})},)


def _origin_rows(origins, n_orig):
    """Each edited row's pre-edit row (its origin pc over 16), None for a row the edit added
    ("new"); None when an origin names no row of the ``n_orig`` pre-edit rows."""
    out = []
    for o in origins:
        if o == "new":
            out.append(None)
            continue
        pc = _project._parse_map_uint(o, 32)
        if pc is None or pc % 16 or not 0 <= pc // 16 < n_orig:
            return None
        out.append(pc // 16)
    return out


def audit_owner(words, origins, input_words, *, sm, later_rows=frozenset()):
    """The mixed mode's labeller (sass_sched/ownership.py) for an exact build's audit records, which are
    dicts: "compiled" when a finding is a straight-line window of ``input_words``' own rows, bit for
    bit, with the program's control flow kept, else "yours". ``input_words`` is the kernel whose pcs
    the origins are (plan._origin_kernel_words). The sched-audit line counts the "compiled" ones
    (noppad.audit_line).

    ``words`` are the words the audit judged, and a window holding a row whose word may still change
    before it ships is "yours" too, because that row would then not be the input's: a row with a .reuse
    flag, which plan._clear_stale_reuse may clear (and a cleared flag can move an MMA floor), and the
    caller's ``later_rows``, such as the raw stall-0 rows that ship stall 0, not the stall 1 the audit
    judged. A kernel the labeller cannot read labels every finding "yours"."""
    from types import SimpleNamespace
    try:
        from sass_sched import ownership
        origin = _origin_rows(origins, len(input_words))
        if origin is None:
            return lambda rec: "yours"
        label = ownership.labeller(_text._sched_texts(list(words), sm), list(words),
                                   (_text._sched_texts(list(input_words), sm), list(input_words)),
                                   origin, arch=_sched_arch_for_sm(sm), lepc=SCHED_LEPC)
    except (Exception, SystemExit):  # noqa: BLE001 - what cannot be read is the edit's, never a failed build
        return lambda rec: "yours"
    words = list(words)
    keys = ("rule", "i", "j", "achieved", "reg")

    def owner(rec):
        i, j = rec.get("i"), rec.get("j")
        if not (isinstance(i, int) and isinstance(j, int) and 0 <= i <= j < len(words)) or any(
                k in later_rows or _ctrl.get(words[k], "reuse") for k in range(i, j + 1)):
            return "yours"
        return label(SimpleNamespace(**{k: rec.get(k) for k in keys}))
    return owner


def _control_flow_change(orig, texts, addrs, origins, arch, engine=None):
    """sass_sched.cfg.control_flow_change of the edit from the pre-edit scheduler texts ``orig`` to
    ``texts`` at ``addrs``, both in SCHED_LEPC's spelling, through ``origins``: None when it leaves
    the program's control flow as it was, else what it changed or may have changed (rule (b),
    CFG.md "Rows the reach cannot prove"). ``arch``: the kernel's arch. ``engine``: the sass_sched
    engine whose fill the waiver judges. The test runs through it (Scheduler.control_flow_change),
    so it reads every row's registers with the engine's register reader, as the vouch does inside
    the fill. Outside the engine the default reader once guessed
    an ALD that the engine reads, so the two disagreed. An engine without that method, such as a
    test's stand-in, and no engine at all leave the test to the default reader. Fails closed: an
    origin that names no pre-edit row, or a test that cannot run, is a change."""
    rows = _origin_rows(origins, len(orig))
    if rows is None:
        return "an edited row's origin names no row of the original"
    try:
        ask = getattr(engine, "control_flow_change", None) if engine is not None else None
        if ask is not None:
            return ask(orig, texts, rows, after_addrs=list(addrs), lepc=SCHED_LEPC)
        from sass_sched import cfg as _scfg
        return _scfg.control_flow_change(orig, texts, rows, after_addrs=list(addrs),
                                         lepc=SCHED_LEPC, arch=arch)
    except Exception as e:  # noqa: BLE001 -- fail closed: the flow may have changed
        return "the control flow cannot be compared (%s)" % type(e).__name__


def _original_reach(orig, texts, origins, calls_return=False, traps_resume=False):
    """The pre-edit rows a run from its entry reaches if every proven system call returns
    (sass_sched.cfg.reachable_rows, the scheduler's texts in SCHED_LEPC's spelling), its jump tables
    targeting the rows the edited kernel's proven ones target; none when sass_sched cannot say.
    ``calls_return``, ``traps_resume``: reachable_rows' (a call returns only when its callee may)."""
    try:
        from sass_sched import cfg as _scfg
        from kerneltools.sassedit.sched_waiver import _pristine_landings
        pcs = [None if o == "new" else _project._parse_map_uint(o, 32) for o in origins]
        addrs = [16 * q for q in range(len(orig))]
        with _scfg.jump_table_landings(
                _pristine_landings(texts, [16 * i for i in range(len(texts))], pcs), orig):
            return _scfg.reachable_rows(orig, addrs, lepc=SCHED_LEPC, calls_return=calls_return,
                                        traps_resume=traps_resume)
    except Exception:  # noqa: BLE001 -- fail closed: no row is evidence
        return frozenset()


def _kept_reach(orig, texts, origins, cache=None):
    """``_original_reach(orig, texts, origins)``, kept in ``cache``, a fill's waiver cache (its texts and
    origins are fixed), by the original's texts: the fill's reference, the accept rule and the waiver's
    unproven floor pairs each ask it (s1: about 0.6 s a time). An empty answer, which a walk that could not
    run gives, is never kept, nor one found while a system-call proof raised, which may have cut it short
    (sass_sched.cfg.proofs_raised)."""
    if cache is None:
        return _original_reach(orig, texts, origins)
    key = ("original reach", tuple(orig))
    got = cache.get(key)
    if got is None:
        try:
            from sass_sched import cfg as _scfg
        except ImportError:
            return frozenset()      # as _original_reach answers without the scheduler
        raised = _scfg.proofs_raised()
        got = _original_reach(orig, texts, origins)
        if got and _scfg.proofs_raised() == raised:
            cache[key] = got
    return got


def _ladder_cap_note(tiers) -> str:
    if tiers is None or tuple(tiers) == SCHED_LADDER_TIERS:
        return ""
    lo = SCHED_LADDER_TIERS.index(tiers[0])
    shallower = SCHED_LADDER_TIERS[:lo]
    deeper = SCHED_LADDER_TIERS[lo + len(tiers):]
    parts = []
    if deeper:
        parts.append(
            f"the ladder was capped at --sched-max-tier {tiers[-1]} — the "
            f"deeper tier(s) {', '.join(deeper)} did not run. Raise the cap "
            "(they regenerate scoreboard SETs kernel-wide) or pin the rows "
            "with explicit control words"
        )
    if shallower:
        parts.append(
            f"the ladder started at --sched-min-tier {tiers[0]} — the "
            f"shallower tier(s) {', '.join(shallower)} did not run, and one "
            "of them may well take this edit. Lower the start to let them try"
        )
    return "; " + "; ".join(parts)


def _labels_findings(mode) -> bool:
    """Whether ``mode``'s preset labels each finding "yours" or "compiled" (``Preset.compiled``, the
    mixed mode), which is what _PendingFill._owner asks before it builds a labeller."""
    try:
        return bool(_presets.parse(mode).preset.compiled)
    except Exception:
        return False


#: What a refusal that quotes the ladder's own messages adds under a preset that labels findings.
UNLABELLED = ("; under %s this message does not say whose each finding is, yours or compiled, so read none "
              "of its findings as ptxas's own.")


def note_fill(result, label) -> None:
    """Note what a fill ``result`` did to untouched rows (``label``'s kernel): the stalls it raised to cover a
    floor, and the compiler's words it kept below the timing law."""
    raised = list(getattr(result, "raised", None) or []) if result is not None else []
    if raised:
        _session.note_append("sched_raised", {
            "label": label, "kernel": _label_kernel(label),
            "rows": [list(r) for r in raised]})
        # the line names its kernel, as resize.py's does: ktime takes a raise only for the kernel
        # it edited, and nothing else the apply prints says which kernels it scheduled.
        # It lists every row it names, because ktime's identity gate refuses a line that names
        # more rows than it lists
        _session.emit("raised the stall of %d untouched row(s) in %r to cover a floor: %s"
              % (len(raised), _label_kernel(label),
                 ", ".join("row %d %d->%d" % tuple(r) for r in raised)))
    # compiler words kept below the timing law are never kept silently: those the law may
    # misjudge, and the pairs the unproven-reach rule keeps
    kept = list(getattr(result, "law_kept", None) or []) if result is not None else []
    if kept:
        _session.note_append("sched_law_kept", {
            "label": label, "kernel": _label_kernel(label),
            "pairs": [dict(x) for x in kept]})
        for line in law_kept_lines(kept):
            _session.emit(line)


class _PendingFill:
    def __init__(self, engine, words, rows, *, texts, arch, label, mode, tiers,
                 explicit_rows, origins, reference_words, options, copy_of=None,
                 pristine_words=None, waive_floors=False, pre_edit_words=None, raise_reference=True):
        self.engine, self.words, self.texts = engine, words, texts
        self.raise_ok = raise_reference
        self.arch, self.label, self.mode, self.tiers = arch, label, mode, tiers
        self.explicit_rows, self.origins = explicit_rows, origins
        self.reference_words = reference_words
        # the words the mixed mode's labels compare each row with (_owner): the reference, or else the
        # pre-edit kernel. Neither is proven to be ptxas's own here, so "compiled" means unchanged from it
        self.compiled_words = reference_words if reference_words is not None else pre_edit_words
        self.stale_kw = options
        n = len(words)
        self.free = set(rows)
        self.his = [word >> 64 for word in words]
        self.addrs = [16 * idx for idx in range(n)]
        # the cache the waiver's rounds share (sched_waiver._waive_pristine's), which reads only what the
        # fill fixes; the reference's reach of the original is kept there first
        self._wcache: dict = {}
        self.reference = _fill_reference(
            texts, self.his, origins, self.free, explicit_rows,
            reference_words if reference_words is not None else pre_edit_words, cache=self._wcache)
        # ptxas's program, so an edited row's old SET is never read as a producer (wait_keep)
        ptxas = _ptxas_of(texts, origins, reference_words, copy_of)
        self.ptxas_kw = _ptxas_kw(engine, ptxas) if ptxas is not None else {}
        # The additive tier (sass_sched's fill_ladder ``additive``): minimal-pin keeping ptxas's SETs and
        # waits, which leaves ptxas's own strict-lint records to the waiver, so it runs only with the
        # waiver armed. It reads ptxas's program from the reference words, else from the pristine words
        # the waiver reads (the same pre-edit words; ktime arms the waiver without reference words).
        # Every other attempt runs as without it.
        self.add_kw = None
        if pristine_words is not None and _takes_kwarg(engine, "additive"):
            p_add = ptxas if ptxas is not None else _ptxas_of(texts, origins, pristine_words, copy_of)
            pk = _ptxas_kw(engine, p_add) if p_add is not None else {}
            if pk:
                self.add_kw = dict(pk, additive=True, additive_fallback=False)
        # the reference feeds minimal-pin only: a reference-assisted full-refill on sm_89 fp8_gemv passed
        # the model verifiers and failed the GPU compare (max_abs_diff 0.315)
        if tiers is not None and "minimal-pin" not in tiers:
            self.reference = None
        # the failed tiers' results
        self.rec_ref: list = []
        self.rec_ladder: list = []
        # the additive attempt's failed results, which only force reads: the refusal and the
        # waiver's last round judge the reference's and the ladder's, as before
        self.rec_add: list = []
        self.ladder_kw = {} if tiers is None else {"tiers": tiers}
        self.result, self.tier, self.failures = None, None, []
        self.kept_seed: frozenset[int] = frozenset()
        # the result that ships is the additive tier's; its attempts' failures, for the debug log
        self.additive = False
        # the kernel force shipped this fill for, as its sched-forced line names it (force), or None
        self.forced = None
        # the accept rule's first fill won (waive), wherever it ran: its words are not the additive tier's
        self._seamed_won = False
        self.add_failures: list = []
        self.kept_tiers: list = []
        # the failed results the waiver has judged already
        self.judged: list = []
        # the later fills forked beside the additive attempt (_FillBeside), by name
        self.beside: dict = {}
        # the waiver's inputs every round judges by (the pre-edit words, and whether it judges floor
        # pairs) and its pristine side, started beside them (sched_waiver.warm_side)
        self.pristine_words, self.floors = pristine_words, waive_floors
        self.warm = None

    def capture(self, cap) -> None:
        # KBOX_SCHED_CAPTURE: the fill-identity tests' seam, one JSON line of engine inputs per fill,
        # with the LEPC spelling the fills declare (None when the engine takes none)
        if not cap:
            return
        reference, tiers = self.reference, self.tiers
        with open(cap, "a") as _cf:
            _cf.write(json.dumps({
                "arch": self.arch, "mode": self.mode, "texts": self.texts,
                "his": self.his, "words": self.words, "addrs": self.addrs,
                "free": sorted(self.free), "explicit": sorted(self.explicit_rows),
                "reference": list(reference) if reference else None,
                "tiers": list(tiers) if tiers is not None else None,
                "lepc": _lepc_kw(self.engine).get("lepc"),
            }) + "\n")

    def _ladder_call(self):
        """The reference-free ladder's fill call: ``(args, kw)`` as _fill_ladder passes them on."""
        return ((self.texts, self.his, self.addrs),
                {**_lepc_kw(self.engine), "free": self.free, "explicit_pin": self.explicit_rows,
                 **self.ladder_kw, **self.stale_kw, **self.ptxas_kw})

    def attempt(self, seed_rows, waive=None, accept=False) -> None:
        """The seeds as written, the reference's minimal-pin, then the ladder; the reference-free ladder
        starts beside them when the kernel speculates (_spec_enabled). With the waiver armed
        (``waive(failed)``), each minimal-pin attempt runs the additive tier first and the waiver judges
        its failure before the attempt runs as without it, so nothing that passed without it escalates.
        ``accept``: the waiver runs the accept rule, so the additive attempt's failure asks for the seamed
        fill and then the reference attempt; both start beside it too (_FillBeside), from
        ACCEPT_BESIDE_MIN_ROWS rows where the ladder needs SPEC_MIN_ROWS. A waiver that judges
        floor pairs reads the pristine side, which starts beside them too (sched_waiver.warm_side). What
        they leave unasked runs on until cancel_beside."""
        seed = frozenset(seed_rows) & self.free
        with _ENGINE_LOCK:
            # the later kernels' children first, so the memory admission counts them before these forks
            _fire_starter()
            later = [("ladder", self._ladder_call())] if self.reference is not None else []
            if accept and waive is not None and self.reference is not None and self.add_kw is not None:
                later += [("seamed", self._seamed_call()), ("reference", self._reference_call())]
            # one verifier identity for the fills forked here, named at the first that needs it: each
            # check costs tens of ms in a serve, and every take of an answer checks again (_FillBeside)
            forked_identity = _first_answer(share_identity)
            for name, call in later:
                if call is not None:
                    # forked in the budget scope the call is asked in: the seamed and reference fills
                    # are optional attempts (_or_failed), so their keys match only there
                    with _sass_sched().repair_optional_attempt(name != "ladder"):
                        self.beside[name] = _FillBeside(
                            self.engine, *call, len(self.words), forked_identity,
                            min_rows=None if name == "ladder" else ACCEPT_BESIDE_MIN_ROWS)
            if self.floors and waive is not None and self.pristine_words is not None:
                # after the fills, so the memory admission counts them first
                # now, not at the first failed attempt: the waiver reads the side within 1 s of that
                self.warm = _waiver.warm_side(self.engine, self.arch, self.texts, self.addrs,
                                              self.origins, self.pristine_words)
            # not exact: its fill is the predictor, and the read-only audit judges it
            if seed and self.mode != "exact" and (self.tiers is None or "minimal-pin" in self.tiers):
                self._seed_attempt(seed, waive)
            if self.result is None and self.reference is not None:
                if self.add_kw is not None and waive is not None:
                    self._additive_attempt(waive)
                if self.result is None:
                    self._reference_attempt()
            if self.result is None:
                rec: list = []
                result, tier, f2 = self._beside_fill("ladder", self._ladder_call(), rec)
                self.result, self.tier = result, tier
                self.rec_ladder.extend(rec)
                self.failures = [(t + "+reference", m) for t, m in self.failures] + f2
        if self.result is not None:
            self.cancel_beside()

    def cancel_beside(self) -> None:
        """Kill the forked fills nobody asked for: the result is in, or the fill ended."""
        for ahead in self.beside.values():
            ahead.cancel()
        self.beside.clear()
        if self.warm is not None:
            self.warm.cancel()
            self.warm = None

    def _seed_attempt(self, seed, waive=None) -> None:
        # a failed seed never joins the refusal. With the waiver armed the additive tier goes first, and
        # the waiver judges its failed fill quietly and ships it when it waives every blocker; else the
        # seed's fill runs as without it
        engine, his = self.engine, self.his
        raise_kw = {"raise_reference": True} if self.reference is not None and self.raise_ok else {}

        def raised(r):
            return bool(list(getattr(r, "raised", None) or []))

        def run(kw):
            rec: list = []
            r, t, f = _or_failed("minimal-pin+seed", lambda: _fill_ladder(
                engine, self.texts, his, self.addrs, free=self.free - seed,
                explicit_pin=self.explicit_rows | seed, reference=self.reference,
                tiers=("minimal-pin",), **raise_kw, **self.stale_kw, **kw, failed_results=rec))
            return r, t, rec, list(f or ())

        r0 = t0 = None
        additive = False
        add_f: list = []
        if self.add_kw is not None and waive is not None:
            r0, t0, rec, add_f = run(self.add_kw)
            # every candidate the waiver may pass, in the ladder's order: a pruned (+stale) fill whose
            # only blocker is ptxas's own pair comes before the unpruned retry
            cands = [x for x in rec if not raised(x[1])]
            if r0 is None and cands:
                got = waive(cands, quiet=True)
                if got is not None:
                    r0, t0 = got
            if r0 is not None and raised(r0):
                r0 = None
            additive = r0 is not None
        f0 = add_f
        if r0 is None:
            r0, t0, _rec, f0 = run(self.ptxas_kw)
        if r0 is None or raised(r0):
            return
        self.additive = additive
        self.result, self.tier = r0, t0
        # the shipped attempt's retries (+stale) are this fill's, and the debug log lists the additive
        # attempt a plain seed fell back from
        self.failures = f0
        if not additive:
            self.add_failures = add_f
        # the engine may add a wait to a pinned row: only an exact compiler word counts as kept
        cmask = _ctrl.CTRL_MASK >> 64
        out0 = r0.packed_his(his)
        kept = [i for i in sorted(seed) if (out0[i] & cmask) == (his[i] & cmask)]
        if kept:
            _session.note_append("sched_seed_kept", {
                "label": self.label, "kernel": _label_kernel(self.label),
                "rows": kept})
        self.kept_seed = seed
        # its law_kept (compiler words and the unproven-reach rule) is noted as every other attempt's is
        self._note_raised()

    def _additive_attempt(self, waive) -> None:
        # the reference's minimal-pin in the additive tier; the waiver judges a failure before the
        # reference attempt runs as without it (sass_sched.ptxas_records)
        rec: list = []
        result, tier, failures = _or_failed("minimal-pin+additive", lambda: _fill_ladder(
            self.engine, self.texts, self.his, self.addrs, free=self.free,
            explicit_pin=self.explicit_rows, reference=self.reference,
            tiers=("minimal-pin",), raise_reference=self.raise_ok, **self.stale_kw,
            failed_results=rec, **self.add_kw))
        self.add_failures = list(failures)
        self.rec_add.extend(rec)
        if result is not None:
            self.result, self.tier = result, tier
            self._note_raised()
        elif rec:
            # a kept verdict here is not the refusal's: the fill falls back to main's path, whose records
            # refuse if it fails too
            waive(rec, keep=False)
        if self.result is not None:
            # shipped: its retries (+stale) are this fill's, as the reference attempt's are. The accept
            # rule's first fill may have won inside this round's waiver, and its words are not additive
            self.additive, self.failures = not self._seamed_won, list(failures)

    def _reference_call(self):
        """The reference attempt's fill call, ``(args, kw)``: untouched compiler rows may have their
        stall raised, never lowered, and explicit rows stay exact."""
        return ((self.texts, self.his, self.addrs),
                dict(free=self.free, explicit_pin=self.explicit_rows, reference=self.reference,
                     tiers=("minimal-pin",), raise_reference=self.raise_ok, **self.stale_kw,
                     **self.ptxas_kw))

    def _beside_fill(self, name, call, sink):
        """The fill ``call`` (``(args, kw)``), from its child when it was forked beside (_FillBeside)."""
        args, kw = call
        ahead = self.beside.pop(name, None)
        if ahead is not None:
            return ahead.fill(args, kw, sink)
        return _fill_ladder(self.engine, *args, failed_results=sink, **kw)

    def _reference_attempt(self) -> None:
        # the reference-free ladder still follows this attempt, so it is optional too
        result, tier, failures = _or_failed("minimal-pin", lambda: self._beside_fill(
            "reference", self._reference_call(), self.rec_ref))
        self.result, self.tier, self.failures = result, tier, failures
        self._note_raised()

    def _note_raised(self) -> None:
        note_fill(self.result, self.label)

    def waive(self, *, sink, stores_private, copy_of, failed=None, quiet=False, keep=True,
              accept=False):
        """Judge failed results with the pristine waiver, the ladder's own order (reference attempts
        first). ``failed`` is one round (the reference's minimal-pin, before the ladder escalates);
        None is the last round, every failed result not judged yet, and it notes why the waiver
        kept each judged tier when none was waived. ``quiet`` judges a seed's fill: the (result,
        tier) it waives is returned, not taken, and nothing about it is kept for the refusal. ``keep``
        False keeps nothing for the refusal either (the additive attempt's round). ``accept``:
        judge what the waiver did not pass with accept_pair (inline SASS's default route)."""
        kw = dict(sink=sink, stores_private=stores_private, copy_of=copy_of)
        if quiet:
            return self._waive_round(list(failed), None, accept, **kw)
        if accept and not getattr(self, "_seamed", False):
            # once: the compiler's words stay on every row away from the patched rows, and the pairs
            # that leaves below a floor are judged as its own. Any other outcome falls through
            self._seamed = True
            won = self._accept_seamed(**kw)
            if won is not None:
                self.result, self.tier = won
                self._seamed_won = True
                self._note_raised()
                return
        last = failed is None
        if last:
            failed = [x for x in [(t, r) for t, r in self.rec_ref] + self.rec_ladder
                      if not any(x[1] is y[1] for y in self.judged)]
        self.judged.extend(failed)
        waived = None
        if failed:
            waived = self._waive_round(failed, self.kept_tiers if keep else None, accept, **kw)
        if waived is None and last and accept:
            waived = self._accept_refill(**kw)
        if waived is not None:
            self.result, self.tier = waived
            # a failed reference attempt carries its raises too, and they ship with the waived words
            self._note_raised()
        elif last and self.kept_tiers:
            _session.note_append("sched_waiver_kept", {
                "label": self.label, "kernel": _label_kernel(self.label),
                "tiers": list(self.kept_tiers)})

    def force(self, one_row: bool = True) -> None:
        """FORCE: ship the first failed minimal-pin result whose every blocker is the barrier
        walk's record of a pair of the compiler's own rows, or of one compiler row of a form
        sched_waiver names, as it is (sched_waiver.force_scan), in the order the fill tried
        them (the additive attempt, the reference attempt, the ladder). The pairs are noted
        ``sched_forced`` and printed on a ``sched-forced:`` line, which ktime reads; when a blocker is
        anything else nothing ships, and the fill refuses as it would without the flag, with why
        force shipped nothing noted ``sched_force_declined`` and printed on a
        ``sched-force-declined:`` line, which ktime puts in its refusal. ``one_row`` False ships no
        record of one row: the hardware mode lowers the words after this check, and its lowering
        may shorten a row's stall."""
        if self.origins:
            failed = (list(self.rec_add) + [(t + "+reference", r) for t, r in self.rec_ref]
                      + self.rec_ladder)
            # the original's words judge a record of one row of a named form; a row that
            # copies another (ktime's dual copy) is ktime's, so no copy map is passed
            ctx = None
            if one_row and all(isinstance(o, str) for o in self.origins):
                ctx = _waiver.OneRowContext(
                    texts=self.texts, his=self.his, free=self.free,
                    ptxas=_ptxas_of(self.texts, self.origins, self.pristine_words),
                    late_why=_waiver.late_read_check(self.texts, self.his, self.addrs,
                                                     self.origins, self.pristine_words,
                                                     arch=self.arch))
            got, why = _waiver.force_scan(failed, origins=self.origins, one_row=ctx)
        else:
            got, why = None, ("the program's rows have no recorded origins, so no pair of them can "
                              "be judged the compiler's")
        if got is None:
            declined = {"label": self.label, "kernel": _label_kernel(self.label), "why": why}
            _session.note_append("sched_force_declined", declined)
            _session.emit("sched-force-declined: " + json.dumps(declined, sort_keys=True))
            return
        self.result, name, pairs = got
        # the tier every reader knows (minimal-pin), and whether the words are the additive attempt's
        self.tier = name.split("+")[0]
        self.additive = any(self.result is r for _, r in self.rec_add)
        record = {"label": self.label, "kernel": _label_kernel(self.label), "tier": self.tier,
                  "pairs": pairs}
        _session.note_append("sched_forced", record)
        _session.emit("sched-forced: " + json.dumps(record, sort_keys=True))
        self.forced = {"label": record["label"], "kernel": record["kernel"]}
        self._note_raised()

    def _waive_round(self, failed, kept_out, accept, **kw):
        """One waiver round (sched_waiver._waive_pristine) over ``failed``, with this fill's inputs and
        the cache every round shares; ``kw`` is the caller's sink, stores_private and copy_of."""
        return _waiver._waive_pristine(
            self.engine, failed, texts=self.texts, his=self.his, addrs=self.addrs, origins=self.origins,
            free=self.free, explicit=self.explicit_rows, pristine_words=self.pristine_words,
            arch=self.arch, label=self.label, floors=self.floors, kept_out=kept_out, note_kept=False,
            accept=accept, cache=self._wcache, **kw)

    def _seamed_call(self):
        """The accept rule's first fill call, ``(args, kw)``: every row more than ``ACCEPT_SEAM_ROWS``
        rows from a patched row is pinned to the compiler's word. None when the scope frees rows
        everywhere."""
        n = len(self.texts)
        near = set()
        for k in self.free:
            near.update(range(max(0, k - ACCEPT_SEAM_ROWS), min(n, k + ACCEPT_SEAM_ROWS + 1)))
        keep = frozenset(range(n)) - near
        if len(self.free) * 2 > n or not keep:
            return None
        return ((self.texts, self.his, self.addrs),
                dict(free=self.free, explicit_pin=self.explicit_rows | keep, tiers=("minimal-pin",),
                     **self.stale_kw, **self.ptxas_kw))

    def _accept_seamed(self, **kw):
        """(result, tier) of a fill that leaves every row more than ``ACCEPT_SEAM_ROWS`` rows from a
        patched row as the compiler wrote it, with what that leaves below a floor accepted as the
        compiler's own; None when the scope frees rows everywhere or that does not pass."""
        call = self._seamed_call()
        if call is None:
            return None
        with _ENGINE_LOCK:
            rec: list = []
            result, tier, _failures = _or_failed(
                "minimal-pin+seamed", lambda: self._beside_fill("seamed", call, rec))
        if result is not None:
            return result, tier
        if not rec:
            return None
        return self._waive_round(rec, None, True, **kw)

    def _accept_refill(self, **kw):
        """The tier a fill that rewrites compiler rows declined only over its own words: fill it once
        more with every pair's rows pinned, so they keep the compiler's words, and judge that."""
        kept = next((k for k in self.kept_tiers if k.get("pins")), None)
        if kept is None:
            return None
        with _ENGINE_LOCK:
            rec: list = []
            result, tier, _failures = _or_failed(kept["tier"], lambda: _fill_ladder(
                self.engine, self.texts, self.his, self.addrs, free=self.free,
                explicit_pin=self.explicit_rows | frozenset(kept["pins"]),
                tiers=(kept["tier"].split("+")[0],), **self.stale_kw, failed_results=rec,
                **self.ptxas_kw))
        if result is not None:
            return result, tier
        if not rec:
            return None
        # the refill's verdict replaces the one that asked for it, so the refusal names its own pairs
        self.kept_tiers[:] = [k for k in self.kept_tiers if k is not kept]
        return self._waive_round(rec, self.kept_tiers, True, **kw)

    def debug_log(self, dbg) -> None:
        # KBOX_SCHED_DEBUG: append each outcome to that file (a bare name means
        # /tmp/kbox_sched_debug.log)
        if not dbg:
            return
        tiers, reference = self.tiers, self.reference
        with open(dbg if os.sep in dbg else "/tmp/kbox_sched_debug.log", "a") as _f:
            _f.write(f"[sched-debug] mode={self.mode} "
                     f"tiers={'full' if tiers is None else ','.join(tiers)} ref="
                     f"{'none' if reference is None else len(reference[0])} "
                     f"free={sorted(self.free)} explicit={sorted(self.explicit_rows)} "
                     f"won={self.tier}{' (additive)' if self.additive else ''}\n")
            for failed_tier, msgs in self.failures:
                for m in list(msgs)[:3]:
                    _f.write(f"[sched-debug]   {failed_tier} | {str(m)[:220]}\n")
            if not self.additive:
                # the additive attempt the fill fell back from
                for failed_tier, msgs in self.add_failures:
                    for m in list(msgs)[:3]:
                        _f.write(f"[sched-debug]   {failed_tier} | {str(m)[:220]}\n")

    def report_stale(self, stale_report: dict) -> None:
        stale_report["pruned"] = [[int(r), int(b)] for r, b in
                                  getattr(self.result, "stale_pruned", ()) or ()]
        # the tier names every reader knows, as sched_waived and the sched fact report them: an additive
        # fill says so in its own flag
        stale_report["retried"] = [str(t).replace("+additive", "") for t, _m in self.failures
                                   if "+stale" in str(t)]
        if self.additive:
            stale_report["additive"] = True

    def filled_words(self, yield_prefs, wait_report):
        # an earlier attempt's refusal is not the outcome once a fill succeeds
        _session.note_drop("sched_refusal")
        low_mask = (1 << 64) - 1
        his, free, texts = self.his, self.free, self.texts
        filled = self.result.packed_his(his)
        self._note_restalled(filled)
        if yield_prefs:
            filled = _attrs._apply_yield_prefs(
                filled, {i: p for i, p in yield_prefs.items()
                         if i in free and i not in self.kept_seed},
                texts, _attrs._yield_hard_rule())
        reference_words, origins = self.reference_words, self.origins
        if (self.mode in REFERENCE_WAIT_MODES and self.tier == "minimal-pin"
                and reference_words is not None
                and origins is not None):
            original = (_text._sched_texts(reference_words), [w >> 64 for w in reference_words],
                        [16 * i for i in range(len(reference_words))])
            addresses = [None if o == "new" or i in free or i in self.explicit_rows
                         else _project._parse_map_uint(o, 32) for i, o in enumerate(origins)]
            with _ENGINE_LOCK:
                engine = load_sched_engine(self.arch, self.mode)
                filled, restored = engine.restore_reference_waits(
                    texts, his, filled, addresses, original, self.addrs)
            if wait_report is not None:
                wait_report.update(restored)
        return ([(word & low_mask) | (hi << 64) for word, hi in zip(self.words, filled)], self.tier)

    def _note_restalled(self, filled) -> None:
        # a tier that re-stalls kept rows (full-refill) changes the compiler's stalls without a raise
        # record, so readers saw ptxas's stalls move with an empty sched_raised; the result's own
        # raises are noted already (_note_raised)
        raised = {int(r[0]) for r in getattr(self.result, "raised", None) or ()}
        rows = []
        for i, (old_hi, new_hi) in enumerate(zip(self.his, filled)):
            if i in self.free or i in self.explicit_rows or i in raised:
                continue
            old, new = _ctrl.get(old_hi, "stall", hi=True), _ctrl.get(new_hi, "stall", hi=True)
            if old != new:
                rows.append([i, old, new])
        if rows:
            _session.note_append("sched_restalled", {
                "label": self.label, "kernel": _label_kernel(self.label),
                "tier": self.tier, "rows": rows})

    def _owner(self):
        """For a preset that names a judge of ptxas's untouched rows (``Preset.compiled``, the mixed
        mode), a function from a failed result to the labeller of its findings, "yours" or
        "compiled" (sass_sched/ownership.py); None for every other preset. It changes no verdict.
        "compiled" says the finding's rows are unchanged from ``compiled_words``, which no step here
        proves to be ptxas's own. Without those words or a row map every finding is "yours"."""
        try:
            if not _presets.parse(self.mode).preset.compiled:
                return None
        except Exception:
            return None
        from sass_sched import ownership
        compiled = self.compiled_words
        origin = (_origin_rows(self.origins, len(compiled))
                  if compiled is not None and self.origins is not None else None)
        low_mask = (1 << 64) - 1

        def owner(result):
            if origin is None:
                return lambda rec: ownership.YOURS
            try:
                judged = [(w & low_mask) | (h << 64)
                          for w, h in zip(self.words, result.packed_his(self.his))]
                return ownership.labeller(self.texts, judged, (_text._sched_texts(compiled), compiled),
                                          origin, addrs=self.addrs, arch=self.arch, lepc=SCHED_LEPC)
            except Exception:
                return lambda rec: ownership.YOURS
        return owner

    def refuse(self, refusal_sink):
        label, mode, free = self.label, self.mode, self.free
        cap_note = _ladder_cap_note(self.tiers)
        # a record that cannot be built must not replace the refusal
        try:
            record = _audit._sched_refusal_record(
                label, mode, free, self.explicit_rows, self.texts,
                [(t + "+reference", r) for t, r in self.rec_ref] + self.rec_ladder,
                self.failures, owner=self._owner())
            if self.kept_tiers:
                # ktime's not-timed rounds
                record["waiver_kept"] = self.kept_tiers
            _session.note("sched_refusal", record)
            if refusal_sink is not None:
                refusal_sink["record"] = record
        except Exception:
            pass
        # a barrier plan that cannot keep the pins on a kernel whose tables were dropped: the cause
        # and route are the table's, as in the budget refusal
        dropped = (_dropped_words(_LANDINGS_DROPPED.get()) if any(
            "[PIN-PLAN]" in str(m) for _t, msgs in self.failures for m in msgs) else [])
        raise _common.refusal("sched",
            f"{label}: scheduler-of-record ({mode}) found no valid schedule for "
            f"edited/inserted instruction(s) at {sorted(free)} ("
            + " | ".join(
                f"{failed_tier}: " + ("; ".join(msgs[:8]) or "no pin-respecting schedule exists")
                for failed_tier, msgs in self.failures
            )
            + ")" + cap_note
            # these are the ladder's messages, not the labelled records (a text edit's refusal line and the
            # sched_refusal record carry the labels), so say so rather than leave the findings unowned
            + (UNLABELLED % mode if _labels_findings(mode) else "")
            + "".join(" " + w for w in dropped)
        )


def row_rw(arch, engine=None, *, baked_only=False, bake=True):
    """The rows' register reads and writes on ``arch`` for rsi_core.pristine_waiver; raises when
    unresolved. ``bake`` False: sass_sched.row_rw's, which never bakes the fleet's row evidence."""
    if not arch:
        raise ValueError("no arch: the rows' register data cannot be resolved")
    if not stall_on_path():
        raise RuntimeError("the scheduler of record (tools/stall) is not resolved")
    from sass_sched import row_rw as _row_rw
    bundle = _row_bundle(engine)
    return _row_rw(arch, bundle, baked_only=True) if baked_only else _row_rw(arch, bundle, bake=bake)


def _row_bundle(engine=None):
    """The bundle whose learned table row_rw reads for ``engine``: the engine's own, else the installed one.
    The caller has put tools/stall on sys.path (stall_on_path)."""
    from sass_sched import ArtifactBundle
    bundle = getattr(engine, "artifacts", None)
    return bundle if isinstance(bundle, ArtifactBundle) else ArtifactBundle(_bundle_dir())


def row_evidence_pending(engine=None) -> bool:
    """Whether a cold row_rw for ``engine``'s bundle (None: the installed one) would bake the fleet's row
    evidence now (sass_sched.row_evidence_pending): the installed bundle's evidence is missing, and nothing
    refused its bake before. It builds nothing, and any error answers False, nothing pending."""
    try:
        if not stall_on_path():
            return False
        from sass_sched import row_evidence_pending as _pending
        return _pending(_row_bundle(engine))
    except Exception:  # noqa: BLE001 - no answer is "nothing pending", and the prewarm reads as before
        return False


def bake_row_evidence() -> bool:
    """Bake the fleet's row evidence for the installed bundle when a bake is pending, and wait until it ends
    (sass_sched.bake_row_evidence: the bake a cold row_rw runs, in a process of its own, best effort). ->
    whether the evidence is ready afterwards. It raises nothing."""
    try:
        if not stall_on_path():
            return False
        from sass_sched import bake_row_evidence as _bake
        return _bake(_row_bundle())
    except Exception:  # noqa: BLE001 - the first row_rw bakes it instead
        return False


def largest_fixed_floor(arch: str | None) -> int | None:
    """The largest fixed-latency floor, in cycles, that the scheduler of record's floor tables hold for
    ``arch`` (floors_full's raw, waw and war pairs and floors_strict's root maxima), or None when they
    cannot be read. A boundary that keeps that many cycles of rows unchanged keeps every fixed-latency
    pair across it (linked_edit.WINDOW). It reads the tables each call (one per edit), keeping no state."""
    if not arch:
        return None
    from pathlib import Path
    from rsi_core import plain_pickle
    try:
        if not stall_on_path():
            return None
        from sass_sched import ArtifactBundle
        bundle = ArtifactBundle(_bundle_dir())
        full = plain_pickle.loads(Path(bundle.floors_full).read_bytes())
        strict = plain_pickle.loads(Path(bundle.floors_strict).read_bytes())
        values = [v for kind in ("raw", "waw", "war")
                  for table in (full.get(kind) or {}, (strict.get("rootmax") or {}).get(kind) or {})
                  for k, v in table.items()
                  if isinstance(k, tuple) and k and k[0] == arch and isinstance(v, (int, float))]
    except Exception:  # noqa: BLE001 - unreadable tables: no answer, so the caller refuses
        return None
    return int(max(values)) if values else None


def decode_texts(words: list[int], sm: int | None) -> list[str]:
    """The scheduler's text of each word, decoded with SM ``sm``'s schema."""
    with _session.material(sm):
        return _text._sched_texts(words)


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import provenance as _provenance  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import attrs as _attrs  # noqa: E402
from kerneltools.sassedit import defuse as _defuse  # noqa: E402
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import sched_audit as _audit  # noqa: E402
from kerneltools.sassedit import sched_waiver as _waiver  # noqa: E402
from kerneltools.sassedit.landings import jtcopy_offset, landings_by_addr  # noqa: E402,F401
from kerneltools.sassedit.sched_audit import (  # noqa: E402,F401
    CONTRACT_MIN_KEYS, audit_pinned_rows, below_contract_audit, contract_arch, contract_audit,
    exact_floor_audit)
from kerneltools.sassedit.sched_waiver import recheck_waived, waiver_programs  # noqa: E402,F401
from kerneltools.sassedit.sched_check import (  # noqa: E402,F401
    LDGSTS_FILL_KIND, LDGSTS_FILL_RULE, check_findings, sched_check_words, truncated_why,
    words_walk_truncated, written_unchecked)
# sched_check re-exports the names below at its very end, after its other imports have loaded this module, so
# in a process that imports sched_check first they are not there yet: take them from where they are defined
from kerneltools.sassedit.sched_check_flow import bsync_resume  # noqa: E402,F401
from kerneltools.sassedit.sched_check_shipped import (  # noqa: E402,F401
    covering_edit, edited_rows, landings_pair, pinned_edit_hazards, shipped_hazards, walk_judged_by_caller,
    walk_judged_elsewhere, walk_truncated, window_touches)
