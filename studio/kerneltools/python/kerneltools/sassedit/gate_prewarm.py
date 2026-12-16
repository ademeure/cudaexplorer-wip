"""The oracle gate's nvdisasm pass, started early beside the last kernel's exact audit (apply-project), the
caller's own passes over the output, started beside the gate (``beside``), and the caller's work that runs on
the verifying thread while it waits for the gate (``while_gate``).

An exact apply ends its last kernel's plan with a read-only nvidia_mimicry audit of the fill
(``sched.exact_floor_audit``, which can take seconds), and its oracle gate later lists the whole output
with ``nvdisasm -g -hex`` or the caller's listing (``edit_cli.oracle_gate_bytes``), which takes as long
again on a cubin nvdisasm has not seen. Unless the audit asks for NOP pads, the bytes the apply will write are known when
the audit starts. So a thread builds them then, in a private mirror of the dump: the kernel's ``.bin``
and ``.map`` from ``plan.shipped_files`` (the helpers the plan's own tail uses), every earlier kernel's
pending files, and the output from ``apply._write_output`` (the apply's own cuda-edit apply,
--set-regcount stamps and register budget). It then makes the gate's own call on those bytes and throws
the answer away.

Nothing ties the two passes together but the nvdisasm door's key: the input's bytes, the flags and
nvdisasm's identity. The real gate runs exactly as before and makes the same call. A right prediction is
answered from the door's store or memo, or waits on the run already under way; a wrong one (the audit
asked for pads, or anything else differs) runs as it does without this module. So every verdict is the
gate's own, and the apply's output, narration, facts and refusals are the same with the prewarm on or off.

The thread narrates and notes into a private record, swallows every exception (a thread that cannot
start included), writes only its own temporary directory, which it removes as soon as its round ends, and
carries the request's nvdisasm slot line. A round is cancelled by a later round's offer (the audit asked
for pads) and by the apply's end. Cancelling kills the round's running cuda-edit or nvdisasm and reaps it
(``common.run_tool``'s and ``rsi_core.nvdisasm.cancelled_by``'s cancel), so the apply's end, which joins
every round, waits only for the Python step under way: a refusal returns about as fast as without the
prewarm. Nothing else waits on a thread.

It is offered only when the door would keep the listing (``rsi_core.nvdisasm.keeps_listings``) and
the input is a cubin. A container needs a separate listing of each embedded cubin after extraction.
``KBOX_SASS_GATE_PREWARM=0`` turns it off.
"""
from __future__ import annotations

import contextlib
import contextvars
import os
import shutil
import tempfile
import threading
from pathlib import Path

# the open scope of the apply-project running in this context, or None
_SCOPE: "contextvars.ContextVar[_Scope | None]" = contextvars.ContextVar(
    "kbox_gate_prewarm", default=None)


def enabled() -> bool:
    """False when ``KBOX_SASS_GATE_PREWARM`` is ``0``: no pass starts early."""
    return os.environ.get("KBOX_SASS_GATE_PREWARM", "").strip() != "0"


class _Round:
    """One offer: its thread, the event that cancels it between steps, and its temporary directory."""

    def __init__(self):
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None
        self.scratch: str | None = None


class _Scope:
    """One apply-project's prewarm: what the predicted output needs besides the last kernel's own files,
    and every round started for it."""

    def __init__(self, dump_dir: Path, *, force: bool, set_regcount):
        from rsi_core import nvdisasm as _nvd
        self.pid = os.getpid()
        self.dump_dir = Path(dump_dir)
        self.force = force
        self.set_regcount = set_regcount
        # nvdisasm's slot line is per thread: the pass keeps the request's
        self.line = _nvd.is_interactive()
        self.keys: list | None = None
        self.pending: list[dict] = []
        self.rounds: list[_Round] = []

    def close(self) -> None:
        if self.pid != os.getpid():      # a forked child's copy: the parent's rounds are not its own
            return
        for r in self.rounds:
            r.cancel.set()
        for r in self.rounds:
            if r.thread is not None and r.thread.ident is not None:
                r.thread.join()
            if r.scratch:               # what a round's own cleanup left (it removes its scratch)
                shutil.rmtree(r.scratch, ignore_errors=True)


def _wanted(args) -> bool:
    if not enabled():
        return False
    # the gate must run in this call, on the bytes the plan predicts: a deferred verify has no gate here,
    # and a line-map rewrite changes the bytes after the steps the prewarm repeats
    if (not getattr(args, "oracle_gate", False) or getattr(args, "defer_verify", False)
            or getattr(args, "line_map", False)):
        return False
    from rsi_core import nvdisasm as _nvd
    return _nvd.keeps_listings() and _cubin_input(Path(args.dir))


def _cubin_input(dump_dir: Path) -> bool:
    """Only a standalone cubin can go straight from the mirror to nvdisasm."""
    import json
    try:
        manifest = json.loads((dump_dir / "manifest.json").read_text())
        return (manifest.get("input") or {}).get("kind") == "cubin"
    except (OSError, ValueError, AttributeError):
        return False


@contextlib.contextmanager
def scope(args):
    """Open the prewarm for one apply-project (``args`` its namespace) when it can help, and on every
    exit cancel, join and clean every round it started."""
    if not _wanted(args):
        yield
        return
    s = _Scope(Path(args.dir), force=bool(getattr(args, "force", False)),
               set_regcount=getattr(args, "set_regcount", None))
    token = _SCOPE.set(s)
    try:
        yield
    finally:
        _SCOPE.reset(token)
        s.close()


def _current() -> _Scope | None:
    s = _SCOPE.get()
    # a forked child (the next kernel's plan ahead) inherits the context, never the apply's prewarm
    return s if s is not None and s.pid == os.getpid() else None


def kernels(keys) -> None:
    """The apply plans these kernels, in this order: the prewarm waits for the last one."""
    s = _current()
    if s is not None:
        s.keys = list(keys)


def planned(item: dict) -> None:
    """A kernel planned before the last one: its pending files go into every predicted output."""
    s = _current()
    if s is not None:
        s.pending.append(item)


def offer(key, files, bin_path: Path) -> None:
    """At an exact audit of kernel ``key``: when it is the apply's last kernel, start the gate's pass on
    the output the apply writes if this audit asks for no pads. ``files()`` gives the kernel's ``.bin``
    bytes and ``.map`` text (``plan.shipped_files``); ``bin_path`` is the kernel's workspace bin."""
    s = _current()
    if s is None or not s.keys or key != s.keys[-1]:
        return
    for earlier in s.rounds:
        earlier.cancel.set()
    r = _Round()
    s.rounds.append(r)
    ctx = contextvars.copy_context()
    thread = threading.Thread(target=ctx.run, args=(_run, s, r, files, Path(bin_path)),
                              name="apply-gate-prewarm", daemon=True)
    try:
        thread.start()
    except Exception:  # noqa: BLE001 - no thread (the jail's process cap): the gate runs as without it
        return
    r.thread = thread


def _mirror(src: Path, dst: Path, own: dict[str, bytes]) -> None:
    """``dst`` reads as ``src`` with the files ``own`` names (by path relative to ``src``) replaced:
    real directories, every other file a symlink to its original. cuda-edit apply and the register
    budget only read the dump."""
    under = {Path(rel).parts[0] for rel in own}
    dst.mkdir()
    for entry in os.scandir(src):
        target = dst / entry.name
        if entry.name not in under:
            os.symlink(os.path.abspath(entry.path), target)
        elif entry.is_dir(follow_symlinks=False):
            _mirror(Path(entry.path), target, {str(Path(*Path(rel).parts[1:])): data
                                               for rel, data in own.items()
                                               if len(Path(rel).parts) > 1
                                               and Path(rel).parts[0] == entry.name})
    for rel, data in own.items():
        if len(Path(rel).parts) == 1:
            (dst / rel).write_bytes(data)


def _run(s: _Scope, r: _Round, files, bin_path: Path) -> None:
    try:
        from rsi_core import nvdisasm as _nvd
        from kerneltools.sassedit import session as _session
        from kerneltools.sassedit.api import VerbResult
        with _session.operation(VerbResult(argv=["gate-prewarm"], rc=0)), \
                _nvd.interactive(s.line), _nvd.cancelled_by(r.cancel):
            _predict_and_list(s, r, files, bin_path)
    except BaseException:  # noqa: BLE001 - the real gate runs as without the prewarm
        pass
    finally:
        # the round is over: its mirror and predicted cubin go now, not at the apply's end
        if r.scratch:
            shutil.rmtree(r.scratch, ignore_errors=True)
            r.scratch = None


def _predict_and_list(s: _Scope, r: _Round, files, bin_path: Path) -> None:
    from kerneltools.sassedit import apply as _apply
    from kerneltools.sassedit import common as _common
    from kerneltools.sassedit import edit_cli as _edit_cli
    if r.cancel.is_set():
        return
    bin_bytes, map_text = files()
    root = os.path.abspath(s.dump_dir)

    def rel(path) -> str:
        got = os.path.relpath(os.path.abspath(path), root)
        if got.startswith(os.pardir):
            raise ValueError("a pending file outside the dump: %s" % path)
        return got

    own: dict[str, bytes] = {}
    for item in s.pending:
        own[rel(item["bin_path"])] = bytes(item["bin"])
        own[rel(item["map_path"])] = str(item["map"]).encode()
    own[rel(bin_path)] = bin_bytes
    own[rel(bin_path.with_suffix(".map"))] = map_text.encode()
    if r.cancel.is_set():
        return
    r.scratch = tempfile.mkdtemp(prefix=".kbox-gate-prewarm-")
    dump = Path(r.scratch) / "dump"
    _mirror(Path(root), dump, own)
    if r.cancel.is_set():
        return
    out = Path(r.scratch) / "applied.cubin"
    rc = _apply._write_output(dump, str(out), force=s.force, set_regcount=s.set_regcount,
                              redump_dir=Path(r.scratch) / "redump",
                              timer=_common._PhaseTimer(False), prewarm=True, cancel=r.cancel)
    if rc or r.cancel.is_set():
        return
    # the gate's own call (flags, budget, input by bytes), so the door files its answer under the key the
    # real gate asks for; the answer itself is not used here
    _edit_cli.oracle_gate_bytes(out.read_bytes())


# The caller's own work on an apply's output. KernelScope freezes every patched cubin as a version, which
# lists the bytes again with its own nvdisasm passes right after the apply returns. Those bytes are final
# once the verification starts, so the caller hands its passes over (``beside``) and ``run_beside`` starts
# each on a thread of its own then, beside the oracle gate and the re-dump. Nothing joins them: the
# caller's later call on the same bytes is answered from the nvdisasm door, or waits on the run under way.
_BESIDE: "contextvars.ContextVar[tuple]" = contextvars.ContextVar("kbox_beside_verify", default=())


@contextlib.contextmanager
def beside(*fns):
    """While open, every verification of an applied output in this context hands each of ``fns`` the
    output's path on a thread of its own (``run_beside``)."""
    token = _BESIDE.set(fns)
    try:
        yield
    finally:
        _BESIDE.reset(token)


def run_beside(path) -> None:
    """Start the caller's ``beside`` work on ``path``, each on the request's nvdisasm slot line. Their
    exceptions are swallowed, because the caller's own later call does the work again when one did not."""
    from rsi_core import nvdisasm as _nvd
    line = _nvd.is_interactive()

    def go(fn):
        with contextlib.suppress(Exception), _nvd.interactive(line):
            fn(str(path))
    for fn in _BESIDE.get():
        with contextlib.suppress(Exception):  # no thread (the jail's process cap): the caller does it later
            threading.Thread(target=contextvars.copy_context().run, args=(go, fn),
                             name="apply-beside-verify", daemon=True).start()


# The caller's work that needs the re-dump but not the gate's verdict. Once the re-dump passed, the verifying
# thread only waits for the gate's nvdisasm pass (271 ms on a later patch of a 728-row sm_103a kernel, the
# median of 15 at load 27, against 9 ms of re-dump), so ``while_gate`` hands the caller that wait and
# ``run_while_gate`` runs its call there, before the join. The call runs in the caller's context as it was
# at ``while_gate``, not in the verb's, so what it says or notes reaches the caller as when it ran after the
# apply, never the apply's record. It must read none of the gate's own state (ctrl_delta's kept cubins, the
# gate's listing) and may ask the nvdisasm door only for other listings. Nothing here reads what it returns,
# and an Exception it raises is dropped: the caller keeps its own result, drops it when the apply refuses,
# and does the work again later when the call got none.
_WHILE_GATE: "contextvars.ContextVar" = contextvars.ContextVar("kbox_while_gate", default=None)


@contextlib.contextmanager
def while_gate(fn):
    """While open, every verification of an applied output in this context whose oracle gate runs calls
    ``fn`` on its own thread, in this context, once the re-dump passed, before it waits for the gate
    (``run_while_gate``)."""
    token = _WHILE_GATE.set((contextvars.copy_context(), fn))
    try:
        yield
    finally:
        _WHILE_GATE.reset(token)


def run_while_gate() -> None:
    """Call the caller's ``while_gate`` work, dropping an Exception it raises. A BaseException (an engine's
    own check, a SystemExit, an interrupt) reaches the verifying caller, which raises it once the gate's
    verdict is read (apply._verify_applied_output says when an oracle refusal wins over it)."""
    got = _WHILE_GATE.get()
    if got is not None:
        caller, fn = got
        with contextlib.suppress(Exception):
            caller.copy().run(fn)
