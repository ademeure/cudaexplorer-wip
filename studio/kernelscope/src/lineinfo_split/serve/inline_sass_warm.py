"""Fail-open inline-SASS warmers: a failure only logs, and the op path recomputes everything."""
from __future__ import annotations

import collections
import math
import contextlib
import json
import os
import stat
import sys
import threading
from rsi_core import forksafe
import time
from typing import List, Optional, Tuple

from ..sasspatch import sha256_bytes
from . import background_work
from .inline_sass_build import inline_sass_manifest_path
from .inline_sass_ops import _load_manifest_store, _split_line_translation
from .patches import _find_cubin
from .sched_setting import warm_preset
from .validate import _OpConfig

_BUILD_WARM_BUSY = forksafe.fresh(threading.Lock())
_OPEN_WARM_BUSY = forksafe.fresh(threading.Lock())


def _tools_per_op() -> bool:
    """A worker whose tool sandbox reads only the kernel an op is about (toolbox.per_op) runs no
    warmer, because a warmer's dump runs outside every op and its tools could read no kernel. Widening
    the sandbox for a warmer would widen it for the op running beside it too."""
    from .. import toolbox
    return toolbox.per_op()


def prewarm_engine(arch: Optional[str], quiet_gate=None, data_dir: Optional[str] = None,
                   partner: bool = True) -> Optional[bool]:
    """Load the resident inline-SASS engine for ``arch`` in the preset this serve's builds run without a
    sched(...) of their own (``data_dir``'s setting, sched_setting.warm_preset), and its mode_diff partner
    unless ``partner`` is False; best-effort and idempotent. -> False when an engine did not load."""
    if not arch or not str(arch).startswith("sm_"):
        return False
    try:
        from ..inline_sass import resident
        from ..inline_sass.driver import exact_refusal, mode_diff_partner
    except Exception:
        return False
    preset = warm_preset(data_dir)
    for m in (preset, mode_diff_partner(preset)) if partner else (preset,):
        if m == "exact" and exact_refusal(str(arch)):
            continue                   # no exact here (sm_8x): nothing to warm
        if quiet_gate is not None:
            quiet_gate()               # each load may outlive the last lull
        try:
            resident.prewarm(str(arch), m)
        except Exception:
            return False               # the op path reports it in words
    if quiet_gate is not None:
        quiet_gate()                   # the first batch's table build below holds the GIL too
    # Each warm below is best-effort: the op path pays the cost itself and reports any failure. One
    # that fails makes the answer False, so the restart warm-up never notes it as loaded.
    loaded = True
    try:
        # the loaded assembler still pays ~1.9 s of table build on its first batch
        resident.assembler_check(str(arch))(list(resident.WARM_ROWS))
    except Exception:
        loaded = False
    if quiet_gate is not None:
        quiet_gate()                   # the edit verb's assembler below is a second server and batch
    try:
        # The `edit` verb resolves the same schema through kernelbox's realpath-keyed cache: a
        # second assembler object with its own `sass serve` child and its own first-batch cost.
        from ..inline_sass import patch as _isass_patch
        rep = _isass_patch.warm_edit_assembler(str(arch))
        if not str(rep).startswith(("warmed", "hit")):
            # a skip is this box's setup (no freeform schema here), which the patch meets the same way
            print(f"[inline-sass] edit-assembler warm for {arch}: {rep}", file=sys.stderr, flush=True)
    except Exception:
        loaded = False
    if quiet_gate is not None:
        quiet_gate()                   # the schema parse in it holds the GIL
    try:
        resident.warm_bind_tables(str(arch))
    except Exception:
        loaded = False
    return loaded


def start_assembler(arch: Optional[str]) -> bool:
    """In a lane worker forked from the warm parent, for a kernel whose build holds __sass__ blocks: start
    the engine's assembler server for ``arch`` and pay its first batch now, at the worker's start, rather
    than in the kernel's first patch. The parent cannot do it for its forks, because sass_client drops a
    process's servers at fork, so each fork starts its own: 0.7 to 0.9 s and about 310 MiB for sm_103a on
    a B200 server. It runs only while the engine itself is resident, as in a fork of a parent
    that warmed ``arch``, so it loads no schema and holds the GIL only briefly: the server builds its
    tables in its own process. The server checks its schema and binary at this start as at any other, and
    every later request checks them again. -> whether the batch ran; never raises."""
    try:
        from ..inline_sass import resident
        if not arch or not resident.assembler_resident(str(arch)):
            return False
        resident.assembler_check(str(arch))(list(resident.WARM_ROWS))
        return True
    except Exception:              # noqa: BLE001 - the patch starts it itself and says why
        return False


#: the largest inline-SASS store open_arch reads; a real one is a few KiB
_STORE_MAX_BYTES = 4 << 20


def open_arch(workdir: str, name: str) -> Optional[str]:
    """The arch of ``name``'s stored inline-SASS build when it holds __sass__ blocks, else None. It reads
    one small file and never raises. It opens without blocking and without following a link, and reads only a
    regular file of at most _STORE_MAX_BYTES, so a FIFO or a device in a restored workspace cannot hold the
    serve's start (zygote.first_arch) or its restart warm-up."""
    try:
        fd = os.open(inline_sass_manifest_path(workdir, name),
                     os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size > _STORE_MAX_BYTES:
                return None
            store = json.loads(f.read(_STORE_MAX_BYTES + 1).decode("utf-8"))
        if not isinstance(store, dict) or not int(store.get("blocks") or 0):
            return None
    except (OSError, ValueError, TypeError, RecursionError):
        return None
    arch = store.get("arch")
    return arch if isinstance(arch, str) and arch.startswith("sm_") else None


def _open_pairing(cfg: _OpConfig, name: str) -> Optional[Tuple[dict, bytes]]:
    """``(store, cubin bytes)`` of ``name``'s current build when its cubin is the one the store describes."""
    loaded, err = _load_manifest_store(cfg, name)
    if err is not None:
        return None
    store, _raw = loaded
    path = _find_cubin(cfg, name)
    if path is None:
        return None
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    return (store, data) if store.get("cubin_sha256") == sha256_bytes(data) else None


def _store_names(cfg: _OpConfig, name: str, sha: str) -> bool:
    loaded, err = _load_manifest_store(cfg, name)
    return err is None and loaded[0].get("cubin_sha256") == sha


def warm_open(cfg: _OpConfig, name: str, quiet_gate=None) -> Optional[dict]:
    """At a lane worker's start, the dump bundle and the match of ``name``'s current build, which the
    first patch of a body-only edit reads, for the exact pairing the build promoted (the store's
    cubin_sha256). Each half waits for a lull in the worker's ops, and a build's own warmers, which
    warm the newer cubin, always win. Fail-open; None when there is nothing to warm."""
    if _tools_per_op() or not _OPEN_WARM_BUSY.acquire(blocking=False):
        return None
    try:
        if quiet_gate is not None:
            quiet_gate()           # the dump and the match each hold the GIL for seconds
        if _BUILD_WARM_BUSY.locked():
            return None
        pair = _open_pairing(cfg, name)
        if pair is None:
            return None
        store, data = pair
        sha = sha256_bytes(data)
        xl, xl_err = _split_line_translation(cfg, name)
        if xl_err is not None:
            xl = None              # warm the dump anyway; skip the match

        def before_match() -> bool:
            if quiet_gate is not None:
                quiet_gate()       # an op that arrived during the dump runs alone
            return not _BUILD_WARM_BUSY.locked() and _store_names(cfg, name, sha)

        from ..inline_sass import driver as _drv
        rep = _drv.warm_caches(data, arch=str(store.get("arch") or cfg.arch),
                               manifests=store["manifests"], line_translation=xl,
                               before_match=before_match)
        print(f"[inline-sass] open warmers for {name}: "
              f"bundle={rep.get('bundle')} match={rep.get('match')}", file=sys.stderr, flush=True)
        return rep
    except Exception as e:         # fail open, visibly
        print(f"[inline-sass] open warmers for {name} failed: {type(e).__name__}: {e}",
              file=sys.stderr, flush=True)
        return None
    finally:
        _OPEN_WARM_BUSY.release()


def kick_build_warmers(cfg: _OpConfig, name: str, cubin_bytes: bytes) -> bool:
    """Pre-dump a just-built cubin and pre-fill the match cache; False if a warmer runs, or the box is busy
    as this build's op said (box_level.holds_optional), when the next patch loads what it needs itself."""
    from .. import box_level
    if (os.environ.get("KERNELSCOPE_NO_PREWARM") or _tools_per_op()
            or box_level.holds_optional(box_level.current())
            or not _BUILD_WARM_BUSY.acquire(blocking=False)):
        return False

    data = bytes(cubin_bytes)

    def _warm() -> None:
        try:
            loaded, merr = _load_manifest_store(cfg, name)
            if merr is not None:
                return
            store, _raw = loaded
            # warm only the exact promoted pairing
            if store.get("cubin_sha256") != sha256_bytes(data):
                return
            arch = str(store.get("arch") or cfg.arch)
            xl, xl_err = _split_line_translation(cfg, name)
            if xl_err is not None:
                xl = None              # warm the dump anyway; skip the match
            from ..inline_sass import driver as _drv
            rep = _drv.warm_caches(data, arch=arch, manifests=store["manifests"], line_translation=xl)
            print(f"[inline-sass] build warmers for {name}: "
                  f"bundle={rep.get('bundle')} match={rep.get('match')}",
                  file=sys.stderr, flush=True)
            prewarm_engine(arch, data_dir=cfg.data_dir)
        except Exception as e:         # fail open, visibly
            print(f"[inline-sass] build warmers for {name} failed: "
                  f"{type(e).__name__}: {e}", file=sys.stderr, flush=True)
        finally:
            _BUILD_WARM_BUSY.release()

    from .. import items                 # carried, so a warm compile's time or limit stays this op's
    # it loads the engine after this op has replied, so it counts as a warm-up
    background_work.start_warm_up(f"inline-sass-build-warm-{name}",
                                  items.heads.carried(box_level.carry(_warm), "the source build prewarm"))
    return True


# A restart's first apply: what it loads, and why the warm-ups above miss it.
#
# The apply runs in its kernel's lane worker, forked from the warm parent at the kernel's first op
# (serve/zygote.py). There it loads the engine's assembler server again (the parent's is dropped at
# the fork), and the SASS editor's session of that kernel (its assembler, its scheduler engine and
# floors), under the op's own tool roots and owner (rsi_core.serve_mode.resident_memo). The worker's
# own warm-up waits for five quiet seconds, so the first op beats it, and it runs outside any op, so it
# fills the process-wide session and no kernel's, and under a per-op sandbox it cannot dump at all.
# Measured on the dev serve (sm_120a, demo_saxpy_fma): a first apply 30 s after a restart
# took 4.5 s against 0.9 s for the second.
#
# warm_in_scope runs those same loads from an op on the kernel's own lane, on a thread that carries
# the op's roots and owner (toolbox.carry), so they land in the session the apply reads. The op
# returns as soon as the thread starts, so the lane is free again at once; the thread waits for the
# worker's quiet and stops at the first load that finds an op of this worker since, which then loads
# the rest itself. It keeps nothing a person sees: it holds no lease of the kernel's family, so a
# delete never waits for it, and it fills only in-memory state and the processes the next patch of
# that kernel would start, under the same identity. Only its settle step reads the kernel's files, the
# inline SASS store and the cubin it describes, without a lease, so a delete or a rebuild meanwhile
# makes that read fail or not match, and the step warms nothing. The dump and the match stay with the
# patch, and so does the mode-diff partner's engine, which is read only after the patch replies.


#: the serve's latest warm-up steps (note), newest last
_RECENT: "collections.deque" = collections.deque(maxlen=16)
#: how many notes this process has made, so a reader can take those after a point though the ring turns
_NOTED = [0]
#: the lane workers' notes keep has taken, so one the ring has dropped is never added again
_TAKEN: "collections.deque" = collections.deque(maxlen=64)


def note(outcome: str, **facts) -> None:
    """Keep one step of this serve's restart warm-up in memory and say it on stderr: ``outcome`` is
    ``skipped`` (``why``), ``kicked`` or ``started`` (``name``, the lane worker took it), or in the lane
    worker ``ran`` (every step loaded, ``s``), ``partly ran`` (``failed`` names the steps that did not
    load), ``stood down`` (an op came first; ``steps`` are those that loaded), ``step failed``
    (``step``, ``why``) or ``failed`` (``why``). A person's
    serve sends stderr nowhere, so the front reads these through the person's receipt
    (personal_backend.py, people.PersonalFront.receipt). Nothing is written to the workspace,
    where a line would count in the person's storage. Never raises."""
    try:
        rec = {"t": round(time.time(), 1), "outcome": outcome}
        rec.update({k: v for k, v in facts.items() if v is not None})
        _RECENT.append(rec)
        _NOTED[0] += 1
        print(f"[inline-sass] warm-up {outcome}: "
              + ", ".join(f"{k}={v}" for k, v in rec.items() if k not in ("t", "outcome")),
              file=sys.stderr, flush=True)
    except Exception:                  # noqa: BLE001 - a diagnostic never fails anything
        pass


def recent() -> List[dict]:
    """The latest warm-up steps note kept, in the order they were made or arrived (keep): a lane
    worker's notes arrive after the serve's "started", so a wall clock that steps back cannot put
    "started" last."""
    return [dict(r) for r in list(_RECENT)]


def keep(notes) -> None:
    """Keep the last few of a lane worker's own notes (its peak RSS reply, worker_pool) with this serve's,
    so they outlive the worker, which retires when idle. A note is kept once, and only as note makes
    one: a number ``t``, a string ``outcome``, and strings, numbers or lists of strings beside them."""
    def plain(v):
        if isinstance(v, str):
            return len(v) <= 200
        if isinstance(v, bool) or isinstance(v, int):
            return abs(v) < 2 ** 53         # JSON writes it, and the owner's page reads it back
        if isinstance(v, float):
            return math.isfinite(v)
        return isinstance(v, list) and len(v) <= 8 and all(isinstance(x, str) and len(x) <= 40 for x in v)
    for rec in (notes[-4:] if isinstance(notes, list) else ()):
        if not (isinstance(rec, dict) and len(rec) <= 8 and isinstance(rec.get("t"), (int, float))
                and isinstance(rec.get("outcome"), str)
                and all(isinstance(k, str) and len(k) <= 40 and plain(v) for k, v in rec.items())):
            continue
        if rec not in _TAKEN:
            _TAKEN.append(dict(rec))
            _RECENT.append(dict(rec))


def prewarm_refusal() -> Optional[str]:
    """Why this process starts no warm-up, or None: KERNELSCOPE_NO_PREWARM (every test tier sets it) or
    a boundary forced off by KBOX_MCP_OFFLINE, as the cpu tier and an offline smoke run it. A person
    with no people's KernelBox is GPU-off through the same variable, which their serve sets itself
    (zygote.person_offline), and still builds inline SASS, so that one does not count."""
    if os.environ.get("KERNELSCOPE_NO_PREWARM"):
        return "KERNELSCOPE_NO_PREWARM is set"
    from rsi_core import mcp
    from .zygote import person_offline
    if ((os.environ.get(mcp.OFFLINE_ENV) or "").strip().lower() not in ("", "0", "false", "no", "off")
            and not person_offline()):
        return f"{mcp.OFFLINE_ENV} is set"
    return None


def latest_open(workdir: str, shown=None) -> Optional[str]:
    """The kernel under ``workdir`` whose stored build with __sass__ blocks is the newest, the one a
    restart's first apply most likely patches, or None. ``shown(name)`` keeps only the kernels a person
    can open (the picker's rows). One stat per kernel directory; never raises."""
    found = []
    try:
        with os.scandir(workdir) as entries:
            for e in entries:
                if e.name.startswith(".") or not e.is_dir(follow_symlinks=False):
                    continue
                with contextlib.suppress(OSError):
                    found.append((os.stat(inline_sass_manifest_path(workdir, e.name)).st_mtime, e.name))
    except OSError:
        return None
    for _at, name in sorted(found, reverse=True):
        if open_arch(workdir, name) is None:
            continue
        try:
            if shown is None or shown(name):
                return name
        except Exception:
            continue
    return None


#: the quiet a step waits for (seconds): no op of the worker running, its setup included
#: (op_worker.quiet_for, the worker's own warm-up's test), and none ended this recently. A
#: load beside an op slows that op's compile spans for seconds, so it is far longer than the inline-
#: SASS tails' 0.25 s grace and than the gaps between the ops a page sends as it opens a kernel. It is
#: shorter than the worker's own warm-up's 5 s (op_worker._wait_for_quiet), so these loads (1.1 s on
#: the dev serve) are done before that one starts, which then finds the preset's engine loaded,
#: rather than both loading under the engine lock at once.
_WARM_QUIET_S = 2.5
#: how long a started warm-up waits for that quiet (seconds); past it the person is working on the
#: kernel already, and each op loads what it needs itself
_WARM_IDLE_WAIT_S = 60.0


class _StandDown(BaseException):
    """An op of this worker started, so the warm-up stops where it is. A BaseException, so the
    warmers' own fail-open handlers let it through to _warm_steps."""


def warm_in_scope(cfg: _OpConfig, name: str) -> bool:
    """From an op on ``name``'s own lane worker: start what that kernel's first patch loads in this
    worker (_warm_steps) on a thread that carries the op's tool roots and owner, and return at once.
    The thread holds no lease of the kernel's family, so a delete of the kernel never waits for it
    (kernel_delete.py: cache tasks own none); its settle step reads the kernel's stored build without
    one (_warm_steps). The thread counts as a warm-up from before this returns (background_work.start_warm_up),
    so the serve holds a young ask for the zygote back while it waits for its worker to be quiet and loads
   .
    False when the kernel holds no __sass__ blocks or prewarm_refusal says no."""
    if prewarm_refusal() is not None:
        return False
    arch = open_arch(cfg.workdir, name)
    if arch is None:
        return False
    from .. import product_cache, toolbox
    from .op_worker import quiet_for

    def warm() -> None:
        until = time.monotonic() + _WARM_IDLE_WAIT_S
        while not quiet_for(_WARM_QUIET_S):
            if time.monotonic() >= until:
                note("skipped", name=name, why=f"the worker was never quiet for {_WARM_QUIET_S} s "
                                               f"in {_WARM_IDLE_WAIT_S:.0f} s")
                return
            time.sleep(0.1)
        t0, since = time.monotonic(), _NOTED[0]
        try:
            done = _warm_steps(cfg, name, arch)
        except Exception as e:             # noqa: BLE001 - the patch loads it and says why
            note("failed", name=name, why=type(e).__name__)
            return
        # the steps _warm_steps noted as failed (its "step failed" notes since it began)
        made = min(_NOTED[0] - since, len(_RECENT))
        failed = [r.get("step") for r in (list(_RECENT)[-made:] if made else [])
                  if r.get("outcome") == "step failed" and r.get("name") == name]
        # in this lane worker: the serve reads these with its peak RSS sample (op_worker, worker_pool,
        # personal_backend's receipt), so a person's owner sees whether it ran; the owner's row
        # shows the last note alone, so it names a failed step itself
        note("ran" if len(done) == len(_STEPS) else "partly ran" if failed else "stood down", name=name,
             steps=[k for k, s in done if s is not None] or None, failed=failed or None,
             s=round(time.monotonic() - t0, 2))

    with product_cache.scope(cfg.data_dir, cfg.workdir, name):
        run = toolbox.carry(warm)
    background_work.start_warm_up(f"inline-sass-warm-{name}", run)
    return True


#: _warm_steps' loads, in order
_STEPS = ("engine", "editor", "settle")


class _StepFailed(Exception):
    """A warm-up step whose load said it failed without raising."""


def warm_beside(cfg: _OpConfig, name: str, arch: Optional[str]):
    """Inside kernel_new, as it starts the build of a source with __sass__ blocks: the loads of the new
    kernel's first patch (_warm_steps' engine and editor) on a thread that carries the op's tool roots
    and owner, so the build's compile hides them. It leaves out the settle step: the op makes its own
    first inline SASS patch before it stops the thread, so the step would walk the kernel beside that
    patch, under the scheduler's posture lock, which the patch then waits for. A new kernel's lane
    worker is a fresh fork of the zygote, which drops the zygote's assembler server, so without this the
    patch paid that server's first batch and the editor session's first loads after the build, 1 to 2 s
    on the host (docs/perf/EDIT_LOOP.md, "A new kernel from a template"). -> ``stop(join)``: the thread
    stops before its next load, and ``join=True`` (a kernel made) waits for the load it is in, so the op
    never ends with it running. A failed create passes False and returns at once, because a load can
    take seconds and a hung ``sass serve`` would hang it. The thread may then finish its one load after
    the op: it holds no lease or lock of the kernel's family (kernel_delete.py: cache tasks own none)
    and writes no file of the kernel's (_warm_steps keeps its memos in memory under a byte budget of
    zero), so it cannot touch a kernel that was taken back or a hold already released; the locks it
    takes are the engine's own, which any patch takes too."""
    if not arch or prewarm_refusal() is not None:
        return lambda join: None
    from .. import product_cache, toolbox
    ended = threading.Event()

    def gate() -> None:
        if ended.is_set():
            raise _StandDown
    with product_cache.scope(cfg.data_dir, cfg.workdir, name):
        run = toolbox.carry(lambda: _warm_steps(cfg, name, arch, gate, settle=False))
    # a failed create leaves it to finish its load after the op, so it counts as a warm-up
    thread = background_work.start_warm_up(f"inline-sass-warm-new-{name}", run)

    def stop(join: bool) -> None:
        ended.set()
        if join:
            thread.join()
    return stop


def _worker_quiet() -> None:
    """warm_in_scope's gate: _StandDown unless no op of this worker has run for _WARM_QUIET_S."""
    from .op_worker import quiet_for
    if not quiet_for(_WARM_QUIET_S):
        raise _StandDown


def _warm_steps(cfg: _OpConfig, name: str, arch: str, quiet=_worker_quiet,
                settle: bool = True) -> List[Tuple[str, Optional[float]]]:
    """The loads of ``name``'s first patch, in the order the patch needs them: the engine of the serve's
    preset (its assembler server's first batch and bind's tables), then the editor's session (schema,
    assembler and oracle, the scheduler in that preset and its floors), then what the junction settle
    reads for the current build's kernels that hold a block's markers, then for those whose rows it
    cannot read (the timing law's answers for their own instruction forms, sched.warm_settle, which says
    its limits), when the store describes that build and ``settle`` is true.
    ``quiet()`` runs before each step, before each load inside the engine's and before each of the
    settle's engine calls, and raises _StandDown to stop there. warm_in_scope's waits
    for _WARM_QUIET_S with no op of this worker, so an op that arrives meanwhile shares the interpreter
    with one load at most (about a second), which an apply needs itself, or waits out one of the
    settle's engine calls, which hold the scheduler's posture lock (0.6 s at most on a 728-row sm_103a
    kernel, sched.WARM_SETTLE_MAX_ROWS); warm_beside's stops once its op is done. They run under a byte
    budget of zero for the kernel's directory, which keeps the kernel's resident session
    (rsi_core.serve_mode.process_memos) but no file a tool would keep there, such as nvdisasm's result
    store (nvdisasm.session_tree_store), so nothing counts in the person's storage. The settle's decode
    starts what the first patch's would: the decoder's ``sass serve`` child and its 16-byte spilled
    schema in the tool scratch directory, which goes when the process exits.
    No step writes a verdict, and none may: verdict_session marks its store full under a zero budget,
    and that mark outlives this scope. -> ``[(step, seconds)]`` of the steps that ran, seconds None for
    a step that found nothing to warm; never raises."""
    import kerneltools.sassedit as se
    from rsi_core import nvdisasm, serve_mode
    preset = warm_preset(cfg.data_dir)

    def engine() -> None:
        if prewarm_engine(arch, quiet, cfg.data_dir, partner=False) is False:
            raise _StepFailed("the engine did not load")

    def editor() -> None:
        # the editor's warm never raises: it answers {step: seconds or error}
        failed = sorted(k for k, v in (se.warm(arch, sched_modes=(preset,), provenance=False) or {}).items()
                        if isinstance(v, str))
        if failed:
            raise _StepFailed("its " + ", ".join(failed) + " did not load")

    def junctions() -> bool:
        # the kernels a patch of the current build changes, in that build's own arch
        pair = _open_pairing(cfg, name)
        return pair is not None and se.warm_settle(
            pair[1], pair[0].get("arch"), preset, quiet, wanted=_holds_markers(pair[0])) > 0
    steps = dict(engine=engine, editor=editor, settle=junctions)
    done: List[Tuple[str, Optional[float]]] = []
    owner = serve_mode.local_memo_owner()
    # nobody waits on a warm-up, so it never takes the nvdisasm slot kept for a person
    with nvdisasm.interactive(False), (serve_mode.local_memo_scope(owner[0], max_bytes=0)
                                       if owner is not None and owner[0] is not None
                                       else contextlib.nullcontext()):
        for label in [s for s in _STEPS if settle or s != "settle"]:
            try:
                quiet()
                t0 = time.monotonic()
                warmed = steps[label]()
            except _StandDown:
                break
            except Exception as e:         # noqa: BLE001 - the patch loads it and says why
                note("step failed", name=name, step=label,
                     why=str(e) if isinstance(e, _StepFailed) else type(e).__name__)
                continue
            done.append((label, None if warmed is False else time.monotonic() - t0))
    return done


def _holds_markers(store: dict):
    """sched.warm_settle's ``wanted(kernel, texts)`` for the build ``store`` describes: whether the
    kernel's rows hold a marker of its blocks, by the matcher's own rule (matcher.holds_markers), so the
    warm walks only the kernels a patch changes. About 7 ms on a 728-row kernel. None for a kernel whose
    rows the rule cannot read, which the warm walks after the proven ones, within its row budget: a
    switch's indirect branch needs the cubin's jump tables, which these rows lack."""
    from ..inline_sass.driver import stored_manifest
    from ..inline_sass.matcher import FunctionRows, holds_markers
    manifest = stored_manifest(store.get("manifests") or [])

    def wanted(kernel: str, texts: List[str]) -> Optional[bool]:
        # nvdisasm's rows, which the matcher reads, end without the scheduler texts' ";", and a branch's
        # hex target is read only so (_HEX_TGT_RE)
        texts = [t.rstrip().rstrip(";").rstrip() for t in texts]
        rows = FunctionRows(kernel, texts, [None] * len(texts), [16 * i for i in range(len(texts))], {})
        try:
            return holds_markers(rows, manifest)
        except Exception:          # noqa: BLE001 - one it cannot read, such as a switch's (no jump tables)
            return None
    return wanted
