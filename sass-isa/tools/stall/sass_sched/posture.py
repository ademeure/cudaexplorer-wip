"""Per-call engine posture: resource owners and predictor policy."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import threading

import predict_stall
from rsi_core import serve_mode

from . import rs_backend


# Child engines still share read-through memos, so calls serialize.
_POSTURE_LOCK = threading.RLock()


class _ScopeStamps(dict):
    """One share_scope block's engine stamps (loader._entry). ``open`` turns False when the
    block ends, so a thread that copied the block's context serves nothing from it afterwards.
    A child forked inside the block has its own copy, as it stood at the fork, which neither the
    parent's later stamps nor the parent's end of the block reach (share_scope)."""
    open = True


_SCOPE_STAMPS: "contextvars.ContextVar[_ScopeStamps | None]" = contextvars.ContextVar(
    "sass_sched_scope_stamps", default=None)


def scope_stamps() -> dict | None:
    """The open share_scope block's engine stamps, or None outside one."""
    kept = _SCOPE_STAMPS.get()
    return kept if kept is not None and kept.open else None


class _Posture:
    """Activate this call's resource owner and predictor policy."""

    def __init__(self, flags, resources=None):
        self.flags = flags or {}
        self.resources = resources

    def __enter__(self):
        self.stack = contextlib.ExitStack()
        try:
            self.stack.enter_context(_POSTURE_LOCK)
            # the call's memo of the texts-only control analyses (lazy: barrier_flow is heavy)
            import barrier_flow
            import silicon_rules
            import stall_laws
            self.stack.enter_context(barrier_flow.memo_scope())
            # the call reads one version of the silicon rules and of the WAW law's inputs, and
            # stats their files once
            self.stack.enter_context(silicon_rules.pinned())
            self.stack.enter_context(stall_laws.pinned_law_inputs())
            if self.resources is not None:
                rw, deps = self.resources
                self.stack.enter_context(rw.activate())
                self.stack.enter_context(deps.activate())
            return self.stack.enter_context(predict_stall.call_policy(self.flags))
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)


@contextlib.contextmanager
def share_scope(identity=None):
    """Keep the whole-kernel analyses every engine call keeps for itself (barrier_flow's
    ``memo_scope``: the scoreboard scans, the CFG's transfers, the floor answers verify_kernel's
    walks ask, the stall pass's RAW edge latencies outside hardware mode and hazard_surface's
    verify_kernel records) until this block ends, so the calls inside share them. kerneltools opens
    one per kernel of an apply, and KernelScope's patch_cubin one around a whole patch, which the
    kernels' blocks inside it join; a child forked inside it reads the parent's answers and keeps
    its own.

    ``identity``, a callable giving the verifier identity the caller reads (None while it cannot
    be named), also keeps the floor chain's answers in this process beyond the block, under that
    identity (floor_memo), and a child forked inside the block hands its own back with
    ``floor_memo.taken()`` for the parent's ``floor_memo.merge()``. The outermost block that names
    an identity keys every floor answer inside it, and a block that names none opens no floor memo:
    kerneltools names one for each kernel, and KernelScope's block around a whole patch names none,
    so each kernel's block inside it keys on its own identity. The floor memo outlives the block
    under an identity that sees files, not memory, so a test that patches the floor chain's code
    between two blocks under one identity calls floor_memo.clear() first.

    The contract: a kept answer's key holds its arguments and everything it reads that can
    change during the block (the classifier, the landings and traps, the environment, the
    dependency catalog, the predictor policy's flags, the timing law's branch bounds, and the
    floor chain with its maps' revisions, verify_schedule.floor_key, or the stall pass's tables
    by the very object, kernel_floors._edge_key, whose plain maps nothing writes after they are
    built). The solver's code and module tables are taken as fixed for the block, so a test
    patches them before it, never inside it. SASS_SCHED_SHARE_CHECK=1 computes every kept answer
    again and raises barrier_flow.KeptAnswerDiffers on a difference (test_realk runs with it on).

    The block also keeps the loader's engine stamps (scope_stamps, loader._entry), so the calls
    inside the outermost block compare engines with one kept stamp of the bundle's files and stamp
    them again only when it does not answer: new bytes at a bundle path while the block is open, a
    file rewritten in place or a link on its path moved, are seen by the next outermost block, by
    the next call outside any block, or once a check in the block finds an engine built under
    them. The outermost block keeps them. A child forked inside the block serves from its own copy
    of them, as they stood at the fork, until the child itself leaves the outermost block, which a
    child that runs in a copied context or exits inside the block never does. So a forked child
    must not check an engine for a new patch after the parent's block has ended."""
    import barrier_flow
    import floor_memo
    kept = None if scope_stamps() is not None else _ScopeStamps()
    token = None if kept is None else _SCOPE_STAMPS.set(kept)
    try:
        with barrier_flow.memo_scope(), \
                (floor_memo.scope(identity) if identity is not None else contextlib.nullcontext()):
            yield
    finally:
        if kept is not None:
            kept.open = False
            kept.clear()
            _SCOPE_STAMPS.reset(token)


def fork_locks() -> tuple:
    """The locks an engine call may take that a fork must hold: the posture lock, the stall verifier's
    timing lock, the row reading's build lock (rowrw), the scheduler loader's build lock, and the native
    bridge locks. One another thread held at the fork would stay held in the child forever, so a caller
    forks only while it can take every one of them without waiting (Scheduler.beside, kerneltools'
    sched._fork_locks). Each is an RLock, so the child's thread, which forked holding them, still owns them."""
    import verify_schedule
    from . import loader, rowrw
    return (_POSTURE_LOCK, verify_schedule._TIMING_LOCK, rowrw._LOCK, loader._LOCK, *rs_backend.fork_locks())


def kept_answer_key(texts, engine=None):
    """``(key, held)``: what the walk and CFG of ``texts`` read besides the texts, for a caller that
    keeps their answers past one share_scope (kerneltools' per-session caches), and the objects
    such a kept answer must keep alive so no id in the key is reused; ``(None, None)`` when some part
    cannot be read, and the caller keeps nothing then. The key follows share_scope's contract:
    - the jump-table landings and given traps in scope for ``texts`` and for their RET-normalized
      texts, which the return-address proofs walk (retaddr.normalized_texts), looked up by
      cfg.function_key as build_cfg and proven_landings do, so another program's entries in scope,
      such as an edit's beside its input's, do not split the key;
    - what an engine call reads that can change between calls (barrier_flow.call_reads: the
      environment, the dependency catalog, the predictor policy, the register classifier's tables,
      the silicon rules the walk reads, a pinned block's included, and the timing and WAW laws'
      inputs), read inside ``engine``'s own resource scope when one is given, as its walk reads them
      (_Posture).
    A caller adds what it reads itself (kerneltools: the material SM)."""
    try:
        import barrier_flow
        from . import cfg, retaddr
        texts = list(texts)
        progs = [texts]
        if any(retaddr._RET_DISP_RE.match(t or "") for t in texts):
            addrs = [16 * i for i in range(len(texts))]
            progs += [retaddr.normalized_texts(texts, addrs, None, base)
                      for base in ("displacement", "absolute", None)]
        keys = list(dict.fromkeys(cfg.function_key(p) for p in progs))
        lands = cfg.LANDINGS.get() or {}
        land = tuple(tuple(sorted((b, tuple(ts)) for (k, b), ts in lands.items() if k == fk))
                     for fk in keys)
        traps = tuple(None if (g := (cfg._TRAPS.get() or {}).get(fk)) is None else tuple(sorted(g))
                      for fk in keys)
        with contextlib.ExitStack() as stack:
            for res in (getattr(engine, "_resources", None) or ()):
                stack.enter_context(res.activate())
            reads = barrier_flow.call_reads()
        key = (land, traps, reads)
        hash(key)  # a policy flag that is no hashable value keys nothing
        rules = reads[2].objs[0]        # the silicon rules the key holds
        return key, rules
    except Exception:  # noqa: BLE001 - an unreadable part keys nothing
        return None, None


def _in_batch(method):
    """Run a Scheduler method that enters its posture itself (schedule_kernel) as a batch of its
    own, as _with_posture runs the others."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with serve_mode.batch_memo():
            return method(self, *args, **kwargs)
    return run


def _with_posture(method):
    """Run a Scheduler method under its engine's posture; nesting is safe. The call is a batch of
    its own (rsi_core.serve_mode.batch_memo) unless a caller's batch is open, so a request that
    keeps nothing still memoizes within the call, and what it memoized is dropped when the call
    ends. When the Rust scheduler is active on this Scheduler, `_Posture` is skipped so callers never
    contend on `_POSTURE_LOCK` against concurrent Python export builds holding `loader._LOCK`."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with serve_mode.batch_memo():
            if getattr(self, "_rs_enabled", False):
                return method(self, *args, **kwargs)
            with _Posture(getattr(self, "posture", None),
                          getattr(self, "_resources", None)):
                return method(self, *args, **kwargs)
    return run
