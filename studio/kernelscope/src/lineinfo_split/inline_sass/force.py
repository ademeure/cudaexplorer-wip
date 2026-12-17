"""``force``: build past the refusals that still leave a runnable cubin (docs/INLINE_SASS.md §20).

Every check still runs. A refusal site asks ``check(err)``: with force off, or a code not in
:data:`FORCEABLE`, the error is raised; otherwise it is recorded (a ``forced:`` warning and an entry in the
``unverified_schedule`` marker) and the site takes the fallback the table names. A request's force covers
the whole build; a block's ``__sass__(force, ...)`` covers its own checks and the build-wide ones.

Under force the spans the author wrote ship as written: every spacing record (a timing floor, NVIDIA's
contract, the guard law) is a warning, never a refusal. A block's own force covers the pairs whose rows sit
in that block. What stays a refusal is what leaves no runnable
cubin or no known schedule (sched_explain._force_why says which, in the author's words):

- a span whose control word cannot be encoded (an ``encoding`` record, such as ``S0`` on a row other than a
  NOP), because no legal word ships it as written;
- a scheduler tier that raised, or failed without a record, because the refusal is then not known in full;
- a scoreboard or pin-plan record, or a pin the plan cannot keep, because the forced re-run in ``exact``
  runs the same scoreboard plan on the same pinned words and refuses them too (shipping one needs a
  scheduler posture that leaves the author's pinned barriers unchecked, which sass_sched has not got);
- a forced re-run that changed the timing of a span the author wrote (``forced_span_changed``: its stall,
  yield, W or R, or a dropped wait), because force ships spans as written or not at all. A wait the re-run
  adds is no refusal: it is about correctness, not spacing, and the warning names the result it waits for
  (shipping a span without a wait it needs is the reported case);
- the hidden-descriptor spacing on sm_80 and sm_89 (``hidden_desc_spacing``), because a global-memory op
  that reads its descriptor pair too soon may use a stale address;
- everything else off :data:`FORCEABLE` (syntax, an undecodable raw word, the assembler, the oracle).

On sm_80 and sm_89 exact has no measured laws and refuses without force; under force the re-run ships in
exact anyway and records ``exact_without_laws`` (modes.exact_forced), so force works on every arch.
"""
from __future__ import annotations

import contextlib
import contextvars
from typing import Any, Dict, Iterable, Iterator, List, Optional

__all__ = ["FORCEABLE", "check", "allow", "on_here", "forcing", "join_blocks", "in_block", "records",
           "warnings_of", "marker", "current", "running", "running_scope"]

# the bypassable refusals and the fallback each takes; the one list
FORCEABLE: Dict[str, str] = {
    "raw_register_not_free":
        "the register is used as written; one above the declared count grows the count to cover it",
    "write_illegal":
        "the row ships as written and overwrites that register",
    "read_illegal":
        "the row ships as written and reads whatever the register holds",
    "write_to_in":
        "the row ships as written and overwrites the in binder's register",
    "proxy_fence_half":
        "the row ships as written, without the MEMBAR.ALL.CTA that fence.proxy.async puts before it",
    "raw_word_touches_binder":
        "the raw word ships as written over the binder's register",
    "raw_footprint_unbounded":
        "the footprint is what sass_rw reports plus clobber(...); the "
        "mask-selected predicates are not reserved",
    "raw_needs_exact":
        "the build keeps its own mode; its floors then judge the raw words "
        "(and a floor refusal is forced too)",
    "ldgsts_guard_removed":
        "no_ldgsts_guard: the block's LDGSTS rows ship without ptxas's three @!PT LDS RZ, [RZ] "
        "rows, so an earlier shared-memory store to the same address can land over the copy",
    "exact_without_laws":
        "the build runs in exact on an arch where exact has no measured laws (sm_80, sm_89): the spans ship "
        "as written, and the rows left to the scheduler take NVIDIA's predicted spacing with no law checking it",
    "width_mismatch":
        "a binder or scratch reference keeps its register, so the operand takes the bits starting there, with a "
        "note: the low bits of a wider one, or the following bits of its value for a narrower part. An operand "
        "that would reach past the value stays refused, because those bits have no defined value",
    "unknown_operand_width":
        "a binder in an operand whose width the R/W model cannot give keeps its registers, with a note, and the "
        "operand takes as many registers from there as the instruction does; a scratch register there stays "
        "refused, because placing it needs its width",
    "driver_locality_table":
        "the block's load of c[0x0][0x40..0xbf] ships as written and reads whatever the driver left in "
        "its locality table for this kernel",
    "sched_floor":
        "a scheduling refusal whose every record is a spacing record (a timing floor, NVIDIA's contract, the "
        "guard law) re-runs once in exact, which has no floor layer and ships the author's spans as written; "
        "each refused dependency is its own warning and marker entry",
}

_CTX: "contextvars.ContextVar[Optional[_Force]]" = contextvars.ContextVar("inline_sass_force", default=None)
_BLOCK: "contextvars.ContextVar[Optional[int]]" = contextvars.ContextVar(
    "inline_sass_force_block", default=None)
_RUNNING: "contextvars.ContextVar[bool]" = contextvars.ContextVar("inline_sass_force_running", default=False)


class _Force:
    def __init__(self, build: bool, blocks: Iterable[int]):
        self.build = bool(build)
        self.blocks = set(blocks)
        self.records: List[Dict[str, Any]] = []

    def covers(self, block: Optional[int]) -> bool:
        if self.build:
            return True
        if block is None:
            return bool(self.blocks)
        return block in self.blocks


@contextlib.contextmanager
def forcing(build: bool = False, blocks: Iterable[int] = ()) -> Iterator[Any]:
    """The per-build force context; nested calls share the outer one, so a build has one record list."""
    outer = _CTX.get()
    if outer is not None:
        # blocks join for the build; a nested build flag lasts only for the nested scope
        was = outer.build
        outer.build = outer.build or bool(build)
        outer.blocks |= set(blocks)
        try:
            yield outer
        finally:
            outer.build = was
        return
    tok = _CTX.set(_Force(build, blocks))
    try:
        yield _CTX.get()
    finally:
        _CTX.reset(tok)


def join_blocks(blocks: Iterable[int]) -> None:
    """Blocks whose own ``force`` is set join the build's context for the rest of the build (no-op outside
    one)."""
    ctx = _CTX.get()
    if ctx is not None:
        ctx.blocks |= set(blocks)


def current() -> Optional["_Force"]:
    """The build's force context, or None outside one."""
    return _CTX.get()


def running() -> bool:
    """True inside driver.run_forced (the one forced run of a build)."""
    return _RUNNING.get()


@contextlib.contextmanager
def running_scope() -> Iterator[None]:
    tok = _RUNNING.set(True)
    try:
        yield
    finally:
        _RUNNING.reset(tok)


@contextlib.contextmanager
def in_block(block_id: Optional[int]) -> Iterator[None]:
    """The block whose checks run now (bind), for a block's own ``force``."""
    tok = _BLOCK.set(block_id)
    try:
        yield
    finally:
        _BLOCK.reset(tok)


def on_here() -> bool:
    """True when force covers the block whose checks run now."""
    ctx = _CTX.get()
    return ctx is not None and ctx.covers(_BLOCK.get())


def allow(code: str, message: str, *, line: Optional[int] = None,
          block: Optional[int] = None, **detail: Any) -> bool:
    """True when force is on here and ``code`` is bypassable: the refusal is recorded and the caller takes
    its fallback."""
    ctx = _CTX.get()
    if ctx is None or code not in FORCEABLE:
        return False
    if block is None:
        block = _BLOCK.get()
    if not ctx.covers(block):
        return False
    rec = {"code": code, "message": str(message),
           **({"line": line} if line is not None else {}),
           **({"block": block} if block is not None else {}),
           **({"detail": detail} if detail else {})}
    key = (code, rec["message"])
    if all((r["code"], r["message"]) != key for r in ctx.records):
        ctx.records.append(rec)
    return True


def check(err: Any, *, block: Optional[int] = None) -> bool:
    """Raise ``err`` unless force bypasses its code here (then True)."""
    if allow(err.code, str(err), line=getattr(err, "line", None), block=block):
        return True
    raise err


def records() -> List[Dict[str, Any]]:
    ctx = _CTX.get()
    return list(ctx.records) if ctx is not None else []


def warnings_of(recs: List[Dict[str, Any]]) -> List[str]:
    return [f"forced: {r['code']}: {r['message']}" for r in recs]


def marker(recs: List[Dict[str, Any]], *, deps: Optional[List[Any]] = None,
           refused_mode: Optional[str] = None,
           shipped_mode: Optional[str] = None,
           base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The ``unverified_schedule`` of a forced build, folding in any
    marker the build already carried."""
    n = len(recs)
    out: Dict[str, Any] = {
        "kind": "forced",
        "reason": f"forced: {n} check{'s' if n != 1 else ''} bypassed",
        # nothing vouches for a forced build
        "guaranteed": False,
        "forced": [dict(r) for r in recs],
        "deps": list(deps or []),
    }
    if refused_mode:
        out["refused_mode"] = refused_mode
    if shipped_mode:
        out["shipped_mode"] = shipped_mode
    if base:
        out["deps"] += [d for d in base.get("deps") or [] if d not in out["deps"]]
        out["also"] = {k: base[k] for k in ("kind", "reason") if k in base}
        for k in ("changes", "note"):
            if base.get(k):
                out[k] = base[k]
        # a below_contract build keeps its label's fields, empty ones included
        for k in ("variant", "pairs", "sites", "law_digest"):
            if k in base:
                out[k] = base[k]
    return out
