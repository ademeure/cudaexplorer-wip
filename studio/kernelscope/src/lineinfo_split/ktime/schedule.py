"""The ``schedule`` request key: how much of the person's kernel ktime may change so that the
scheduler of record can prove the timing build safe, and the label a run carries when it changed.

ktime inserts its clock rows between the kernel's own rows, and the scheduler must then prove that
every pair of rows still keeps its order. The four values say what may change when it cannot:

- ``proven``: only ktime's own rows. A pair the scheduler cannot prove refuses the build, as every
  build did before the reported case.
- ``repair`` (the default): as ``proven`` while every pair proves, so such a kernel builds to the
  same bytes, unless the scheduler raised a compiler row's stall to cover a floor at ktime's edit
  and said so: repair takes exactly that stall when ktime can vouch for the raise
  (``gates.raised_controls``), and labels the run as measured on a changed kernel, with the row.
  ``proven`` never ships a raised stall, and a raise ktime cannot vouch for never ships under any
  value. When a pair is unproven, the refusal is shown first, and ktime then frees that pair's own
  rows of the kernel (their stall, barriers and waits) and builds again. The scheduler must prove
  the result, and the run is labelled as measured on a changed kernel, with every changed row.
  When it still cannot, the refusal is the first build's, from before repair freed any row
 : what repair freed and its last round's refusal are kept under ``detail.repair``.
- ``reschedule``: the scheduler's whole ladder (``barrier-realloc``, then ``full-refill``) may re-solve
  the kernel's control words. The result is proven and labelled as ``repair``'s is, with its tier.
- ``force``: ``proven``'s build first, ktime's own degrade rounds included, so a kernel that can be
  built proven is. Only when that refuses does ktime build again, from what that build's degrade
  settled on, with every unproven pair of the compiler's own rows shipped as it is. The run is
  labelled unverified, and its outputs are compared with the unpatched kernel's, as every run's
  are; a mismatch or a failed run refuses and says the build was forced. Force also ships one kind
  of record that names a single row: the barrier walk's S5 on an mbarrier init
  (SYNCS.EXCH.64), a tcgen05.cp (UTCCP), a tcgen05.mma (UTCQMMA, UTCOMMA or UTCHMMA) or a
  tcgen05.commit (UTCBAR) the compiler left without a read barrier, which reads its registers
  late; such a row is listed with its pc as both the producer and the consumer. A pair that
  touches a row ktime inserted, any other record of one row, or a record that is not the barrier
  walk's still refuses.

Three builds always run as ``proven``, whatever the request says: a hang capture, whose job is the
kernel's own hang, and the stage 2 of a dual copy and of a block range that leaves blocks out (which
refuses "reschedule"), whose stage-1 rows apply-project cannot tell from the kernel's. A
warp-filtered direct capture therefore reaches repair, force and reschedule only through its single
copy (dual_copy "off", or the fallback when the dual copy refuses): a dual copy built under
reschedule records ``used`` "proven" and a warning that says so.

Every surface (the page, the MCP, the SDK and the CLI) takes the same key and values, and reads the
default from ``DEFAULT``.

A run's document carries the outcome as ``doc["schedule"]`` (``outcome``):

    {"asked": "repair",            # the request's value, or DEFAULT
     "used": "repair",             # what the timed kernel was built under
     "verified": True,             # False only when a forced pair or row shipped
     "kernel_changed": True,       # a control word of the kernel's own rows differs from nvcc's
     "tier": "minimal-pin",        # the scheduler's tier(s) that shipped the freed or forced rows
     "label": "Measured on a changed kernel: ...",   # None when nothing changed and all is proven
     "changed_rows": [{"shard": 0, "pc": "0x2d0", "sass": "MOV R19, R8",
                       "before": {"wait_mask": 0}, "after": {"wait_mask": 4}}],
     "forced_pairs": [{"shard": 0, "producer_pc": "0x230", "consumer_pc": "0x2d0",
                       "rule": "WAR", "reg": "R19"}],
     "refusal": "..."}             # the proven build's refusal, when repair took over from it
"""
from __future__ import annotations

import contextlib
import contextvars
from typing import Iterable, List, Optional

from .model import KtimeError

__all__ = ["PROVEN", "REPAIR", "RESCHEDULE", "FORCE", "VALUES", "DEFAULT", "CHANGED_TITLE",
           "UNVERIFIED_TITLE", "validate_schedule", "refuses_before_build", "building", "current",
           "inside_build", "forcing", "forcing_now", "EVERY_ROW", "freeing", "freed_pcs",
           "repair_pcs", "outcome",
           "outcome_of", "label_text", "forced_refusal"]

PROVEN = "proven"
REPAIR = "repair"
RESCHEDULE = "reschedule"
FORCE = "force"
VALUES = (PROVEN, REPAIR, RESCHEDULE, FORCE)
DEFAULT = REPAIR

# The label's first words, the same on the page's banner, the CLI's first line and the MCP reply.
CHANGED_TITLE = "Measured on a changed kernel"
UNVERIFIED_TITLE = "Unverified timing build"


def validate_schedule(value) -> str:
    """The request key ``schedule``: None is ``DEFAULT``. Anything outside ``VALUES`` refuses by
    name, as every planning key does."""
    if value is None:
        return DEFAULT
    if value not in VALUES:
        raise KtimeError("ktime_selection", f"schedule must be one of {', '.join(VALUES)} "
                         f"(default {DEFAULT}), not {value!r}",
                         {"option": "schedule", "value": value})
    return value


def refuses_before_build(value) -> bool:
    """Whether a refusal the planner predicts before any shard is built (a pair every proven build
    refuses, such as an unproven XU cover) may fire for a request whose ``schedule`` is ``value``
    (the request's own value, None for the default). Only ``proven`` refuses that early. Under the
    other values the build itself decides, and when repair cannot prove the result, the build's
    own refusal says so."""
    return validate_schedule(value) == PROVEN


# The value the build in progress runs under (``building``); None outside one, where ``current``
# reads ``proven``, so a caller that never sets it (a hang capture, a check) passes apply-project
# today's flags.
_MODE = contextvars.ContextVar("ktime_schedule", default=None)
# force's second build (driver.builder._force), the only one that ships unproven pairs or single rows
# (``forcing``).
_FORCING = contextvars.ContextVar("ktime_schedule_forcing", default=False)
# The kernel rows repair frees in the build in progress, as pc integers (``freeing``).
_FREED = contextvars.ContextVar("ktime_schedule_freed", default=frozenset())


@contextlib.contextmanager
def building(value):
    """The build inside runs under the request's ``schedule`` (``current``)."""
    token = _MODE.set(validate_schedule(value))
    try:
        yield
    finally:
        _MODE.reset(token)


def current() -> str:
    """The value the build in progress runs under (``proven`` outside a build)."""
    return _MODE.get() or PROVEN


def inside_build() -> bool:
    """Whether a build under ``building`` is in progress: a nested build (the dual copy's
    single-copy fallback) runs inside it rather than starting its own."""
    return _MODE.get() is not None


@contextlib.contextmanager
def forcing():
    """force's second build: apply-project ships the unproven pairs of the compiler's own rows, and
    its unproven single rows of the forms sassedit names (workflow.sched_apply_args). Its
    first build, like every other value's, ships none."""
    token = _FORCING.set(True)
    try:
        yield
    finally:
        _FORCING.reset(token)


def forcing_now() -> bool:
    """Whether the build in progress is force's second build, and not a part of it that builds
    as proven (a dual copy's stage 2)."""
    return _MODE.get() == FORCE and _FORCING.get()


class _EveryRow:
    """``freed_pcs`` under ``reschedule``: every kernel row."""

    def __contains__(self, pc) -> bool:
        return True

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return "EVERY_ROW"


EVERY_ROW = _EveryRow()


@contextlib.contextmanager
def freeing(pcs):
    """Inside, the emitter hands each of these kernel rows' control words to the scheduler of
    record (``freed_pcs``). ``pcs``: ints or "0x..." strings, or EVERY_ROW."""
    token = _FREED.set(pcs if pcs is EVERY_ROW else
                       frozenset(int(p, 16) if isinstance(p, str) else int(p) for p in pcs))
    try:
        yield
    finally:
        _FREED.reset(token)


def freed_pcs():
    """The kernel pcs (ints) the build in progress frees, EVERY_ROW under reschedule, and empty
    otherwise."""
    return _FREED.get()


def repair_pcs(detail: Optional[dict]) -> List[int]:
    """The kernel pcs a ``ktime_sched_verify`` refusal's records name as a pair's producer or
    consumer, sorted: the rows repair frees. An inserted row ("new") is ktime's own and already
    free, so it adds nothing, and its neighbours are not freed for it."""
    out = set()
    for rec in (detail or {}).get("blocking") or ():
        for side in ("producer", "consumer"):
            row = rec.get(side) if isinstance(rec, dict) else None
            pc = row.get("pc") if isinstance(row, dict) else None
            if isinstance(pc, str) and pc.startswith("0x"):
                out.add(int(pc, 16))
    return sorted(out)


def outcome(asked: str, used: str, *, tier: Optional[str] = None, changed_rows=(),
            forced_pairs=(), refusal: Optional[str] = None,
            outputs_match: Optional[bool] = None) -> dict:
    """The run document's ``schedule`` block (the module docstring has its shape)."""
    changed = [dict(r) for r in changed_rows]
    forced = [dict(p) for p in forced_pairs]
    block = {"asked": asked, "used": used, "verified": not forced,
             "kernel_changed": bool(changed), "tier": tier, "changed_rows": changed,
             "forced_pairs": forced, "refusal": refusal}
    block["label"] = label_text(block, outputs_match=outputs_match)
    return block


def outcome_of(plan_summary: Optional[dict], *, outputs_match: Optional[bool] = None) -> dict:
    """The run document's block from a build's ``plan_summary["schedule"]`` (driver.builder's
    ``_scheduled_build``). A build without one ran under ``proven`` terms."""
    ps = (plan_summary or {}).get("schedule") or {}
    return outcome(ps.get("asked", PROVEN), ps.get("used", PROVEN), tier=ps.get("tier"),
                   changed_rows=ps.get("changed_rows") or (),
                   forced_pairs=ps.get("forced_pairs") or (), refusal=ps.get("refusal"),
                   outputs_match=outputs_match)


def label_text(block: dict, *, outputs_match: Optional[bool] = None) -> Optional[str]:
    """The words every surface shows first for a run whose kernel changed or whose build is
    unverified, or None for a run built under ``proven`` terms with nothing changed."""
    forced = block.get("forced_pairs")
    # one row changed in several shards counts once (each shard lists it)
    changed = {r.get("pc") for r in block.get("changed_rows") or []}
    if _distinct_pairs(forced):
        outputs = {True: "Its outputs matched the unpatched kernel's.",
                   False: "Its outputs did NOT match the unpatched kernel's.",
                   None: "Its outputs were not compared with the unpatched kernel's."}[outputs_match]
        return (f"{UNVERIFIED_TITLE}: the scheduler could not prove {_unproven(forced)}, and the "
                f"run went ahead because schedule is \"force\". {outputs}")
    if changed:
        tier = f" (scheduler tier {block['tier']})" if block.get("tier") else ""
        return (f"{CHANGED_TITLE}: ktime changed the control words of {len(changed)} row(s) of "
                f"your kernel{tier} so that the scheduler could prove the timing build safe, so "
                f"these durations are of the changed kernel, not of yours.")
    return None


def _distinct_pairs(forced_pairs) -> set:
    """The forced pairs by their two rows: a pair several shards shipped, or one record per
    register, counts once, in the label and in a forced run's refusal alike."""
    return {(p.get("producer_pc"), p.get("consumer_pc")) for p in forced_pairs or ()}


def _forced_counts(forced_pairs) -> tuple:
    """``(pairs, rows)`` of a forced build, each once (``_distinct_pairs``): a record of one row
    names its row as both the producer and the consumer, so it counts as a row."""
    keys = _distinct_pairs(forced_pairs)
    rows = sum(1 for p, c in keys if p == c)
    return len(keys) - rows, rows


def _forced_nouns(forced_pairs) -> tuple:
    """``(all of them, one of them, every one)``: what a forced build shipped unproven, in a forced
    run's refusal's words: its pairs, its rows, or both."""
    pairs, rows = _forced_counts(forced_pairs)
    return {(False, True): ("rows", "row", "row"),
            (True, True): ("pairs and rows", "pair or row", "pair and row")}.get(
                (pairs > 0, rows > 0), ("pairs", "pair", "pair"))


def _unproven(forced_pairs) -> str:
    """What the scheduler could not prove of a forced build, in the label's and a forced run's
    refusal's words: its pairs and its records of one row (``_forced_counts``)."""
    pairs, rows = _forced_counts(forced_pairs)
    said = []
    if pairs or not rows:
        said.append(f"{pairs} pair(s) of your kernel's rows still keep their order")
    if rows:
        said.append(f"that {rows} row(s) of your kernel, which the compiler left without a read "
                    f"barrier, still read their registers before a later row overwrites them")
    return ", or ".join(said) + (", with" if rows else " with") + " ktime's rows inserted"


def forced_refusal(exc: KtimeError, forced_pairs) -> KtimeError:
    """A forced build's run refusal (runner): the outputs differ from the unpatched kernel's
    (the output gate's ``detail.mismatches``) or a run failed, and an unproven pair or row the
    build shipped can be the cause of either, so the refusal says so first, and how to rule them
    out, each named as the label counts them. The code, detail and step result are
    kept."""
    what = ("its outputs did NOT match the unpatched kernel's"
            if "mismatches" in (exc.detail or {}) else "a run of it failed")
    them, one, every = _forced_nouns(forced_pairs)
    err = KtimeError(exc.code, (
        f"{UNVERIFIED_TITLE}: the scheduler could not prove {_unproven(forced_pairs)}, the run "
        f"went ahead because schedule is \"force\", and {what}, which an unproven {one} can "
        f"cause. To rule the unproven {them} out, run it again with schedule \"repair\" (the "
        f"default) or \"reschedule\": where either can build it, the scheduler has proven every "
        f"{every}, so none ships unproven. {exc}"), dict(exc.detail or {}, schedule="force"))
    if hasattr(exc, "step_result"):
        err.step_result = exc.step_result
    return err
