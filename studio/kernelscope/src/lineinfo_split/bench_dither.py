"""The timer phase dither on every timed item KernelScope dispatches (Atlas 4 decision D8).

A launch's end event lands on the GPU's completion tick (2.05 us on an RTX PRO 6000), and the
tick's phase is locked to what the stream ran before, so an undithered time reads in steps of one
tick and a Compare calls any smaller gain PARITY. ``kbox run --bench``, ``kbox sass ab --remote``
and ``kbox climb`` already avoid this with the phase dither (:mod:`kerneltools.phase_dither`), and
the serve does the same at its one dispatch point, ``mcp_exec._dispatch_with_restage``, which
single runs, Compares, bench pairs, program plans and sweeps all go through:

* :func:`apply` returns the items to send: each timed item with the dither kernel first in its
  plan, inside the event pair, and one reference item at the end that times the dither alone
  (:data:`REFERENCE_BENCHTIME_S`). The caller's items stay as they were, so a restage rebuilds
  them and the dither goes on again. A batch of two or more timed items (a Compare's sides and its
  ABBA round copies) gives the reference's time back out of their windows, so a Compare measures
  as long as before; a single timed run measures its reference on top
  (:data:`SINGLE_REFERENCE_BENCHTIME_S`).
* :func:`finish` takes the reference's result out of the raw results and rewrites each dithered
  item's benchmark block to times per launch (``phase_dither.dithered_block``), with ``dithered``
  true only when the phase guard saw the samples spread across ticks.
* The reference is remembered per boundary, GPU type, arch and timing settings
  (:data:`REFERENCE_MEMO_TTL_S`). While one is fresh, a batch goes without its reference and keeps
  its whole windows, and :func:`finish` subtracts from every item the newest remembered reference
  measured on a GPU of the same name (the spin times itself on %globaltimer, so the SM clock does
  not move it). When none matches, it measures the dither alone in one more dispatch, which
  serves the whole batch. A reference in every batch cost a single run 0.2 s on the host and 0.6 s on Modal
 , where an item of another shape runs as a second session.

An item the dither cannot precede is sent as it was, and its block says why in ``on_the_tick`` (a
:data:`REASONS` code): its time sits on the timer tick. So does a dithered item whose guard
failed. A dithered block says ``dithered: true``."""
from __future__ import annotations

import base64
import collections
import hashlib
import json
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional

#: How long the reference item (the dither alone) measures, once per batch of two or more timed
#: items, out of their windows. kbox climb's rounds of 0.05 s agreed with rounds of 0.2 s
#: (analysis/agent_audit/timing_sm120/README.md section 6), and its error cancels between two
#: items of one batch, which subtract the same reference.
REFERENCE_BENCHTIME_S = 0.05
#: The reference beside one timed item, on top of its window: a lone time is absolute, so the
#: reference's error stays in it (the maintainer's ruling 11-02 keeps a single run at 0.25-0.35 s).
SINGLE_REFERENCE_BENCHTIME_S = 0.1
#: The KernelBox capability for per-launch samples (``benchmark.samples``), which let the
#: estimator fence every far sample rather than only the largest.
SAMPLES_CAP = "run_cubin_bench_samples"
#: Why a time sits on the timer tick: a benchmark block's ``on_the_tick`` holds the code, and
#: ``reply.timing.on_the_tick`` these words (serve/timing_verdict.py).
REASONS = {
    "phased": "phased timing runs its own measuring loop, which the dither cannot enter",
    "launches": ("several launches share each event pair (bench.launches), which divides the "
                 "tick among them instead"),
    "sanitizer": "a sanitizer run is not a timing",
    "place": "the launch is placed on several GPUs",
    "source": "the item ships no cubin list for the dither to join",
    "plan": ("the plan has a step the dither cannot precede (a `when` predicate, a background "
             "step, or the server's 256 steps)"),
    "sm": "the cubin's SM could not be read, so no dither kernel was built for it",
    "build": "the dither kernel did not build here (ptxas)",
    "limits": "the dither's kernel and reference item would pass this KernelBox's per-call limits",
    "reference": ("the reference item (the dither alone) brought back no time, so the dither "
                  "could not be subtracted"),
    "ref_gpu": ("the reference item ran on another GPU than this item, so its dither time "
                "could not be subtracted"),
    "echo": ("the worker's kernels echo did not name the dither this item carried, so what "
             "its time holds is unknown"),
    "lone": ("no remembered reference served this batch, and the reference measured on its own "
             "failed"),
    "follow": ("no remembered reference was measured on this GPU, and a run collected after its GPU "
               "wait sends no second batch to measure one (#3618)"),
    "guard": "the dithered samples did not spread across timer ticks, so the phase stayed locked",
    "old": "timed before CUDA Explorer phase-dithered its timings",
}
# Beside phase_dither.REFERENCE_DROP (keys the verify launch judges), the reference leaves out
# power readings, which nobody reads, and samples, which it asks for only where the worker has them
_REFERENCE_DROP = ("power", "samples")
#: How long a reference (the dither alone) serves later dispatches to the same boundary before one
#: is measured again. Sending it with every batch cost a single run 0.2 s on the host and
#: 0.6 s on Modal, which runs an item of another shape as a second session. The dither's own time
#: hangs on the GPU model and the timing settings, which the memo's key and the GPU's name hold. It
#: does not hang on the SM clock, because the spin times itself on %globaltimer (as the reference
#: sent with a batch, whose clock was never checked, already assumed).
REFERENCE_MEMO_TTL_S = 1200.0
#: The newest references kept per key; a batch takes the newest one measured on a GPU of its name.
REFERENCE_MEMO_KEEP = 4
_MEMO_MAX_KEYS = 64
_MEMO: "collections.OrderedDict[str, list]" = collections.OrderedDict()
_MEMO_LOCK = threading.Lock()
#: a dithered block's ``withheld`` when no reference time came back
NO_REFERENCE = REASONS["reference"]
OVER_LIMITS = "limits"
#: KernelBox's most cubins in one item (kernelbox/mcp/validate.py, "cubins per item"): an item
#: already at it has no room for the dither's
MAX_CUBINS_PER_ITEM = 32


@dataclass
class Plan:
    """What :func:`apply` did to one batch: the dithered item indices, why the other timed
    items stay undithered, and the reference item's index in the items sent (the last)."""
    dithered: List[int] = field(default_factory=list)
    skipped: Dict[int, str] = field(default_factory=dict)
    reference: Optional[int] = None
    # dithered item index -> the sha256 of the dither cubin it carries, which the worker's
    # ``kernels`` echo names last; the reference's own under -1
    shas: Dict[int, str] = field(default_factory=dict)
    # dithered items whose caller asked for every launch's time (bench.launch_times)
    keep_samples: List[int] = field(default_factory=list)
    # the reference memo's key for this batch (None: no memo, a reference rides every batch)
    memo_key: Optional[str] = None
    # with the memo fresh, the reference item that was not sent, for finish to send on its own
    # when no remembered reference matches the GPU that ran the batch, and its dither cubin's
    # bytes, so a staged copy the server forgot is staged again
    reference_item: Optional[dict] = None
    reference_raw: Optional[bytes] = None
    # when the memo was read, so a reference fresh as the batch went out still serves it
    applied_at: Optional[float] = None
    # the memo's rows for this batch's key as its follow job got it (:func:`carry`): that job finishes it in a
    # process that remembers no reference (serve/run_follow.py)
    carried: List[dict] = field(default_factory=list)


# A staged cubin reaches the items as ``{"file", "sha256"}``, whose bytes are not at hand when the
# items are sent: mcp_exec.cubin_wire notes each staged cubin's SM here by its sha.
_SM_BY_SHA: "collections.OrderedDict[str, int]" = collections.OrderedDict()
_SM_LOCK = threading.Lock()
_SM_MEMO_MAX = 4096


def note_cubin(sha256: str, raw: bytes) -> None:
    """Remember the SM of a cubin about to ride as a staged reference."""
    from kerneltools import phase_dither as pd
    sm = pd.cubin_sm(raw)
    if sm is None:
        return
    with _SM_LOCK:
        _SM_BY_SHA[sha256] = sm
        _SM_BY_SHA.move_to_end(sha256)
        while len(_SM_BY_SHA) > _SM_MEMO_MAX:
            _SM_BY_SHA.popitem(last=False)


def _sm_of_wire(c) -> Optional[int]:
    from kerneltools import phase_dither as pd
    try:
        if isinstance(c, str):
            # the ELF header's first 72 bytes are enough for e_flags
            return pd.cubin_sm(base64.b64decode(c[:96]))
        if isinstance(c, dict):
            if isinstance(c.get("data_z64"), str):
                return pd.cubin_sm(zlib.decompressobj().decompress(
                    base64.b64decode(c["data_z64"]), 64))
            if isinstance(c.get("sha256"), str):
                with _SM_LOCK:
                    return _SM_BY_SHA.get(c["sha256"])
    except (ValueError, TypeError, zlib.error):
        return None
    return None


def sm_of_items(items: list) -> Optional[int]:
    """The SM the batch's cubins were built for (one dispatch runs on one GPU), or None."""
    for it in items:
        for c in (it.get("cubins") or () if isinstance(it, dict) else ()):
            sm = _sm_of_wire(c)
            if sm is not None:
                return sm
    return None


def why_not(item: dict) -> Optional[str]:
    """The :data:`REASONS` code for why the dither cannot go in front of this timed item, or
    None. Only an item with a benchmark is asked."""
    b = item["benchmark"]
    # NVML power summary readings ride a dithered window, as kbox's do; phased power capture
    # has its own measuring loop, which "phased" covers
    if "phased" in b:
        return "phased"
    if b.get("launches", 1) != 1:
        return "launches"
    if item.get("sanitizer"):
        return "sanitizer"
    plan = item.get("plan") if isinstance(item.get("plan"), dict) else {}
    if item.get("place") is not None or plan.get("gpu_count", 1) != 1 or "multi_gpu" in plan:
        return "place"
    if item.get("kernel_source") is not None or not isinstance(item.get("cubins"), list):
        return "source"
    if len(item["cubins"]) >= MAX_CUBINS_PER_ITEM:
        return OVER_LIMITS
    from kerneltools import phase_dither as pd
    return "plan" if pd.why_not(item) else None


def _dithered(item: dict, cubin_wire, tick_us=None) -> dict:
    """``phase_dither.dither_item`` without its deep copy: a timed item can carry megabytes of
    inline seeds, which the dithered copy shares with the caller's item."""
    from kerneltools import phase_dither as pd
    it = dict(item)
    it["cubins"] = list(item["cubins"]) + [cubin_wire]
    it["func_names"] = list(item.get("func_names") or ()) + [pd.DITHER_KERNEL]
    steps = [dict(st) for st in item["plan"]["steps"]]
    pre = pd.dither_step(len(it["cubins"]) - 1, tick_us)
    first = steps[0]
    # the first step's output clear moves onto the dither, so it still happens untimed
    if "clear_outputs" in first:
        pre["clear_outputs"] = bool(first["clear_outputs"])
    if "poison_clear" in first:
        pre["poison_clear"] = bool(first["poison_clear"])
    first["clear_outputs"] = False
    it["plan"] = dict(item["plan"], steps=[pre] + steps)
    it["benchmark"] = dict(item["benchmark"])
    return it


def reset_memo() -> None:
    """Forget every remembered reference (tests; a serve never needs it)."""
    with _MEMO_LOCK:
        _MEMO.clear()


def _memo_key(scope, sm: int, dither: bytes, ref: dict) -> Optional[str]:
    """The memo's key for a batch: where it goes (``scope``: the boundary and GPU type), the
    dither's arch and its first cubin's bytes (salt 0: a rebuilt spin, from another ptxas or
    template, is another key), and the reference's timing settings (L2 policy, warm-up,
    launches), all but how long it measures."""
    if scope is None:
        return None
    bench = {k: v for k, v in (ref.get("benchmark") or {}).items()
             if k not in ("benchtime",) + _REFERENCE_DROP}
    spin = hashlib.sha256(dither).hexdigest()[:16]
    return json.dumps([scope, sm, spin, bench], sort_keys=True, default=str)


def _gpu_name(res) -> Optional[str]:
    """The GPU's name a result reports, or None."""
    g = res.get("gpu") if isinstance(res, dict) else None
    name = g.get("name") or g.get("device_name") if isinstance(g, dict) else None
    return name if isinstance(name, str) and name else None


def _memo_fresh(key: Optional[str]) -> bool:
    if key is None:
        return False
    now = time.monotonic()
    with _MEMO_LOCK:
        return any(now - e["t"] < REFERENCE_MEMO_TTL_S for e in _MEMO.get(key, ()))


def _memo_put(key: Optional[str], ref: dict) -> None:
    """Remember a reference that came back, with the GPU it ran on. One whose GPU the worker did
    not name is not remembered, so such a worker keeps a reference in every batch."""
    if key is None:
        return
    name = _gpu_name(ref)
    if name is None:
        return
    with _MEMO_LOCK:
        rows = _MEMO.pop(key, [])
        rows.append({"bench": ref["benchmark"], "name": name, "t": time.monotonic()})
        _MEMO[key] = rows[-REFERENCE_MEMO_KEEP:]
        while len(_MEMO) > _MEMO_MAX_KEYS:
            _MEMO.popitem(last=False)


def carry(plan: Optional[Plan]) -> None:
    """A batch that went without its reference is left to a follow job, which finishes it in another
    process: hand it the memo's rows for its key, so it subtracts the reference this process would."""
    if plan is not None and plan.reference is None and plan.memo_key is not None:
        with _MEMO_LOCK:
            plan.carried = list(_MEMO.get(plan.memo_key, ()))


def _memo_pick(key: Optional[str], name, at: Optional[float] = None, carried=()) -> Optional[dict]:
    """The newest remembered reference block measured within the TTL of ``at`` (the moment the
    batch went out without a reference; now by default) on a GPU named ``name``, among this
    process's memo and the rows ``carried`` from the process that sent the batch, or None. Both
    read one monotonic clock, the host's."""
    if key is None or name is None:
        return None
    now = time.monotonic() if at is None else at
    with _MEMO_LOCK:
        rows = sorted(list(_MEMO.get(key, ())) + list(carried), key=lambda e: e["t"])
    for e in reversed(rows):
        if now - e["t"] < REFERENCE_MEMO_TTL_S and e["name"] == name:
            return e["bench"]
    return None


def _lone_reference(plan: "Plan", name, reference_dispatch, results) -> tuple:
    """``(reference block, None)`` from the dither alone in a dispatch of its own, remembered for
    the next batches, or ``(None, (code, detail))`` saying why there is none."""
    if plan.reference_item is None or reference_dispatch is None:
        return None, ("reference", None)
    from .kbox_shapes import sum_batch_timing
    one = None
    try:
        one = reference_dispatch(plan.reference_item, plan.reference_raw)
    except Exception as e:        # noqa: BLE001 — a refusal or cancel names itself below
        return None, ("lone", str(e)[:300] or type(e).__name__)
    finally:
        # Count the reference once even if its benchmark is unusable. The items
        # share one envelope, so compute the combined totals before updating it.
        books = [r["_envelope"] for r in results
                 if isinstance(r, dict) and isinstance(r.get("_envelope"), dict)]
        if books:
            ref = one.get("_envelope") if isinstance(one, dict) else None
            totals = sum_batch_timing([books[0], ref if isinstance(ref, dict) else {}], 2)
            for book in books:
                book.pop("batch_timing", None)
                book.update(totals)
    if not _ran(one):
        err = one.get("error") if isinstance(one, dict) else None
        msg = err.get("message") if isinstance(err, dict) else err
        return None, ("lone", str(msg)[:300] if msg else "it brought back no time")
    if not _is_reference(one, plan.shas.get(-1)):
        return None, ("lone", "the worker's echo says it timed another kernel")
    if _gpu_name(one) != name:
        return None, ("ref_gpu", None)
    _memo_put(plan.memo_key, one)
    return one["benchmark"], None


def apply(items: list, *, samples: bool, wire=None, limit_refusal=None, memo_scope=None):
    """``(items to send, Plan)``: every timed item of ``items`` dithered, the reference item
    appended; ``items`` itself is not changed. ``samples``: ask for per-launch samples (the
    worker advertises them). ``wire`` turns a dither cubin into its wire form
    (``mcp_exec.cubin_wire``: staged or compressed), else it rides inline. ``limit_refusal``
    (items -> why or None): the server's per-call limits, which the dither must not cross.
    ``memo_scope`` (the boundary and GPU type): while a reference measured there is fresh, the
    batch goes without one (:data:`REFERENCE_MEMO_TTL_S`)."""
    from kerneltools import phase_dither as pd
    plan = Plan()
    timed = [i for i, it in enumerate(items)
             if isinstance(it, dict) and isinstance(it.get("benchmark"), dict)]
    for i in timed:
        why = why_not(items[i])
        if why is not None:
            plan.skipped[i] = why
    todo = [i for i in timed if i not in plan.skipped]
    if not todo:
        return items, plan
    sm = sm_of_items([items[i] for i in todo])
    if sm is None:
        plan.skipped.update((i, "sm") for i in todo)
        return items, plan
    try:
        # one salt per item: identical dither bytes in two items would split KernelBox's
        # grouped session (pd.dither_ptx)
        raws = [pd.dither_cubin("sm_%d" % sm, salt=k) for k in range(len(todo) + 1)]
    except pd.DitherError:
        plan.skipped.update((i, "build") for i in todo)
        return items, plan
    enc = wire or (lambda raw: base64.b64encode(raw).decode("ascii"))
    times = [float(items[i]["benchmark"].get("benchtime", 1.0)) for i in todo]
    total = sum(times)
    ref = pd.reference_item(items[todo[0]], cubin=raws[-1])
    plan.memo_key = _memo_key(memo_scope, sm, raws[0], ref)
    plan.applied_at = time.monotonic()
    memo = _memo_fresh(plan.memo_key)
    if memo:
        # a remembered reference serves this batch: every window keeps its own length. Another
        # process would send the reference again, so a restart does not hand this batch over.
        from . import kbox_client
        kbox_client.process_shaped()
        ref_s = max(pd.MIN_BENCHTIME_S, min(SINGLE_REFERENCE_BENCHTIME_S, total))
        new_times = times
    elif len(todo) >= 2:
        # a batch of sides gives the reference's time back out of their windows, never below
        # the worker's least window (a tiny Compare then measures up to 10 ms more)
        spare = total - len(todo) * pd.MIN_BENCHTIME_S
        ref_s = max(pd.MIN_BENCHTIME_S, min(REFERENCE_BENCHTIME_S, spare))
        scale = max(0.0, (total - ref_s - len(todo) * pd.MIN_BENCHTIME_S)) / spare if spare > 0 else 0.0
        new_times = [pd.MIN_BENCHTIME_S + max(0.0, t - pd.MIN_BENCHTIME_S) * scale for t in times]
    else:
        ref_s = max(pd.MIN_BENCHTIME_S, min(SINGLE_REFERENCE_BENCHTIME_S, total))
        new_times = times
    sent = list(items)
    for k, i in enumerate(todo):
        it = _dithered(items[i], enc(raws[k]))
        b = it["benchmark"]
        if new_times[k] != times[k]:
            b["benchtime"] = new_times[k]
        if b.get("samples"):
            plan.keep_samples.append(i)
        if samples:
            b["samples"] = True
        sent[i] = it
    ref["cubins"] = [enc(raws[-1])]
    rb = ref["benchmark"] = {k: v for k, v in ref["benchmark"].items() if k not in _REFERENCE_DROP}
    rb["benchtime"] = ref_s
    if samples:
        rb["samples"] = True
    if memo:
        plan.reference_item, plan.reference_raw = ref, raws[-1]
    else:
        sent.append(ref)
    if limit_refusal is not None and limit_refusal(sent) is not None \
            and limit_refusal(items) is None:
        plan.skipped.update((i, OVER_LIMITS) for i in todo)
        plan.reference_item = plan.reference_raw = None
        return items, plan
    plan.dithered = todo
    plan.reference = None if memo else len(sent) - 1
    plan.shas = {i: hashlib.sha256(raws[k]).hexdigest() for k, i in enumerate(todo)}
    plan.shas[-1] = hashlib.sha256(raws[-1]).hexdigest()
    return sent, plan


def _tick_ms(res: dict) -> Optional[float]:
    from kerneltools import ab_verdict as av
    q = av.event_quantum_us(av.gpu_facts(res.get("gpu") or {}))
    return q / 1e3 if q else None


def _ran(res) -> bool:
    b = res.get("benchmark") if isinstance(res, dict) else None
    return (isinstance(res, dict) and res.get("ok") is not False and isinstance(b, dict)
            and isinstance(b.get("iters"), int) and b["iters"] > 0
            and isinstance(b.get("median_ms"), (int, float)) and "withheld" not in b)


def _is_time(key: str) -> bool:
    """A benchmark key that holds a time or a spread of times (the dither's spin is in it)."""
    return (key.endswith(("_ms", "_us", "_ms2", "_us2")) or key in (
        "cv", "wall_cv", "iters", "samples", "samples_ms", "warmup_samples"))


def _is_reference(res: dict, sha: Optional[str]) -> bool:
    """Did the reference item run the dither cubin it was sent? A worker without a ``kernels``
    echo cannot say, and is taken at its word as for every item."""
    from kerneltools import phase_dither as pd
    ks = res.get("kernels")
    if ks is None:
        return True
    return (isinstance(ks, list) and len(ks) == 1 and isinstance(ks[0], dict)
            and (ks[0].get("function"), ks[0].get("cubin_sha256")) == (pd.DITHER_KERNEL, sha))


def _drop_dither_kernel(res, sha: Optional[str]) -> bool:
    """Take the dither out of the worker's ``kernels`` echo, which the serve checks against
    the kernels it submitted (mcp_result kernel_identity): only when the last entry is exactly
    the dither cubin this item carried, so any other difference is still refused there. False
    when an echo came back without it (the item's time then cannot be read); True otherwise,
    a worker with no echo included, as for every item."""
    from kerneltools import phase_dither as pd
    ks = res.get("kernels") if isinstance(res, dict) else None
    if ks is None:
        return True
    if isinstance(ks, list) and ks and isinstance(ks[-1], dict) and sha is not None \
            and (ks[-1].get("function"), ks[-1].get("cubin_sha256")) == (pd.DITHER_KERNEL, sha):
        res["kernels"] = ks[:-1]
        return True
    return False


def _gpu_uuid(res) -> Optional[str]:
    g = res.get("gpu") if isinstance(res, dict) else None
    u = g.get("uuid") if isinstance(g, dict) else None
    return u if isinstance(u, str) and u else None


def finish(plan: Optional[Plan], results, *, reference_dispatch=None, followed: bool = False):
    """The dispatch's raw run_cubin@1 results without the reference item's, each dithered block
    in times per launch and each skipped one marked ``on_the_tick``: rewritten before decoding,
    so every reader downstream sees the same numbers. A batch sent without its reference (the
    memo was fresh) subtracts one remembered reference, the newest measured on a GPU of its
    name, from every item, so the reference's error still cancels between a Compare's sides.
    When none matches, ``reference_dispatch(item, cubin bytes) -> result`` measures the dither
    alone once, and that reference serves the whole batch, as one sent with it would. A batch
    whose timed items all failed sends nothing more, and so does one a pending run's follow job
    collects (``followed``): a second batch would wait outside that run's cancel and hand-over, so
    its times are withheld instead, saying so."""
    if plan is None or results is None:
        return results
    results = list(results)
    ref = None
    if plan.reference is not None and plan.reference < len(results):
        ref = results.pop(plan.reference)
    for i, why in plan.skipped.items():
        b = results[i].get("benchmark") if i < len(results) and isinstance(results[i], dict) \
            else None
        if isinstance(b, dict) and b:
            b["on_the_tick"] = why
    if not plan.dithered:
        return results
    from kerneltools import phase_dither as pd
    echoed = {i: _drop_dither_kernel(results[i], plan.shas.get(i))
              for i in plan.dithered if i < len(results)}
    rb = ref.get("benchmark") if _ran(ref) and _is_reference(ref, plan.shas.get(-1)) else None
    ref_gpu = _gpu_uuid(ref)
    no_ref = ("reference", None)
    if plan.reference is not None:
        if rb is not None:
            _memo_put(plan.memo_key, ref)
    else:
        # one reference for the whole batch, read from the memo once, so every item subtracts
        # the same one even while another thread remembers a newer reference
        ran = [results[i] for i in plan.dithered if i < len(results) and _ran(results[i])]
        names = {_gpu_name(r) for r in ran}
        name = names.pop() if len(names) == 1 else None
        rb = _memo_pick(plan.memo_key, name, plan.applied_at, plan.carried)
        if rb is None and name is not None and followed:
            no_ref = ("follow", None)
        elif rb is None and name is not None:
            rb, no_ref = _lone_reference(plan, name, reference_dispatch, results)
        elif rb is None and ran:
            # the items ran on GPUs of different names, or of none: no one reference stands for them
            no_ref = ("ref_gpu", None)
    for i in plan.dithered:
        res = results[i] if i < len(results) else None
        if not _ran(res):
            continue
        b = res["benchmark"]
        why, detail = (("echo", None) if not echoed.get(i, True) else no_ref if rb is None
                       else ("ref_gpu", None) if plan.reference is not None and ref_gpu
                       and _gpu_uuid(res) not in (None, ref_gpu) else (None, None))
        if why is not None:
            # its times hold the dither's spin as well, so they are never shown as the kernel's
            # every echo stays (L2 preparation, refresh_inputs, the checks), so the echo checks
            # still read what the worker did; only the times and samples go
            res["benchmark"] = {k: v for k, v in b.items() if not _is_time(k)}
            res["benchmark"].update(withheld=REASONS[why] + (f" ({detail})" if detail else ""),
                                    on_the_tick=why)
            continue
        out = pd.dithered_block(b, rb, tick_ms=_tick_ms(res))
        if i in plan.keep_samples:
            # every launch's time, as asked, less what the summary had taken off (the reference's
            # mean, or its median when the guard fell back to medians)
            shift = float(b["min_ms"]) - float(out["min_ms"])
            for key in ("samples", "warmup_samples"):
                moved = pd.shift_samples(b.get(key), shift)
                if moved is not None:
                    out[key] = moved
        if not out.pop("dithered"):
            out["on_the_tick"] = "guard"
        else:
            out["dithered"] = True
        res["benchmark"] = out
    return results
