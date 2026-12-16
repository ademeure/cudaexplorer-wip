"""``mode_diff`` (contract D3), report-only: the partner mode's fill of the same free rows, diffed against
the words the build applied. Entry points: :func:`_mode_diff` (inline), :class:`GateWaitDiff` (the inline
diff, run while the apply waits for its oracle gate) and :class:`DeferredModeDiff` (a thread the caller
starts and joins when the verify is deferred, or inside :func:`after_reply`). :class:`BesideFills` starts the
partner's fill in a forked child as soon as the pre-fill snapshot exists, so it runs beside the apply.

A diff that raises, even a BaseException such as sass_sched's KeptAnswerDiffers under
``SASS_SCHED_SHARE_CHECK=1``, never fails the build: its report says it failed and why, and the traceback
goes to stderr (:func:`_failed`).

Concurrency: the diff thread can outlive its op. ``prefill_program`` decodes under kernelbox's material SM, a
context variable each decode sets and restores (kerneltools.sassedit.session.material), so a diff on the op's
own thread leaves the apply's SM as it was. Each op takes a generation token; a thread stops, reporting
nothing, once a newer op owns it."""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import os
import sys
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

from rsi_core.idwalk import ShadowMismatch

from . import patch as patch_mod
from . import resident
from .. import toolbox
from .errors import InlineSassError, exact_refusal
from .modes import mode_diff_partner

_MD_GEN_LOCK = threading.Lock()
_MD_GEN = 0


def _md_new_generation() -> int:
    global _MD_GEN
    with _MD_GEN_LOCK:
        _MD_GEN += 1
        return _MD_GEN


def _md_is_current(gen: int) -> bool:
    with _MD_GEN_LOCK:
        return _MD_GEN == gen


def _md_guard(gen: int, done: "threading.Event"):
    """The diff thread's check before touching process globals: still the newest op, still awaited."""
    return lambda: not done.is_set() and _md_is_current(gen)


_AFTER_REPLY: contextvars.ContextVar[bool] = contextvars.ContextVar("inline_sass_mode_diff_after_reply",
                                                                    default=False)


@contextlib.contextmanager
def after_reply():
    """Inside it, a build whose keep=True caller owns the work files leaves its mode diff to a
    DeferredModeDiff even when the verify runs inline, so the reply does not wait for the diff. The
    serve's apply enters it (serve/inline_sass_ops._apply_engine_patch) and settles the diff in its
    background tail, which removes the work files once the diff is done."""
    token = _AFTER_REPLY.set(True)
    try:
        yield
    finally:
        _AFTER_REPLY.reset(token)


def after_reply_wanted() -> bool:
    return _AFTER_REPLY.get()


# Every diff that raised, as "<mode>: <detail>", appended by _failed. The tests' conftest turns a new entry
# into a red test, because a raise that used to fail the build (KeptAnswerDiffers under the tier legs'
# SASS_SCHED_SHARE_CHECK=1) is now only stamped and logged.
FAILURES: List[str] = []


def _log_failure(what: str, e: BaseException) -> str:
    detail = f"{type(e).__name__}: {e}"
    print(f"[inline-sass] MODE DIFF FAILED ({what}): {detail}", file=sys.stderr, flush=True)
    traceback.print_exception(type(e), e, e.__traceback__, file=sys.stderr)
    return detail


def _failed(mode: str, e: BaseException, warnings: List[str]) -> Dict[str, Any]:
    """The report of a diff that raised, in the words the serve's tail stamps for one
    (serve/inline_sass_apply._ModeDiff), which the page shows as "mode diff not computed: the other
    scheduler failed". It is written to stderr with its traceback and to FAILURES, and never raised, since
    the diff is report-only: a KeptAnswerDiffers of the strict check is seen there and in the report."""
    detail = _log_failure(mode, e)
    FAILURES.append(f"{mode}: {detail}")
    warnings.append(f"mode_diff failed: {detail}")
    if type(e).__name__ == "KeptAnswerDiffers":
        _drop_kept_answers()
    return {"status": "skipped", "why": "the other scheduler failed", "detail": detail, "mode": mode}


def _drop_kept_answers() -> None:
    """The strict check (SASS_SCHED_SHARE_CHECK=1) proved one of the share scope's kept answers wrong, and the
    apply goes on in that scope, so every answer the scope keeps (barrier_flow.MEMO) is dropped and computed
    again: a known-bad entry is never read again. Only the diff in the oracle gate's wait (GateWaitDiff) runs
    in the apply's scope, on its own thread; a DeferredModeDiff's thread starts with an empty context, so it
    finds no scope here. Production never runs the check, so it never gets here."""
    flow = sys.modules.get("barrier_flow")
    memo = flow.MEMO.get() if flow is not None else None
    if memo is not None:
        memo.clear()


def _sm_of(arch: str) -> int:
    digits = "".join(c for c in arch if c.isdigit())
    if not digits:
        raise InlineSassError("unavailable", f"arch {arch!r} has no SM number")
    return int(digits)


#: a function of fewer rows fills in the diff itself, because forking a resident engine costs about
#: 0.05 s and its copy-on-write faults slow the apply beside it; KBOX_SCHED_SPECULATE overrides it,
#: as it does kerneltools' own speculation. The same threshold as the accept rule's fills forked beside
#: the apply (sassedit sched.ACCEPT_BESIDE_MIN_ROWS): on a 728-row sm_103a kernel the mode diff took
#: about 310 ms of a warm patch in process and 57 ms forked (docs/perf/EDIT_LOOP.md, "Forked fills")
BESIDE_MIN_ROWS = 600


def _beside_wanted(rows: int) -> bool:
    knob = os.environ.get("KBOX_SCHED_SPECULATE")
    if knob == "0" or (knob is None and rows < BESIDE_MIN_ROWS):
        return False
    # a serve that says its ops may not fork now (fair forks) overrides the knob. Asked last: its check
    # opens the CPU pressure file, which took up to a second on a busy host, and a small function's
    # answer is no without it
    from rsi_core import speculate
    return speculate.allowed()


def _snapshot(path: str):
    """(rows, sha256) of a pre-fill snapshot, its rows counted as lines; None when unreadable."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    return data.count(b"\n"), hashlib.sha256(data).hexdigest()


def _takes_lepc(sched) -> bool:
    """The engine's fill_partial takes the texts' LEPC spelling (an older engine or a test's stand-in
    may not)."""
    import inspect
    try:
        return "lepc" in inspect.signature(sched.fill_partial).parameters
    except (TypeError, ValueError, AttributeError):
        return False


def _fill_args(pre: Dict[str, Any], sched=None):
    """The partner's fill_partial arguments for a pre-fill program: its free rows fill, the rest pin.
    The partner declares the texts' LEPC spelling as KernelBox's fill does (kerneltools.sassedit's
    SCHED_LEPC, the spelling of its sched_texts), so both follow the same proven system calls."""
    free, bars = set(pre["free"]), set(pre.get("bar_pinned") or ())
    pins = [i not in free for i in range(pre["n"])]
    addrs = [16 * i for i in range(pre["n"])]
    # a free row whose scoreboards are pinned (S-) keeps them in the partner's fill too
    kw = {"stall_pin": pins, "bar_pin": [p or i in bars for i, p in enumerate(pins)]}
    if _takes_lepc(sched):
        kw["lepc"] = patch_mod._kbox().SCHED_LEPC
    # the scheduler's own texts: a displacement read as an address is a fake CFG edge (D141)
    return (pre.get("sched_texts") or pre["texts"], pre["his"], addrs), kw


def _fill(sched, beside, args, kw, stopped=None, stale=None):
    """The partner's fill: the child's answer when it printed nothing, else the fill run here. Output
    is never replayed, as in rsi_core.speculate's result(). ``stopped`` True while waiting or before
    a fill here: the child is killed and nothing fills (None), since nobody awaits the diff. ``stale``
    True before a fill here: a newer op owns the engine, so this diff starts no fill of its own (it
    still takes a child's answer, which costs the newer op nothing)."""
    got = beside.wait(stopped) if beside is not None else None
    if stopped is not None and stopped():
        return None                               # whatever came back: nobody awaits it
    if got is None or got[1] or got[2]:
        if stale is not None and stale():
            return None
        return sched.fill_partial(*args, **kw)
    return got[0]


class _Beside:
    """One forked fill and the thread that reaps it the moment it exits. A finished child therefore
    never lingers as a zombie charged against the room later forks need (rsi_core.speculate counts
    every live child), and its stall check runs from the fork, beside the apply. Only that thread
    touches the Speculation; others wait for it or ask it to stop."""

    def __init__(self, spec) -> None:
        self.spec, self.got = spec, None
        self.done, self._stop = threading.Event(), threading.Event()
        try:
            threading.Thread(target=toolbox.carry(self._reap), daemon=True,
                             name="inline-sass-mode-diff-beside").start()
        except RuntimeError:                      # no thread: no answer, the diff fills itself
            spec.cancel()
            self.done.set()

    def _reap(self) -> None:
        try:
            self.got = self.spec.answer(stop=self._stop.is_set)
        finally:
            self.done.set()

    def stop(self) -> None:
        """Kill the child (within a second) and reap it; its answer is then None."""
        self._stop.set()

    def wait(self, stopped=None):
        """The child's ``(value, stdout, stderr)``, or None when it gave none or ``stopped`` turned
        True first (which stops it)."""
        while not self.done.wait(0.25):
            if stopped is not None and stopped():
                self.stop()
                return None
        return self.got


def _verifier_identity() -> Optional[str]:
    """What the partner's fill reads beyond its arguments: the verifier identity (its code, the silicon
    rules and the bundle, kerneltools.sassedit.share_identity), or None when it cannot be named."""
    try:
        return patch_mod._kbox().share_identity()
    except Exception:                               # noqa: BLE001 - None: nothing forks
        return None


class BesideFills:
    """mode_diff's partner fills, started beside the apply (patch_cubin's ``on_prefill``): one forked
    child per function of at least BESIDE_MIN_ROWS rows, from its pre-fill snapshot. :func:`_mode_diff`
    takes a child's answer only for the same snapshot bytes, arch, resident scheduler and verifier
    identity, and fills as it always has otherwise, so the report is the same either way and only
    arrives sooner. Nothing forks while the identity cannot be read, since a later read of None would
    not show a change (as sched._beside_key). A child
    nobody takes is stopped by :meth:`cancel`, and one left behind on an error path runs to its end and
    is reaped then, so none lingers."""

    def __init__(self, arch: str, mode: str, functions) -> None:
        self.arch, self.mode = arch, mode
        self.functions = sorted(set(functions))
        self._by_fn: Dict[str, Dict[str, Any]] = {}
        self._started: List[_Beside] = []

    def start(self, workspace: Dict[str, Dict[str, Any]]) -> None:
        """Start the fills of one apply round's snapshots; a later round's replace an earlier one's,
        once those are reaped (a live child is charged against the room of the next fork; a stop
        takes up to a second). Report-only, so it never raises: a fill it cannot start is the
        diff's to run later."""
        old = self._started
        self.cancel()
        for b in old:
            b.done.wait(2.0)
        try:
            self._start(workspace)
        except Exception:                           # noqa: BLE001 - the diff fills it later
            self.cancel()

    def _start(self, workspace: Dict[str, Dict[str, Any]]) -> None:
        other = mode_diff_partner(self.mode)
        if other == "exact" and exact_refusal(self.arch) is not None:
            return
        if not resident.scheduler_resident(self.arch, other):
            return                                  # the diff starts its warm-up and says so
        sched = resident.scheduler(self.arch, other)
        sm = _sm_of(self.arch)
        ident = None
        for fn in self.functions:
            jsonl = (workspace.get(fn) or {}).get("prefill_jsonl")
            snap = _snapshot(jsonl) if jsonl else None
            if snap is None or not _beside_wanted(snap[0]):
                continue
            ident = ident or _verifier_identity()
            if ident is None:
                return
            # decoded here, on the op's own thread before its apply: the decode sets kernelbox's
            # material SM only while it runs (a context variable), and the child forks with what it decoded
            pre = patch_mod.prefill_program(jsonl, sm)
            args, kw = _fill_args(pre, sched)
            spec = sched.fill_partial_beside(*args, **kw)
            beside = _Beside(spec) if spec is not None else None
            if beside is not None:
                self._started.append(beside)
            self._by_fn[fn] = {"jsonl": jsonl, "sha256": snap[1], "sm": sm, "sched": sched,
                               "identity": ident, "pre": pre, "beside": beside}

    def take(self, fn: str, jsonl: str, sm: int, sched: Any):
        """``(pre, beside)`` started from exactly these snapshot bytes for this resident scheduler under
        this verifier identity, or ``(None, None)``; each function's is taken once. ``beside`` is None
        when no child started."""
        got = self._by_fn.pop(fn, None)
        if got is None:
            return None, None
        snap = _snapshot(jsonl)
        if ((got["jsonl"], got["sm"]) != (jsonl, sm) or got["sched"] is not sched
                or snap is None or snap[1] != got["sha256"]
                or _verifier_identity() != got["identity"]):
            if got["beside"] is not None:
                got["beside"].stop()
            return None, None
        return got["pre"], got["beside"]

    def cancel(self) -> None:
        """Stop every child, taken or not; a finished one's answer stays with whoever took it."""
        self._by_fn = {}
        started, self._started = self._started, []
        for b in started:
            b.stop()


def _partner_seam_waits(pres, fn: str, pre: Dict[str, Any], res: Any, sm: int, warnings: List[str],
                        still_current: Optional[Callable[[], bool]] = None
                        ) -> Tuple[List[int], Optional[str]]:
    """The partner fill's wait masks after the seam placement apply-project gives the applied mode's
    fill (sassedit seam_waits_of_fill), so both columns place the inherited region-entry waits the same
    way, and how those waits stand: None when the program inherits none or the fill failed, "placed",
    or "unplaced: <why>". The diff stamps that status on the function, because the serve's background
    step records only the stamp, never the warnings, and an unplaced column shows the fill's own masks.
    The warning says the same for the CLI. A diff that a newer op made stale while this function filled
    still reports the fill, but does not queue on the engine lock behind that op for the placement."""
    from rsi_core import ctrl
    raw = list(res.watdb)
    if not getattr(res, "ok", True) or not any("AUTOSEAM=" in str(a) for a in pre.get("attrs") or ()):
        return raw, None

    def unplaced(why: str, said: str = "") -> Tuple[List[int], str]:
        warnings.append(f"mode_diff: the partner column shows {fn}'s inherited seam waits unplaced: "
                        f"{said or why}")
        return raw, "unplaced: " + why

    if still_current is not None and not still_current():
        return unplaced("a newer op started while it filled")
    try:
        his = res.packed_his(pre["his"])
        words = [(w & ((1 << 64) - 1)) | (int(h) << 64) for w, h in zip(pre["words"], his)]
        ws = pres.workspace.get(fn) or {}
        cubin = (os.path.join(pres.dump_dir, ws["cubin_dir"], "cubin.cubin")
                 if pres.dump_dir and ws.get("cubin_dir") else None)
        out, report = patch_mod._kbox().seam_waits_of_fill(words, pre["attrs"], sm=sm,
                                                           input_words=pre["words"],
                                                           cubin_path=cubin, kernel=fn)
    except MemoryError:                               # never masked (serve/inline_sass_ops.engine_call)
        raise
    except Exception as e:                            # a diff never blocks; the stamp gets no paths
        return unplaced(f"the placement failed ({type(e).__name__})", f"the placement failed: {e}")
    # "unchanged": every inherited wait already sits on its first reader, the region's entry row
    if report.get("status") not in ("optimized", "unchanged"):
        return unplaced(str(report.get("reason") or report.get("status")
                            or "the placement kept its baseline"))
    return [ctrl.get(w, "wait") for w in out], "placed"


def _control(stall, yld, wr, rd, wait) -> Dict[str, int]:
    return {"stall": int(stall), "yield": int(yld), "wr_barrier": int(wr),
            "rd_barrier": int(rd), "wait_mask": int(wait)}


def _mode_diff(pres: "patch_mod.PatchResult", instances_by_fn: Dict[str, int],
               *, arch: str, mode: str, warnings: List[str],
               still_current=None, beside: Optional[BesideFills] = None,
               abandoned=None) -> Optional[Dict[str, Any]]:
    """The other mode's fill_partial on the same pre-fill program and pins, diffed against the applied words
    of the free rows. Never a cold-scheduler stall: a non-resident partner comes back ``{"status":
    "warming"}`` and starts loading. ``still_current`` False: stop and report nothing. ``beside``: the
    fills started beside the apply, taken where they match; every one left is stopped on the way out.
    ``abandoned`` True while waiting for one: nobody awaits the diff, so its child is stopped and it
    reports nothing (a superseded diff instead takes the answer of the child already filling this
    function, but starts no fill of its own)."""
    try:
        return _diff(pres, instances_by_fn, arch=arch, mode=mode, warnings=warnings,
                     still_current=still_current, beside=beside, abandoned=abandoned)
    # never masked (serve/inline_sass_ops.engine_call), nor a shadow-strict difference (a test failure)
    except (KeyboardInterrupt, MemoryError, ShadowMismatch):
        raise
    except BaseException as e:      # noqa: BLE001 - report-only: stamped and logged (_failed)
        return _failed(mode, e, warnings)
    finally:
        if beside is not None:
            beside.cancel()


def _diff(pres, instances_by_fn, *, arch, mode, warnings, still_current, beside, abandoned):
    if still_current is not None and not still_current():
        return None
    other = mode_diff_partner(mode)
    no_exact = exact_refusal(arch) if other == "exact" else None
    if no_exact is not None:
        # no exact scheduler exists here to diff against: say so, warm none
        return {"status": "unsupported", "mode": mode, "other": other,
                "why": no_exact}
    if not resident.scheduler_resident(arch, other):
        started = resident.warm_async(arch, other)
        warnings.append(
            f"mode_diff deferred: the {other} scheduler is cold; its load "
            + ("was started in the background"
               if started else "is already warming")
            + " — re-run the op for the diff")
        return {"status": "warming", "mode": mode, "other": other}
    try:
        sched = resident.scheduler(arch, other)
    except InlineSassError as e:
        warnings.append(f"mode_diff skipped: {e}")
        return None
    sm = _sm_of(arch)
    out: Dict[str, Any] = {"mode": mode, "other": other, "functions": {}}
    total_primary = total_other = 0
    failed: Dict[str, str] = {}                       # fn -> the partner fill's error, a per-function skip
    for fn in sorted(instances_by_fn):
        ws = pres.workspace.get(fn) or {}
        jsonl = ws.get("prefill_jsonl")
        redump_bin = ws.get("redump_bin") or ws.get("applied_bin")
        if not jsonl or not redump_bin:
            warnings.append(f"mode_diff skipped for {fn}: pre-fill snapshot "
                            "or applied-words bin missing")
            continue
        if still_current is not None and not still_current():
            return None
        pre, child = beside.take(fn, jsonl, sm, sched) if beside is not None else (None, None)
        if pre is None:
            pre = patch_mod.prefill_program(jsonl, sm)
        applied = patch_mod.applied_controls(redump_bin)
        if len(applied) != pre["n"]:
            warnings.append(
                f"mode_diff skipped for {fn}: applied program has "
                f"{len(applied)} rows, pre-fill has {pre['n']}")
            continue
        free = set(pre["free"])
        args, kw = _fill_args(pre, sched)
        try:
            res = _fill(sched, child, args, kw, abandoned,
                        None if still_current is None else (lambda: not still_current()))
        except MemoryError:                           # never masked (serve/inline_sass_ops.engine_call)
            raise
        except Exception as e:                        # a diff never blocks; the record keeps the reason
            warnings.append(f"mode_diff({other}) failed for {fn}: {e}")
            failed[fn] = _log_failure(f"{mode}, the {other} fill of {fn}", e)
            continue
        if res is None:                               # stopped while waiting: nobody awaits it
            return None
        watdb, seams = _partner_seam_waits(pres, fn, pre, res, sm, warnings, still_current)
        row_map = {i: i for i in range(pre["n"])}
        partner_map = row_map
        rows = []
        p_sum = o_sum = 0
        for i in sorted(free & row_map.keys() & partner_map.keys()):
            a = applied[row_map[i]]
            o = _control(res.stalls[i], res.yields[i], res.wrtdb[i], res.readb[i], watdb[i])
            p = _control(a["stall"], a["yield"], a["wr_barrier"], a["rd_barrier"], a["wait_mask"])
            p_sum += p["stall"]
            o_sum += o["stall"]
            rows.append({"row": row_map[i], "sass": pre["texts"][i],
                         mode: p, other: o,
                         "stall_delta": o["stall"] - p["stall"]})
        ok_other = bool(getattr(res, "ok", True))
        out["functions"][fn] = {
            "rows": rows, "free_rows": sorted(row_map[i] for i in free if i in row_map and i in partner_map),
            "stall_" + mode: p_sum, "stall_" + other: o_sum,
            "stall_inflation": o_sum - p_sum,
            "other_ok": ok_other,
            "other_warnings": (list(res.warnings())[:8]
                               if not ok_other and hasattr(res, "warnings")
                               else []),
            "other_floor_layer": getattr(res, "floor_layer", None),
            **({"partner_seams": seams} if seams else {}),
        }
        total_primary += p_sum
        total_other += o_sum
    if failed and not out["functions"]:
        # no function was diffed, so a total would read "would cost 0 stall cy"
        return {"status": "skipped", "why": "the other scheduler failed", "mode": mode,
                "detail": "; ".join(f"{fn}: {d}" for fn, d in failed.items())}
    if failed:
        out["failed_functions"] = failed
    out["stall_" + mode] = total_primary
    out["stall_" + other] = total_other
    out["stall_inflation"] = total_other - total_primary
    return out


class GateWaitDiff:
    """The inline diff, run on the op's thread while apply-project waits for its oracle gate (patch_cubin's
    ``while_gate``). That thread only waits there: 271 ms after a 9 ms re-dump on a later patch of a 728-row
    sm_103a kernel (the median of 15 at load 27), and the diff then took about 380 ms after the apply. The
    diff's inputs are final once the re-dump passed: the pre-fill snapshot, the re-dump's <kernel>.bin and the
    dump's cubin, which nothing after the gate's join writes. It reads none of the gate's own state
    (ctrl_delta's kept cubins, the gate's listing), and asks the nvdisasm door, which is made for concurrent
    callers, only for the dump's own listing (to resolve the snapshot's label targets), never the gate's
    (test_inline_sass_mode_diff_gate_wait.py). The driver takes its answer
    only for the round whose result came back (:meth:`answer`), and only once the apply passed, at the place
    the diff ran before, warnings included, so the report is the one the diff makes there. A partner that is
    not resident yet is left to that place, which starts its warm-up as before. A diff that raised
    answers with its failure (:func:`_failed`), so it is not run again there."""

    def __init__(self, instances_by_fn: Dict[str, int], *, arch: str, mode: str,
                 beside: Optional[BesideFills] = None):
        self._instances_by_fn, self._arch, self._mode, self._beside = instances_by_fn, arch, mode, beside
        self._got = None

    def __call__(self, round_: "patch_mod.GateWait") -> None:
        self._got = None
        if not resident.scheduler_resident(self._arch, mode_diff_partner(self._mode)):
            return
        warnings: List[str] = []
        t0 = time.perf_counter()
        value = _mode_diff(round_, self._instances_by_fn, arch=self._arch, mode=self._mode,
                           warnings=warnings, beside=self._beside)
        self._got = ((round_.dump_dir, round_.redump_dir), value, warnings,
                     round((time.perf_counter() - t0) * 1e3, 1))

    def answer(self, pres) -> Optional[Tuple[Optional[Dict[str, Any]], List[str], float]]:
        """``(diff, warnings, ms)`` made for ``pres``'s own round, or None."""
        got = self._got
        if got is None or got[0] != (pres.dump_dir, pres.redump_dir):
            return None
        return got[1:]


class DeferredModeDiff:
    """The diff on a thread, for a deferred verify or inside :func:`after_reply` (the work files outlive the
    op in both). It is not started
    here: a fill it runs itself would compete with the op's own apply for the GIL (one started beside
    the apply runs in a child, so the thread only waits for it). The result exposes start/finish/
    peek/reap; each stamps ``sched["mode_diff"]`` and ``timings["mode_diff"]``."""

    def __init__(self, pres, instances_by_fn: Dict[str, int], *, arch: str, mode: str,
                 warnings: List[str], sched: Dict[str, Any], timings: Dict[str, Any], gen: int,
                 beside: Optional[BesideFills] = None):
        self._sched, self._timings, self._warnings = sched, timings, warnings
        self._beside = beside
        self._box: Dict[str, Any] = {}
        self._done = threading.Event()          # set when the op stops caring
        self._started = threading.Event()
        t0 = time.perf_counter()
        still_current = _md_guard(gen, self._done)

        def run() -> None:
            self._box["value"] = _mode_diff(pres, instances_by_fn, arch=arch, mode=mode,
                                            warnings=warnings, still_current=still_current,
                                            beside=beside, abandoned=self._done.is_set)
            self._box["ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        self._thread = threading.Thread(target=toolbox.carry(run), daemon=True, name="inline-sass-mode-diff")
        sched["mode_diff"] = None
        timings["mode_diff"] = "overlapped"

    def attach(self, result: Any) -> None:
        result.finish_mode_diff = self.finish
        result.peek_mode_diff = self.peek
        result.start_mode_diff = self.start
        result.reap_mode_diff = self.reap

    def start(self) -> None:
        if not self._started.is_set():
            self._started.set()
            self._thread.start()

    def _stamp(self) -> None:
        self._sched["mode_diff"] = self._box.get("value")
        self._timings["mode_diff"] = self._box.get("ms", 0.0)

    def finish(self, timeout: float = 30.0) -> None:
        self.start()
        self._thread.join(timeout)
        if self._thread.is_alive():
            # the thread outlives the op: stop it before it writes the next op's globals
            self._done.set()
            self._warnings.append("mode_diff timed out; reported as absent")
            self._timings["mode_diff"] = "timeout"
            return
        self._stamp()

    def peek(self, timeout: float = 0.05) -> bool:
        """A soft join: True (and stamped) when the diff is done; never starts or kills the thread."""
        if not self._started.is_set():
            return False
        self._thread.join(timeout)
        if self._thread.is_alive():
            return False
        self._stamp()
        return True

    def reap(self) -> None:
        """Error-path cleanup: an unstarted diff is marked absent, never started just to reap it."""
        if not self._started.is_set():
            self._done.set()
            if self._beside is not None:
                self._beside.cancel()
            self._timings["mode_diff"] = "skipped"
            return
        self.finish()
