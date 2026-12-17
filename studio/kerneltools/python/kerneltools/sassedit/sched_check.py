"""The words check (``sched_check_words``) and the gates on the words an apply ships."""
from __future__ import annotations

import contextlib  # noqa: F401
import contextvars  # noqa: F401
import hashlib  # noqa: F401
import inspect
import os  # noqa: F401
import re
import sys
import time
from collections import Counter

from rsi_core import ctrl as _ctrl

def _human_ctrl_fields(control: dict) -> dict:
    wb = control["wr_barrier"]
    rb = control["rd_barrier"]
    mask = control["wait_mask"]
    return {
        "S": int(control["stall"]), "Y": not control["yield"], "W": None if wb == 7 else int(wb),
        "R": None if rb == 7 else int(rb), "B": [k for k in range(6) if (mask >> k) & 1],
    }


class _SkipScheduler(Exception):
    pass


def sched_check_words(
    words: list[int], *, sm: int | None, label: str = "kernel", origins: list[str] | None = None,
    unset_rows: frozenset[int] = frozenset(), want_scheduler: bool = True,
    reference_words: list[int] | None = None, mode: str | None = None, unsafe_measured=None,
    compiled_own: bool = False, compiled_diagnostics: bool = False,
    compiled_cubin: bytes | None = None,
) -> dict:
    """What the scheduler disagrees with in a kernel whose control words are all pinned as written. Per
    row: ``yours``, ``scheduler``, ``verdict`` (ok | short | over | illegal | unset) and ``why``; a
    scoreboard record is ``short`` when the edit gate would refuse it. ``ok=False`` with ``error`` when
    the engine is unavailable. ``reference_words``: the pre-edit kernel's words, which vouch for the
    TRY_ALLOC drain windows they hold unchanged, as the apply's fill does. ``mode``: the scheduling
    preset whose floors judge the words (default nvidia_mimicry); a lowering needs ``unsafe_measured``,
    its grant. ``compiled_own``: the caller's proof (verdict.compiled) that ``words`` are the compiler's
    own untouched output. The report is then the same, and ``own_accepted`` names the raw, war and waw
    pairs the scheduler accepts as the compiler's own schedule (compiled_own_findings takes them out of a
    findings list). That verify names ``mode`` to the engine as its ``own_preset``, because a preset can
    share its engine's Scheduler (conservative_edits runs the conservative one), which cannot know it.
    ``compiled_diagnostics`` checks the encoded words in the untouched input report. The edited
    comparison uses the ordinary baseline so a newly exposed hazard stays visible.
    ``compiled_cubin`` supplies the original ELF for the entry named by ``label``."""
    if compiled_own and reference_words is not None:
        raise ValueError("compiled_own says the words themselves are the compiler's: pass no reference_words")
    t0 = time.monotonic()
    arch = _sched._sched_arch_for_sm(sm)
    out = _blank_check(len(words), arch)
    if arch is None:
        out["error"] = f"{label}: cubin SM unknown — cannot check the schedule"
        return out
    reason = _sched.sched_unavailable_reason()
    if reason is not None:
        out["error"] = f"scheduler-of-record unavailable: {reason}"
        return out
    # main() clears the active SM after a verb returns: decode with the cubin's own schema
    texts = _sched.decode_texts(words, sm)
    undecoded = [idx for idx, text in enumerate(texts) if text == "<no-variant>"]
    if undecoded:
        out["error"] = (f"{label}: instruction(s) {undecoded[:8]} did not decode with the "
                        "active schema — cannot check the schedule")
        return out
    try:
        engine = (_sched.load_sched_engine(arch) if mode is None and unsafe_measured is None
                  else _sched.load_sched_engine(arch, mode or _sched.DEFAULT_SCHED_MODE,
                                                unsafe_measured=unsafe_measured))
    except ValueError as exc:
        out["error"] = str(exc)
        return out
    reference = reference_words_arg = None
    if reference_words is not None:
        ref_texts = _sched.decode_texts(reference_words, sm)
        if "<no-variant>" not in ref_texts:
            reference = (ref_texts, [w >> 64 for w in reference_words],
                         [16 * idx for idx in range(len(reference_words))])
            reference_words_arg = list(reference_words)
    _check_words(engine, words, texts, origins, unset_rows, want_scheduler, out, reference=reference,
                 reference_words=reference_words_arg,
                 compiled_own=compiled_own, compiled_diagnostics=compiled_diagnostics, mode=mode,
                 compiled_cubin=(compiled_cubin, label) if compiled_cubin is not None else None)
    out["elapsed_ms"] = int((time.monotonic() - t0) * 1000)
    return out


def floor_surface(words: list[int], *, sm: int | None, label: str = "kernel") -> dict:
    """Every pair spaced below its floor in ``words`` as they stand, under the default preset's floors, each
    with the rows that time it: ``{"ok", "error", "texts", "records"}``, a record being ``{family, kind,
    producer, consumer, reg, spacing, floor, path}``, rows counted from 0. It checks only, and changes no
    word (sass_sched's hazard_surface, which verify reads too). ``path`` is None when the walk knows no
    rows for a record. ``ok`` False with ``error`` when the check cannot run."""
    out: dict = {"ok": False, "error": None, "texts": [], "records": []}
    arch = _sched._sched_arch_for_sm(sm)
    if arch is None:
        out["error"] = f"{label}: cubin SM unknown: cannot check the floors"
        return out
    try:
        texts = _sched.decode_texts(words, sm)
        if "<no-variant>" in texts:
            out["error"] = f"{label}: a row did not decode with the active schema: cannot check the floors"
            return out
        engine = _sched.load_sched_engine(arch)
        with _sched._ENGINE_LOCK:
            surface = engine.hazard_surface(texts, [w >> 64 for w in words],
                                            [16 * idx for idx in range(len(words))])
    except Exception as exc:
        out["error"] = f"{label}: the floor check could not run: {type(exc).__name__}: {exc}"
        return out
    out["texts"] = texts
    out["records"] = [{"family": rec.family, "kind": rec.kind, "producer": rec.producer,
                       "consumer": rec.consumer, "reg": rec.reg, "spacing": rec.spacing,
                       "floor": rec.floor, "path": None if rec.path is None else [int(k) for k in rec.path]}
                      for rec in surface if rec.spacing < rec.floor]
    out["ok"] = True
    return out


def _blank_check(n: int, arch: str | None) -> dict:
    """A words check's dict before the scheduler fills it."""
    out: dict = {"ok": False, "engine": "sass_sched", "n": n, "rows": [],
                 "infeasibilities": [], "hazards": [], "barriers": [],
                 "summary": {}}
    if arch is not None:
        out["arch"] = arch
    return out


def _check_words(engine, words, texts, origins, unset_rows, want_scheduler, out: dict,
                 reference=None, reference_words=None, compiled_own=False,
                 compiled_diagnostics=False, compiled_cubin=None, mode=None) -> dict:
    """The scheduler's part of :func:`sched_check_words`, over words already decoded, into ``out``.
    ``reference``: the pre-edit kernel as (texts, his, addrs), already decoded, or None. ``mode``: the
    preset the caller named, or None for the engine's own."""
    check = _WordsCheck(engine, words, texts, origins, unset_rows, out, reference=reference,
                        reference_words=reference_words, compiled_own=compiled_own,
                        compiled_diagnostics=compiled_diagnostics,
                        compiled_cubin=compiled_cubin, mode=mode)
    with _sched._ENGINE_LOCK:
        check.verify_floors()
        check.pin_audit()
        check.written_waits()
        check.scheduler_answer(want_scheduler)
    check.summarize()
    return out


# Above this many rows a check leaves out the per-row "scheduler" column and the "over" verdict: both are
# advisory, and computing them is the largest single pass of a big kernel's check.
SCHEDULER_COLUMN_MAX_ROWS = 4000


# a row keeps its worst verdict
_VERDICT_RANK = {"ok": 0, "unset": 1, "over": 2, "short": 3, "illegal": 4}


class _WordsCheck:
    def __init__(self, engine, words, texts, origins, unset_rows, out, reference=None,
                 reference_words=None, compiled_own=False, compiled_diagnostics=False,
                 compiled_cubin=None, mode=None):
        self.engine, self.words, self.texts, self.out = engine, words, texts, out
        self.unset_rows = unset_rows
        self.reference, self.reference_words = reference, reference_words
        self.compiled_own, self.mode = compiled_own, mode
        self.compiled_diagnostics = compiled_diagnostics
        self.compiled_cubin = compiled_cubin
        self.n = n = len(words)
        self.his = [word >> 64 for word in words]
        self.addrs = [16 * idx for idx in range(n)]
        self.yours = [_human_ctrl_fields(_asm._control_from_word(word)) for word in words]
        self.rows = [{"idx": idx, "addr": self.addrs[idx],
                      **({"origin": origins[idx]} if origins is not None else {}),
                      "text": texts[idx].strip(), "yours": self.yours[idx],
                      "scheduler": None, "verdict": "ok", "why": []}
                     for idx in range(n)]
        self.addr_to_idx = {a: i for i, a in enumerate(self.addrs)}

    def flag(self, idx: int, verdict: str, why: str) -> None:
        if not (0 <= idx < self.n):
            return
        row = self.rows[idx]
        if _VERDICT_RANK[verdict] > _VERDICT_RANK[row["verdict"]]:
            row["verdict"] = verdict
        if why and why not in row["why"]:
            row["why"].append(why)

    def _verify_compiled_own(self, his, stalls, ylds):
        """verify's hazards for the compiler's own untouched words, every record kept, with the pairs
        the scheduler accepts as the compiler's own schedule named in ``out["own_accepted"]``. None when
        the rule cannot run here (an older engine, or the rule raised): the caller then lists as today."""
        if not _sched._takes_kwarg(self.engine, "own_accepted", "verify"):
            return None
        accepted: list = []
        # the preset the caller runs, which the engine cannot know when the preset shares its Scheduler
        # (conservative_edits on the conservative one, Scheduler._own_windows)
        named = ({"own_preset": self.mode}
                 if self.mode and _sched._takes_kwarg(self.engine, "own_preset", "verify") else {})
        try:
            encoded = {}
            if self.compiled_diagnostics and \
                    _sched._takes_kwarg(self.engine, "compiled_words", "verify"):
                encoded["compiled_words"] = self.words
                if self.compiled_cubin is not None and not self.unset_rows and \
                        _sched._takes_kwarg(self.engine, "compiled_cubin", "verify"):
                    encoded["compiled_cubin"] = self.compiled_cubin
            stand = self.engine.verify(self.texts, his, stalls, ylds, self.addrs,
                                       compiled_own=True, own_accepted=accepted, **named, **encoded,
                                       **({"words": self.words} if _sched._takes_kwarg(self.engine, "words", "verify") else {}))
            # A standing hazard on the same consumer, register and kind shares one finding with an
            # accepted pair (check_findings), so that pair is not ``alone`` and its finding stays.
            standing = {(hz.kind, hz.addr, hz.reg) for hz in stand}
            # ``routed``: the verifier timed the pair over a branch (compiled_own.py, ``routes``)
            own = [{"kind": rec.kind, "producer": rec.producer, "consumer": rec.consumer, "reg": rec.reg,
                    "alone": (rec.hazard.kind, rec.hazard.addr, rec.hazard.reg) not in standing,
                    "routed": getattr(rec, "route", None) is not None}
                   for rec in accepted]
            # Keep the accepted records for the edit gate's before-and-after comparison.
            hazards = stand + [rec.hazard for rec in accepted]
        except Exception:
            return None
        self.out["own_accepted"] = own
        return hazards

    def verify_floors(self) -> None:
        out, his = self.out, self.his
        try:
            stalls = [_ctrl.get(h, "stall", hi=True) for h in his]
            ylds = [_ctrl.get(h, "yield", hi=True) for h in his]
            hazards = self._verify_compiled_own(his, stalls, ylds) if self.compiled_own else None
            if hazards is None:     # no proof, or the rule could not run here: today's list
                ref_kw = {}
                if self.reference is not None:
                    ref_kw["reference"] = self.reference
                    if self.reference_words is not None and _sched._takes_kwarg(self.engine, "reference_words", "verify"):
                        ref_kw["reference_words"] = self.reference_words
                hazards = self.engine.verify(
                    self.texts, his, stalls, ylds, self.addrs,
                    **ref_kw,
                    **({"words": self.words} if _sched._takes_kwarg(self.engine, "words", "verify") else {}))
        except Exception as exc:
            hazards = []
            out["verify_error"] = f"{type(exc).__name__}: {exc}"
        for hz in hazards:
            idx = self.addr_to_idx.get(hz.addr)
            rec = {"kind": hz.kind, "addr": hz.addr, "idx": idx, "producer": hz.producer,
                   "consumer": hz.consumer, "reg": hz.reg, "spacing": hz.spacing,
                   "floor": hz.floor}
            out["hazards"].append(rec)
            if idx is not None:
                self.flag(idx, "short",
                          f"{hz.kind} {hz.producer}->{hz.consumer} on {hz.reg}: spacing "
                          f"{hz.spacing} < floor {hz.floor} (short by {hz.floor - hz.spacing})")

    def pin_audit(self) -> None:
        # the engine's pin audit: short pinned stalls, unencodable words, waits it would add (advisory)
        out, n, texts = self.out, self.n, self.texts
        pin_all = [True] * n
        try:
            fill = self.engine.fill_partial(texts, self.his, self.addrs, stall_pin=pin_all,
                                            bar_pin=pin_all,
                                            **_sched._lepc_kw(self.engine, "fill_partial"),
                                            **({"words": self.words} if _sched._takes_kwarg(self.engine, "words", "fill_partial") else {}))
        except Exception as exc:  # report, do not raise
            out["fill_error"] = f"{type(exc).__name__}: {exc}"
            return
        if fill is None:
            return
        for inf in fill.infeasibilities:
            rec = {"rule": inf.rule, "i": inf.i, "j": inf.j, "floor": inf.floor,
                   "achieved": inf.achieved, "reg": inf.reg, "note": inf.note,
                   "text": inf.render(texts)}
            out["infeasibilities"].append(rec)
            self._audit_record(inf)
        for viol in fill.pin_violations:
            out["barriers"].append("advisory: pin audit: " + str(viol))
        for idx in range(n):
            extra = fill.watdb[idx] & ~(_asm._control_from_word(self.words[idx])["wait_mask"])
            if extra:
                sbs = ",".join(str(k) for k in range(6) if (extra >> k) & 1)
                out["barriers"].append(f"advisory: row {idx} @0x{self.addrs[idx]:x}: the "
                                       f"scheduler would also wait on SB{sbs}")
                self.flag(idx, "ok", f"advisory: scheduler would add wait B{sbs}")

    def _audit_record(self, inf) -> None:
        texts, n = self.texts, self.n
        if inf.rule == "encoding":
            self.flag(inf.i, "illegal", inf.render(texts).splitlines()[0])
        elif inf.rule == "scoreboard":
            self.out["barriers"].append("advisory: " + inf.render(texts).replace("\n", " "))
            m = _SB_NOTE_RE.search(inf.note or "")
            if m and not (m.group(1) == "S4" and "floor-met" in m.group(2)):
                # a record the edit gate counts must not read ok
                self.flag(_sb_rows(m.group(1), inf.i, inf.j)[1], "short",
                          "scoreboard %s: %s"
                          % (m.group(1), inf.render(texts).splitlines()[0]))
            else:
                self.flag(inf.i, "ok", "advisory: " + inf.render(texts).splitlines()[0])
        else:
            short_by = (inf.floor - inf.achieved) if (inf.floor is not None
                                                      and inf.achieved is not None) else None
            # verify already named this dependency by register
            already = 0 <= inf.j < n and self.rows[inf.j]["verdict"] == "short"
            self.flag(inf.j, "short",
                      "" if already else
                      f"{inf.rule} dep {inf.reg + ' ' if inf.reg else ''}{inf.i}->{inf.j}: "
                      f"needs spacing >= {inf.floor}, has {inf.achieved}"
                      + (f" (short by {short_by})" if short_by is not None else ""))

    def written_waits(self) -> None:
        # the pin audit checks its own plan, whose waits are add-only, so a dropped wait shipped.
        # The words ship as written, so the verifier's check of them decides.
        out = self.out
        written = []
        try:
            written = self.engine.verify_barriers(
                self.texts, self.his, self.addrs,
                **({"words": self.words} if _sched._takes_kwarg(self.engine, "words", "verify_barriers") else {}),
            )
        except Exception as exc:  # an incomplete check (_check_error)
            out["barrier_error"] = f"{type(exc).__name__}: {exc}"
        carried = {}
        for rec in out["infeasibilities"]:
            m = _SB_NOTE_RE.search(rec.get("note") or "") if rec["rule"] == "scoreboard" else None
            if m:
                carried.setdefault((m.group(1), rec["i"], rec["j"], rec["reg"]), rec)
        for hz in written:
            self._written_record(hz, carried)

    def _written_record(self, hz, carried) -> None:
        out, texts, n = self.out, self.texts, self.n
        i = hz.i if hz.i is not None else -1
        j = hz.j if hz.j is not None else -1
        if hz.rule == "X3" and hz.kind == "cfg-truncated":
            # the walk hit its visit cap; the edit gate refuses this one unchecked state (walk_truncated)
            out["barrier_error"] = truncated_why(hz.note)
            out["barrier_truncated"] = True
            return
        call = hz.rule == "X3" and hz.kind in _WRITTEN_X3
        key = (hz.rule, i, j, hz.reg)
        if key in carried and hz.rule in _WRITTEN_RULES and hz.spacing is not None:
            # for the gate's "no shorter than the input's" test
            carried[key].setdefault("spacing", hz.spacing)
        if not (hz.rule in _WRITTEN_RULES or call) or key in carried:
            return
        # a floor-met S4 is kept for the gate; dropping it hid a pinned ``{S4 R0}`` ATOMG that S2R never
        # waits on
        met = hz.rule == "S4" and "floor-met" in (hz.note or "")
        note = "uncovered scoreboard dep (verify_barriers %s): %s" % (hz.rule, hz.note)
        prod, cons = _sb_rows(hz.rule, i, j)
        text = "\n".join(
            ["[SCOREBOARD] dep %d->%d: no wait of the words as written covers it — %s"
             % (prod, cons, note)]
            + ["  %s [%d]: %s" % (role, k, texts[k].strip())
               for role, k in (("producer", prod), ("consumer", cons)) if 0 <= k < n])
        out["infeasibilities"].append({
            "rule": "scoreboard", "i": i, "j": j, "floor": None, "achieved": None,
            "reg": hz.reg, "note": note, "bar": hz.bar, "as_written": True,
            "sb_kind": hz.kind, "text": text,
            **({"spacing": hz.spacing} if hz.spacing is not None else {}),
            # an X3 at a call names the call: no window is known
            **({"anywhere": True} if call else {})})
        carried[key] = out["infeasibilities"][-1]
        # the apply's scheduler fills a span-less new reader's placeholder word
        soft = cons in self.unset_rows or met
        self.flag(cons, "ok" if soft else "short", "%sscoreboard %s: %s" % (
            "advisory: " if soft else "", hz.rule, text.splitlines()[0]))

    def scheduler_answer(self, want_scheduler: bool) -> None:
        rows, yours = self.rows, self.yours
        try:
            if want_scheduler and self.n > SCHEDULER_COLUMN_MAX_ROWS:
                self.out["scheduler_skipped"] = (
                    "the scheduler column, the over verdict and cycles_scheduler are left out above %d rows, "
                    "because they solve the whole kernel again (about 90 s at 9,860 rows) and no other "
                    "verdict reads them" % SCHEDULER_COLUMN_MAX_ROWS)
                raise _SkipScheduler()
            if not want_scheduler:
                raise _SkipScheduler()
            ks = self.engine.schedule_kernel(
                self.texts, self.his, self.addrs, want_barriers=True,
                **({"words": self.words} if _sched._takes_kwarg(self.engine, "words", "schedule_kernel") else {}),
            )
            gen_bar = ks.wrtdb is not None
            for idx in range(self.n):
                sched = {"S": int(ks.stalls[idx]), "Y": not ks.yields[idx]}
                if gen_bar:
                    wb, rb, wt = ks.wrtdb[idx], ks.readb[idx], ks.watdb[idx]
                    sched.update({"W": None if wb == 7 else int(wb),
                                  "R": None if rb == 7 else int(rb),
                                  "B": [k for k in range(6) if (wt >> k) & 1]})
                rows[idx]["scheduler"] = sched
                if idx in self.unset_rows:
                    self.flag(idx, "unset", "no control span: the scheduler fills this row")
                elif rows[idx]["verdict"] == "ok" and yours[idx]["S"] > sched["S"]:
                    self.flag(idx, "over", f"stall {yours[idx]['S']} > scheduler's {sched['S']}")
        except _SkipScheduler:
            for idx in self.unset_rows:
                self.flag(idx, "unset", "no control span: the scheduler fills this row")
        except Exception as exc:
            self.out["schedule_error"] = f"{type(exc).__name__}: {exc}"
            for idx in self.unset_rows:
                self.flag(idx, "unset", "no control span: the scheduler fills this row")

    def summarize(self) -> None:
        out, rows = self.out, self.rows
        counts = Counter(row["verdict"] for row in rows)
        out["rows"] = rows
        out["ok"] = True
        out["summary"] = {
            "ok": counts.get("ok", 0), "short": counts.get("short", 0),
            # unknown, not none, when the scheduler column was left out
            "over": None if "scheduler_skipped" in out else counts.get("over", 0),
            "illegal": counts.get("illegal", 0),
            "unset": counts.get("unset", 0),
            "cycles_yours": sum(r["yours"]["S"] for r in rows),
            "cycles_scheduler": (sum(r["scheduler"]["S"] for r in rows)
                                 if all(r["scheduler"] for r in rows) else None),
            "barrier_advisories": len(out["barriers"]),
            "verdict": ("illegal" if counts.get("illegal") else "short" if counts.get("short")
                        else "ok"),
        }


_SB_NOTE_RE = re.compile(r"\(verify_barriers (\w+)\): (.*)$", re.S)


# The verify_barriers rules judged on the words as written. CUTLASS's 77_blackwell_fmha
# backward on sm_100a carries 63-203 S1/S4 records, so gates count only what an edit adds. S6 fires
# on no NVIDIA kernel of 42,209 (D159); X3 transfer-unresolved flags real CUTLASS words.
_WRITTEN_RULES = ("S1", "S4", "S6")


# a register event pending into a call the walk cannot follow: the window is the whole kernel
_WRITTEN_X3 = ("call-unresolved", "call-depth")


def _sb_rows(rule: str, i: int, j: int) -> tuple[int, int]:
    """(producer, consumer) of a verify_barriers record; S6 names them in reverse, a one-row record
    (``j`` -1) its row alone."""
    if j is None or j < 0:
        return i, i
    return (i, j) if rule == "S6" else (j, i)


def _opcode(text: str) -> str:
    toks = (text or "").split()
    if toks and toks[0].startswith("@"):
        toks = toks[1:]
    return toks[0].rstrip(";") if toks else ""


LDGSTS_FILL_RULE = "ldgsts-fill"


LDGSTS_FILL_KIND = "ldgsts fill"


def _shortfall(finding: dict) -> int:
    floor, achieved = finding.get("floor"), finding.get("achieved")
    return floor - achieved if floor is not None and achieved is not None else 0


def _severity(finding: dict) -> tuple:
    """Rank for "no worse than the input's": a floor-met S4 below every other record of its pair, then
    shorter spacing worse."""
    if _floor_met(finding):
        # reference_waits keeps an input's floor-met window only at unchanged-or-greater spacing
        sp = finding.get("spacing")
        return (0, -sp if sp is not None else 0)
    return (1, _shortfall(finding))


def _floor_met(finding: dict) -> bool:
    return (finding.get("kind") == "scoreboard S4" and "floor-met" in (finding.get("note") or ""))


def _window_record(finding: dict) -> bool:
    """A producer -> consumer scoreboard window record: not one-row, an X3 at a call, or a guessed
    pairing."""
    return (str(finding.get("kind") or "").startswith("scoreboard ")
            and not (finding.get("single") or finding.get("anywhere") or finding.get("guessed")))

def check_findings(report: dict, *, floor_met: bool = False) -> list[dict]:
    """A ``sched_check_words`` report's dependency findings, one per pair: {kind, producer, consumer,
    reg, floor, achieved, note}; ``single`` marks a one-row record, ``guessed`` a nearest-producer
    pairing. Floor-met S4s (NVIDIA's words trip them by the thousand) stay out unless ``floor_met``.
    A ``sched_refusal`` record's ``owner`` (the mixed mode's "yours" or "compiled") stays on its
    finding, so the refusal's line can say whose finding it is."""
    found = []
    for inf in report.get("infeasibilities") or []:
        rule, i, j = inf["rule"], inf["i"], inf["j"]
        note = inf.get("note") or ""
        if rule == LDGSTS_FILL_RULE:
            # a shared store reaches this LDGSTS with no ``@!PT LDS RZ, [RZ]`` between
            found.append({"kind": LDGSTS_FILL_KIND, "producer": j, "consumer": j, "reg": None,
                          "floor": None, "achieved": None, "note": note, "single": True,
                          **({"owner": inf["owner"]} if inf.get("owner") is not None else {})})
            continue
        if rule == "scoreboard":
            m = _SB_NOTE_RE.search(note)
            sub, note = (m.group(1), m.group(2)) if m else ("?", note)
            if sub == "S4" and "floor-met" in note and not floor_met:
                continue
            producer, consumer = _sb_rows(sub, i, j)
            kind = "scoreboard " + sub
            single = j < 0
        elif rule == "encoding":
            kind, producer, consumer, single = "encoding", i, i, True
        else:
            kind, producer, consumer, single = rule, i, j, False
        found.append({"kind": kind, "producer": producer, "consumer": consumer,
                      "reg": inf.get("reg"), "floor": inf.get("floor"),
                      "achieved": inf.get("achieved"), "note": note,
                      **({"single": True} if single else {}),
                      # the record of the words as written, and whose finding it is
                      **{k: inf[k] for k in ("bar", "as_written", "sb_kind", "anywhere",
                                             "spacing", "owner")
                         if inf.get(k) is not None}})
    named = {(f["producer"], f["consumer"]) for f in found if f["kind"] != "raw_or_dep"}
    uncovered = {(f["producer"], f["consumer"], f["reg"]) for f in found if f["kind"] == "scoreboard S1"}
    spacing = ("raw", "war", "waw")
    found = [f for f in found
             if not (f["kind"] == "raw_or_dep" and (f["producer"], f["consumer"]) in named)
             and not (f["kind"] in spacing
                      and (f["producer"], f["consumer"], f["reg"]) in uncovered)]
    audited = {(f["consumer"], f["reg"], f["kind"]) for f in found}
    audited |= {(c, reg, kind) for p, c, reg in uncovered for kind in spacing}
    texts = [r.get("text") or "" for r in report.get("rows") or []]
    n = len(texts)
    for hz in report.get("hazards") or []:
        c = hz.get("idx")
        if c is None or (c, hz.get("reg"), hz.get("kind")) in audited:
            continue
        if hz.get("kind") == LDGSTS_FILL_RULE:
            if not any(f["kind"] == LDGSTS_FILL_KIND and f["consumer"] == c for f in found):
                found.append({"kind": LDGSTS_FILL_KIND, "producer": c, "consumer": c,
                              "reg": None, "floor": None, "achieved": None, "single": True,
                              "note": "the shared store %s reaches this LDGSTS with no "
                                      "@!PT LDS RZ, [RZ] filler between them"
                                      % hz.get("producer")})
            continue
        back = [(c - d) % n for d in range(1, n)] if n else []
        p = next((k for k in back if _opcode(texts[k]) == hz.get("producer")), c)
        found.append({"kind": hz.get("kind"), "producer": p, "consumer": c,
                      "reg": hz.get("reg"), "floor": hz.get("floor"),
                      "achieved": hz.get("spacing"), "note": "Scheduler.verify",
                      "guessed": True})
    return found


def compiled_own_findings(report: dict, findings: list[dict]) -> tuple[list[dict], int]:
    """``findings`` (check_findings of ``report``) without the pairs the report's ``own_accepted`` names,
    and how many left. Only a raw, war or waw finding whose kind, producer row, consumer row and register
    all match goes, and one whose consumer has another hazard of that kind and register that the
    scheduler did not accept stays. A finding listed from verify's own hazard (``guessed``: its producer
    row is only the nearest row with the producer's opcode) goes by its kind, consumer row and register:
    an accepted pair there with no standing hazard beside it says that every such hazard in the report is
    one the scheduler accepted. Under exact the pin audit lists no pair, so every finding is of that
    sort. For a list shown to a person: the edit gate compares two reports' full findings, so it never
    reads this."""
    own = _own_pairs(report)
    kept = [f for f in findings if not _leaves(f, own)]
    return kept, len(findings) - len(kept)


def compiled_own_routed(report: dict, findings: list[dict]) -> int:
    """How many of the findings that compiled_own_findings takes out of ``findings`` the verifier timed
    over a branch (compiled_own.py, ``routes``). A finding with a guessed producer counts when any
    accepted pair of its kind, consumer and register is one, so the count is never too low."""
    routed = _own_pairs(report, routed=True)
    return sum(_leaves(f, routed) for f in findings)


def _own_pairs(report, routed=False):
    """The accepted pairs a finding may leave for, as (kind, producer, consumer, reg), and each again
    with no producer row, for a finding whose producer row is a guess."""
    pairs = {(a["kind"], a["producer"], a["consumer"], a["reg"])
             for a in report.get("own_accepted") or ()
             if a.get("alone") and (a.get("routed") or not routed)}
    return pairs | {(kind, None, consumer, reg) for kind, _producer, consumer, reg in pairs}


def _leaves(finding, own):
    producer = None if finding.get("guessed") else finding["producer"]
    return (finding["kind"] in ("raw", "war", "waw")
            and (finding["kind"], producer, finding["consumer"], finding.get("reg")) in own)


def own_accepted_line(n: int, routed: int = 0) -> str:
    """The one line that says ``n`` findings left a list as the compiler's own schedule, ``routed`` of
    them pairs that the verifier timed over a branch."""
    line = ("%d dependenc%s below the scheduling floor %s accepted as the compiled kernel's own schedule "
            "(every row's control fields are the compiler's)" % (n, "y" if n == 1 else "ies",
                                                               "is" if n == 1 else "are"))
    if routed:
        line += "; %d of them %s timed over a branch, as compiled by NVIDIA" % (
            routed, "is" if routed == 1 else "are")
    return line

def _check_error(report: dict) -> str | None:
    if not report.get("ok"):
        return report.get("error") or "the check did not run"
    return report.get("fill_error") or report.get("verify_error")


def written_unchecked(report: dict) -> str | None:
    """Why a complete report did not check the words' own waits, or None; only a visit-cap cut refuses."""
    return report.get("barrier_error")


def truncated_why(note: str | None = None) -> str:
    return ("the walk of the words' own scoreboard waits stopped at its visit cap "
            "(X3 cfg-truncated%s)" % (", %s" % note if note else ""))


def words_walk_truncated(words: list[int], *, sm: int | None, label: str) -> str | None:
    """Why the walk of ``words``' own waits stops at its visit cap, or None; for an apply that ran no
    gate."""
    hz, _texts, _why = _words_walk(words, sm=sm)
    return None if hz is None else _walk_cut(hz)


def _words_walk(words: list[int], *, sm: int | None, mode: str | None = None):
    """(records, texts, None) of the walk of ``words``' own waits, or (None, None, why); reads the scoped
    landings."""
    arch = _sched._sched_arch_for_sm(sm)
    if arch is None:
        return None, None, f"no scheduler tables for SM {sm}"
    why = _sched.sched_unavailable_reason()
    if why is not None:
        return None, None, why
    texts = _sched.decode_texts(words, sm)
    bad = [i for i, t in enumerate(texts) if t == "<no-variant>"]
    if bad:
        return None, None, f"row {bad[0]} does not decode with the schema"
    try:
        engine = _sched.load_sched_engine(arch, mode) if mode else _sched.load_sched_engine(arch)
    except ValueError as exc:
        return None, None, f"the scheduler did not load: {exc}"
    his = [w >> 64 for w in words]
    addrs = [16 * i for i in range(len(words))]
    # the producers pending at each X3 call-unresolved, from an engine that names them
    try:
        calls = {} if "calls" in inspect.signature(engine.verify_barriers).parameters else None
    except (TypeError, ValueError):
        calls = None
    # the native walk names no producers: with it on, only a call X3 walks again in Python
    native = getattr(sys.modules.get("verify_barriers"), "native_walk_mode", lambda: "0")() != "0"
    vbkw = {"words": list(words)} if _sched._takes_kwarg(engine, "words", "verify_barriers") else {}
    try:
        with _sched._ENGINE_LOCK:
            hz = engine.verify_barriers(texts, his, addrs, **vbkw,
                                        **({} if native or calls is None else {"calls": calls}))
            if native and calls is not None and any(
                    h.rule == "X3" and h.kind == "call-unresolved" for h in hz):
                hz = engine.verify_barriers(texts, his, addrs, calls=calls, **vbkw)
    except Exception as exc:  # noqa: BLE001 - the caller decides
        return None, None, f"the walk raised {type(exc).__name__}: {exc}"
    return _per_producer(hz, calls or {}), texts, None


def _per_producer(hz, calls: dict) -> list:
    """An X3 call-unresolved as one record per producer pending at its call (j, its scoreboard), so
    the input's own are told from an edit's by row like any record."""
    out = []
    for h in hz:
        got = calls.get(h.i) if h.rule == "X3" and h.kind == "call-unresolved" else None
        out += [h._replace(j=p, bar=b) for p, b in sorted(got)] if got else [h]
    return out


def _walk_cut(hz) -> str | None:
    for h in hz:
        if h.rule == "X3" and h.kind == "cfg-truncated":
            return truncated_why(h.note)
    return None

def _call_graph(texts: list[str]):
    return _call_graph_why(texts)[0]


def _input_walk(words: list[int], *, sm, mode, landings_key):
    """``_words_walk`` of the input, cached per session by its words, ``landings_key`` and
    ``_scoped_cfg_key`` of its texts (the landings and traps in scope, which the walk reads when
    ``landings_key`` is None, and the rest of what it reads)."""
    return _input_walk_impl(words, sm=sm, mode=mode, landings_key=landings_key)


def _original_landings(data, name, words, sm):
    """Use the edit gate's checked targets for this exact compiler cubin and named section."""
    return _original_landings_impl(data, name, words, sm)


from kerneltools.sassedit import session as _session  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import sched_waiver as _waiver  # noqa: E402
from kerneltools.sassedit.landings_base import _CONTROL_ROOTS  # noqa: E402
from kerneltools.sassedit.sched_check_flow import (  # noqa: E402, F401
    _stall,
    _moved,
    _HEX,
    _control_rows,
    _FLOW_ROUTE,
    _control_change,
    _spacing_drop,
    _pair_rewritten,
    _raw_stall,
    _issue_gap,
    _run_stall,
    _window_shrunk,
    _CFG_UNMODELED,
    _CFG_UNMODELED_PREFIXES,
    _followed_cfg,
    _unmodeled_why,
    _unresolved_why,
    _vouched_cfg,
    _CALL_GRAPHS_MAX,
    _scoped_cfg_key,
    _share_check,
    _graphs_equal,
    _call_graph_why,
    _build_call_graph_why,
    _CallGraph,
    _callee_why,
    _call_path_rows,
    _call_reach,
    bsync_resume,
    _back_edges,
    _RUN_ENDS,
    _straight,
    _path_rows,
    _reaches,
    _FLOW_ROOTS,
    _lepc_landings,
    _fwd,
    _lepc_change,
    _graph_rows,
    _routing,
    _flow_diff,
    _reached,
    _flow_rows_changed,
    _LANE_ENDS,
    _closed_regions,
)
from kerneltools.sassedit.sched_check_shipped import (  # noqa: E402, F401
    _input_walk_impl,
    _original_landings_impl,
    _shipped_record_counts,
    _floor_met_s4,
    _s4_window,
    _windowless_finding,
    _windowless_summary,
    _walk_rows,
    covering_edit,
    _spacing_cap,
    _no_worse,
    _INPUT_WALKS_MAX,
    original_landings_scope,
    landings_pair,
    _RET_HEAD_RE,
    _copy_twins,
    _both_landings,
    shipped_hazards,
    _stale_reuse,
    ONE_SIDED_WHY,
    _accepted_record,
    _InputRecords,
    _shipped_hazard,
    _WALK_BY_CALLER,
    walk_judged_by_caller,
    walk_judged_elsewhere,
    walk_truncated,
    window_touches,
    edited_rows,
    pinned_edit_hazards,
    _edit_flow_change,
    _not_the_inputs,
)
