"""The hardware preset for inline SASS (``sched(hardware)``) and one edit (``--sched hardware``): the
filled rows lowered to the timing law's silicon floors, and the below_contract label of the words that
ship.

sass_sched's hardware mode schedules whole kernels only, so it cannot fill rows around pinned ones
(``fill_partial`` refuses it). The fill therefore runs in nvidia_mimicry, and :func:`lower` then gives
each filled row the stall a whole-kernel hardware schedule chose for it, where that stall is lower. The
lowered words must pass the hardware engine's own checks, its stall floors and its scoreboard walk, with
no finding the nvidia_mimicry words lacked, and every read they put below NVIDIA's contract must be one
the timing law answers at or below the spacing it gets. A lowered row that breaks any of these goes back
to its nvidia_mimicry stall, so the worst case ships the nvidia_mimicry fill, which carries no label
because its bytes are the default build's (plan.py ``_label_below_contract``). Only stalls change:
yields, scoreboards and waits stay as the fill planned them.

Words below NVIDIA's contract may reach a GPU only with a label that says they are not guaranteed,
so the preset is reachable only through the session's
``unsafe_grant``, as nvidia_mimicry+rows is (sched.py ``load_scheduler``).
"""
from __future__ import annotations

import dataclasses

from kerneltools.sassedit import asm as _asm
from kerneltools.sassedit import common as _common
from kerneltools.sassedit import sched as _sched
from kerneltools.sassedit import sched_audit as _audit
from kerneltools.sassedit import session as _session

FACT = "sched_hardware"


def _key(kind: str, h) -> tuple:
    # the whole record, spacing included: a finding the lowering made worse counts as new
    if dataclasses.is_dataclass(h):
        return (kind,) + dataclasses.astuple(h)
    return (kind,) + tuple(h)


class _Judge:
    """The hardware engine's findings on one kernel's words with some rows' stalls replaced."""

    def __init__(self, engine, words, texts, arch):
        self.engine, self.words, self.texts = engine, list(words), list(texts)
        self.n = len(words)
        self.addrs = [16 * i for i in range(self.n)]
        self.law = engine.unsafe
        guard = _audit._contract_guard(arch)
        self.guard = None if isinstance(guard, dict) else guard
        self.guard_why = ("%s (%s)" % (guard.get("state"), guard.get("reason"))
                          if isinstance(guard, dict) else None)

    def words_with(self, stalls: dict) -> list[int]:
        return [_asm._set_control_bits(w, stall=stalls[k]) if k in stalls else w
                for k, w in enumerate(self.words)]

    def explained(self, w, i, reg, spacing) -> bool:
        # a raise-only answer (NVIDIA's code never reads the pair) explains nothing below NVIDIA's
        # contract
        d = self.law.decide(self.texts[w], self.texts[i], reg)
        return d is not None and d.basis != "raise_only" and d.cycles <= spacing

    def findings(self, stalls: dict) -> dict:
        """{finding key: ("reader", row) | ("rows", rows)}: the rows a finding implicates."""
        from sass_sched.api import decode_ctrl
        ws = self.words_with(stalls)
        his = [w >> 64 for w in ws]
        ctl = [decode_ctrl(h) for h in his]
        out: dict = {}
        with _sched._ENGINE_LOCK:
            # a hardware engine runs on conservative's machinery, whose verify also reports the law
            # windows schedule_kernel adds for the exact modes
            vkw = {"words": ws} if _sched._takes_kwarg(self.engine, "words", "verify") else {}
            vbkw = {"words": ws} if _sched._takes_kwarg(self.engine, "words", "verify_barriers") else {}
            for h in self.engine.verify(self.texts, his, [c[0] for c in ctl], [c[1] for c in ctl],
                                        self.addrs, **vkw):
                out[_key("floor", h)] = ("reader", h.addr // 16)
            for h in self.engine.verify_barriers(self.texts, his, self.addrs, **vbkw):
                out[_key("scoreboard", h)] = ("reader", h.j if h.j is not None else self.n)
        if self.guard is not None:
            for w, i, reg, sp, ct, rows, span in _audit.contract_sites(ws, self.guard)[1]:
                if not self.explained(w, i, reg, sp):
                    out[("contract", w, i, reg, sp, ct)] = ("rows", tuple(rows or ()) + tuple(span or ()))
        return out


def lower(words: list[int], rows, *, texts: list[str], arch: str, sm: int | None, label: str,
          explicit_rows=frozenset()) -> list[int]:
    """``words`` (an nvidia_mimicry fill) with each filled row in ``rows`` at the hardware stall, where
    lower and where the hardware engine's checks allow it (module docstring). Notes the
    ``sched_hardware`` fact; refuses when the hardware engine cannot schedule the kernel, never shipping
    the nvidia_mimicry fill under the hardware name unasked."""
    engine = _sched.load_sched_engine(arch, _sched.HARDWARE_MODE)
    n = len(words)
    his = [w >> 64 for w in words]
    try:
        with _sched._ENGINE_LOCK:
            skw = {"words": list(words)} if _sched._takes_kwarg(engine, "words", "schedule_kernel") else {}
            ks = engine.schedule_kernel(list(texts), his, [16 * i for i in range(n)],
                                        want_barriers=False, **skw)
        judge = _Judge(engine, words, texts, arch)
        stall = [_asm._control_from_word(w)["stall"] for w in words]
        # A row among the 25 before a USETMAXREG.TRY_ALLOC keeps its nvidia_mimicry stall (the window of
        # kernel_predict._alloc_window_rows, without its early stop at a branch, so it keeps a few more).
        # The TRY_ALLOC law lives only in the predictor walk, so no check here sees it, and the hardware
        # schedule may pay for its smaller stalls in the window with a larger one that this merge does
        # not take. In one case an IABS drain fell from 35 cycles to 19.
        alloc = {j for k, t in enumerate(texts) if "USETMAXREG" in t and "TRY_ALLOC" in t
                 for j in range(max(0, k - 25), k)}
        want = {k: int(ks.stalls[k]) for k in sorted(set(rows) - set(explicit_rows) - alloc)
                if 0 <= k < n and 1 <= int(ks.stalls[k]) < stall[k]}
        if want and judge.guard is None:
            # without NVIDIA's contract nothing can tell which lowered reads the law must explain
            raise _common.refusal("sched", (
                f"{label}: hardware mode cannot judge its lowered rows, because NVIDIA's contract "
                f"audit is {judge.guard_why}; nothing written. Drop the hardware preset for the "
                "nvidia_mimicry fill, or fix the contract table (sass-isa/timing)"))
        base = set(judge.findings({})) if want else set()
        cur = dict(want)
        while cur:
            new = [v for k, v in judge.findings(cur).items() if k not in base]
            if not new:
                break
            drop = set()
            for how, where in new:
                hit = [k for k in where if k in cur] if how == "rows" else []
                if not hit:
                    # the lowered row nearest before the reader (a loop-carried read: the last one)
                    reader = where if how == "reader" else (max(where) + 1 if where else n)
                    before = [k for k in cur if k < reader]
                    hit = [max(before) if before else max(cur)]
                drop.update(hit)
            for k in drop:
                cur.pop(k, None)
    except Exception as e:
        if getattr(e, "kind", None) is not None:
            raise       # a named refusal (an engine that did not load) keeps its words
        raise _common.refusal("sched", (
            f"{label}: hardware mode could not schedule this kernel ({type(e).__name__}: {e}); "
            "nothing written. Drop the hardware preset for the nvidia_mimicry fill")) from e
    cycles = sum(stall[k] - s for k, s in cur.items())
    _session.note_append(FACT, {"label": str(label), "kernel": _sched._label_kernel(label),
                                "rows": sorted(cur), "cycles": cycles,
                                "kept_nvidia_mimicry": len(want) - len(cur),
                                "law_digest": judge.law.law_digest})
    _session.emit("%s: hardware lowered %d row(s) by %d cycle(s) in all; %d more stayed at nvidia_mimicry "
                  "because the hardware checks did not pass without them"
                  % (_sched._label_kernel(label), len(cur), cycles, len(want) - len(cur)))
    return judge.words_with(cur)


def below_contract_audit(words: list[int], *, sm: int | None, label: str) -> dict:
    """The label of words a hardware fill shipped: each read below NVIDIA's contract whose window holds a
    row the lowering moved, with the timing-law rule that allows it. A read the law does not explain is
    ``unexplained``, which refuses the build."""
    arch = _sched._sched_arch_for_sm(sm)
    if arch is None:
        raise _common.refusal("sched", f"{label}: cubin SM unknown: cannot label "
                                       f"a {_sched.HARDWARE_MODE} build")
    engine = _sched.load_sched_engine(arch, _sched.HARDWARE_MODE)
    rec = _session._RECORD.get()
    facts = [f for f in ((rec.facts.get(FACT) if rec is not None else None) or ())
             if f.get("label") == str(label)]
    moved = set(facts[-1]["rows"]) if facts else set()
    out = {"kind": "below_contract", "guaranteed": False, "mode": _sched.HARDWARE_MODE,
           "label": str(label), "pairs": [], "sites": 0, "changed_rows": len(moved),
           "law_digest": engine.unsafe.law_digest, "unexplained": []}
    if not facts:
        out["unexplained"].append("the hardware lowering left no record for this kernel")
        return out
    guard = _audit._contract_guard(arch)
    if isinstance(guard, dict):
        out["contract"] = "%s (%s)" % (guard.get("state"), guard.get("reason"))
        if moved:
            out["unexplained"].append("NVIDIA's contract audit is %s, so the %d lowered row(s) "
                                      "cannot be judged" % (out["contract"], len(moved)))
        return out
    judge = _Judge(engine, words, _sched.decode_texts(words, sm), arch)
    from sass_sched import full_sig
    texts, sites = _audit.contract_sites(words, guard)
    pairs: dict = {}
    for w, i, reg, sp, ct, rows, span in sites:
        # ``span`` holds the rows of the blocks between a cross-block writer and reader
        if not moved & (set(rows or ()) | set(span or ())):
            continue        # not this lowering's: the verdict's contract audit reports it
        d = judge.law.decide(texts[w], texts[i], reg)
        if d is None or d.cycles > sp:
            out["unexplained"].append(
                "%s -> %s on %s: spacing %d, contract %d, and the timing law gives %s"
                % (texts[w], texts[i], reg, sp, ct, "no answer" if d is None else d.cycles))
            continue
        form = "%s>%s" % (full_sig(texts[w]), full_sig(texts[i]))
        p = pairs.setdefault((form, d.rule), {"form": form, "observed": sp, "contract": ct,
                                              "row": d.rule, "law": d.cycles, "basis": d.basis,
                                              "classes": ["raw"], "sites": 0})
        p["observed"], p["contract"] = min(p["observed"], sp), max(p["contract"], ct)
        p["sites"] += 1
    out["pairs"] = sorted(pairs.values(), key=lambda p: (p["form"], p["row"]))
    out["sites"] = sum(p["sites"] for p in out["pairs"])
    return out
