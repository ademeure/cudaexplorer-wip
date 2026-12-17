"""The def-use check over edited rows (sass_rw operand model)."""
from __future__ import annotations

import bisect
import collections
import threading
import os
import re
import sys

from rsi_core import forksafe
from kerneltools.sassedit import session as _session

_S = _session.current


# Static def-use check, warning-only (--strict-defuse makes it an error). Two silicon bug classes no
# other gate sees: (a) an inserted row reads a register whose def was not inserted with it, often
# the implicit high half of a pair (`IADD.64 R46, R62, R4` reads R63) -> a wild 64-bit base ->
# ILLEGAL_ADDRESS with no sanitizer record; (b) a moved load's destination pair overwrites a register
# still live as an address base. One linear scan over the final row order, with read/write sets
# from the scheduler of record's operand model (sass_rw.classify, validated against nvdisasm life
# ranges), implicit halves included.
#
# no-reaching-def: an inserted row reads a register with no earlier def outside the live-in set
# ({R1}, the ABI stack pointer; parameters arrive through c[0x0]); a defined low anchor is named.
# clobbered-pair-base: an untouched row reads a register whose nearest def is an edited row writing
# it implicitly (a pair/quad member, not its spelled base) over an earlier def, forward or around a
# backward branch. A computed wide value read whole is not one (_defuse_reads_value_whole): `DADD R6,
# R6, R10` then `STG.E.64 ..., R6` hands the store the pair the edit made. Three shapes still warn: a
# reader that names the half (`MOV R30, R7`), a read that starts above the write's base (`LDG.E.128 R4`
# then a store of R6:R7), and any load, because a moved load looks exactly like a wanted one and its
# whole pair may land on a live base (`LDG.E.64 R20, ...` above `LDG.E R22, [R20.64]`).
#
# Path-insensitive by design (anti-false-positive): no CFG, back-edge arcs from current-layout
# displacements, predicates and barriers untracked, CALL/RET no barrier, sass_rw's analytic tier
# only (the learned tier is forced off so results never depend on what loaded earlier).

_DEFUSE_LIVE_IN = frozenset({"R1"})


def _load_sass_rw():
    """The sass_rw operand model, loaded by path under a private name: this box carries a dozen
    sass_rw.py copies, and whichever reached sys.modules first used to win (``no attribute
    'schedule_neutral'`` in long sessions). stall_dir still goes on sys.path for its sibling imports."""
    s = _S()
    if s.sass_rw is not None:
        return s.sass_rw
    stall_dir = _sched.stall_on_path(required=True)
    path = os.path.join(stall_dir, "sass_rw.py")
    try:
        import importlib.util as _ilu
        spec = _ilu.spec_from_file_location("_kbox_sass_rw", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"no import spec for {path}")
        sass_rw = _ilu.module_from_spec(spec)
        sys.modules["_kbox_sass_rw"] = sass_rw  # before exec: self-reference
        spec.loader.exec_module(sass_rw)
    except Exception as exc:
        sys.modules.pop("_kbox_sass_rw", None)
        raise ValueError(
            f"def-use check unavailable: sass_rw not importable from {stall_dir} "
            f"(set SASS_ISA_STALL): {exc}"
        ) from exc
    s.sass_rw = sass_rw
    return sass_rw


def _defuse_tracked(regs) -> list[str]:
    return [reg for reg in regs if reg[0] == "R" or reg.startswith("UR")]


# ``ruleless``: no analytic rule for the row; the scan then takes every named register as read and
# written (the safe direction for a warning) and says so
_ClassifyRW = collections.namedtuple("_ClassifyRW", ("reads", "writes", "ruleless"), defaults=(False,))

# `LEPC Rd[, imm]` writes the 64-bit pc into Rd:Rd+1 and reads no register; sass_rw's analytic tier has no
# rule for it (its synth tier answers), so without this the scan saw only Rd, both ways, and no rule at all
_LEPC_RE = re.compile(r"^(?:@!?U?P(?:\d+|T)\s+)?LEPC\s+R(\d+)\b")

# serializes forced-analytic classify regions: interleaved save/force/restore of LEARNED could memoize a
# learned width. A fork waits for the region to end (the lock is held across every os.fork), because a
# child forked while another thread held it would inherit it held, with LEARNED swapped out, and its own
# def-use scan would wait forever (a plan-ahead child then stalls until speculation gives it up, 20 s).
# It is an RLock so that a fork from the thread that holds it cannot deadlock itself. No region forks.
_DEFUSE_SCAN_LOCK = forksafe.held(threading.RLock())


def _classify_analytic_cached(rw_mod, text: str) -> "_ClassifyRW":
    """classify(text) under the forced analytic state, memoized per rw module; fresh lists out so no scan
    mutates the memo."""
    def _classify(t: str):
        m = _LEPC_RE.match(t.strip())
        if m is not None:
            d = int(m.group(1))
            return [], [f"R{d}", f"R{d + 1}"], False
        try:
            info = rw_mod.classify(t)
        except RuntimeError as exc:
            if type(exc).__name__ != "GuessedRWError":
                raise
            # no analytic rule (a synth-tier-only opcode such as UREDGR): every named register, both ways; a
            # predicate (UTCHMMA's UP0) is no register the scan tracks, and its name has no register number
            named = {f"{m.group(1)}{m.group(2)}" for m in rw_mod.REG_RE.finditer(t)
                     if m.group(2) not in ("Z", "T") and m.group(1) in ("R", "UR")}
            regs = sorted(named, key=_defuse_sort_key)
            return regs, regs, True
        return list(info.reads), list(info.writes), False

    if getattr(rw_mod, "LEARNED", None):
        # a live learned tier changes operand widths: never memoizable under a text key
        reads, writes, ruleless = _classify(text)
        return _ClassifyRW(reads, writes, ruleless)
    memo = rw_mod.__dict__.setdefault("_wf_analytic_classify_memo", {})
    hit = memo.get(text)
    if hit is None:
        reads, writes, ruleless = _classify(text)
        hit = (tuple(reads), tuple(writes), ruleless)
        if len(memo) > 65536:
            memo.clear()
        memo[text] = hit
    return _ClassifyRW(list(hit[0]), list(hit[1]), hit[2])


def _defuse_sort_key(reg: str) -> tuple[str, int]:
    kind = "UR" if reg.startswith("UR") else "R"
    return (kind, int(reg[len(kind):]))


def _defuse_implicit_writes(writes: list[str], named: set[str]) -> set[str]:
    """Written registers that are pair/quad expansion members, not the spelled base of their run, even
    when also named as a source (`LDG.E.64 R20, [R21.64]`: R21 is an implicit dest half)."""
    implicit: set[str] = set()
    by_kind: dict[str, list[int]] = {}
    for reg in writes:
        kind, num = _defuse_sort_key(reg)
        by_kind.setdefault(kind, []).append(num)
    for kind, nums in by_kind.items():
        nums.sort()
        run_start: int | None = None
        prev: int | None = None
        for num in nums:
            if prev is None or num != prev + 1:
                run_start = num
            reg = f"{kind}{num}"
            if num != run_start or reg not in named:
                implicit.add(reg)
            prev = num
    return implicit


def _defuse_pair_anchor(reg: str, named: set[str], reads) -> str | None:
    """The named low half a missing implicit half hangs off: the nearest lower same-kind register spelled
    and read."""
    kind, num = _defuse_sort_key(reg)
    for delta in (1, 2, 3):
        if num - delta < 0:
            break
        cand = f"{kind}{num - delta}"
        if cand in named and cand in reads:
            return cand
    return None


# One row's def-use facts, a pure function of its text under the analytic tier: the tracked reads in scan
# order (sorted, repeats kept), the tracked writes, the implicit writes, the named registers, every read
# (the pair anchor's), the no-rule flag, a backward branch's row delta (None on any other row), and
# whether the row computes its result.
_RowFacts = collections.namedtuple(
    "_RowFacts", ("reads", "writes", "implicit", "named", "all_reads", "ruleless", "back", "computed"))

# The rows known to compute a wide result from their operands. Anything else, a load, an atomic, a barrier's
# state or a clock read, may replace a register pair with something the next row did not ask for, so its
# warning stays.
_DEFUSE_COMPUTED_RE = re.compile(
    r"^(?:@!?U?V?P\w+\s+)?(?:DADD|DFMA|DMUL|FADD2|FFMA2|FMUL2|FRND|[BDHIOQ]G?MMA|U?F2F|U?F2I|U?I2F|IADD|U?IADD3|U?IMAD|"
    r"U?IMNMX|U?MOV|U?SEL)(?:[.\s]|$)")


def _defuse_reads_value_whole(reg: str, reader: "_RowFacts", writer: "_RowFacts", base_kept=None) -> bool:
    """``reg``, an implicit half of ``writer``'s destination, reaches ``reader`` inside one wide operand that
    also holds that destination's spelled base, and ``writer`` computed the value: the reader takes the
    edit's value whole, so no earlier def of the half was shadowed. ``base_kept(base)`` says the base still
    holds the writer's value at the reader; a later write to it leaves the reader a mixed pair."""
    if not writer.computed or reg in reader.named:
        return False
    kind, num = _defuse_sort_key(reg)
    base = num
    while f"{kind}{base - 1}" in writer.writes:
        base -= 1
    if f"{kind}{base}" not in writer.named or (base_kept is not None and not base_kept(f"{kind}{base}")):
        return False  # the row hides its destination, so nothing says the reader asked for it
    for low in range(num - 1, max(num - 8, -1), -1):
        cand = f"{kind}{low}"
        if cand not in reader.all_reads:
            return False
        if cand in reader.named:
            return low <= base
    return False


def _defuse_row_facts(rw_mod, text: str, extra_reads: frozenset[str] = frozenset()) -> "_RowFacts":
    """``text``'s facts, memoized beside the classify memo and on the same terms."""
    memo = (None if extra_reads or getattr(rw_mod, "LEARNED", None)
            else rw_mod.__dict__.setdefault("_wf_defuse_row_memo", {}))
    hit = memo.get(text) if memo is not None else None
    if hit is not None:
        return hit
    info = _classify_analytic_cached(rw_mod, text)
    named = frozenset(f"{m.group(1)}{m.group(2)}" for m in rw_mod.REG_RE.finditer(text)
                      if m.group(2) not in ("Z", "T"))
    writes = tuple(_defuse_tracked(info.writes))
    all_reads = frozenset(info.reads) | extra_reads
    back = None
    m = _common.PCREL_RE.match(text.strip())
    if m is not None:
        try:
            disp = int(m.group("target"), 0)
        except ValueError:
            disp = 0  # label-form target (never seen from _decode_words)
        if disp < 0 and not disp % 16:
            back = disp // 16
    extra_only = extra_reads - frozenset(info.reads)
    hit = _RowFacts(tuple(sorted(_defuse_tracked(all_reads), key=_defuse_sort_key)), writes,
                    frozenset(_defuse_implicit_writes(list(writes), named)), named,
                    tuple(info.reads) + tuple(sorted(extra_only, key=_defuse_sort_key)), info.ruleless, back,
                    _DEFUSE_COMPUTED_RE.match(text.strip()) is not None)
    if memo is not None:
        if len(memo) > 16384:  # about 1.25 KB a text, so at most about 20 MB a process
            memo.clear()
        memo[text] = hit
    return hit


def _defuse_check_rows(
    texts: list[str], origins: list[str], *, check_rows=None, rw_mod=None,
    extra_reads: dict[int, set[str] | frozenset[str]] | None = None,
) -> list[dict[str, object]]:
    """Linear def-use scan over decoded rows in final order: warning dicts (kind, row, reg, sass, msg).
    ``check_rows`` is the edited set for both kinds (default: origin=new rows)."""
    rw_mod = rw_mod or _load_sass_rw()
    if check_rows is None:
        check = {i for i, origin in enumerate(origins) if origin == "new"}
    else:
        check = set(check_rows)
    # force the analytic rule state: an engine load elsewhere would have filled LEARNED and changed
    # widths
    with _DEFUSE_SCAN_LOCK:
        saved_learned = getattr(rw_mod, "LEARNED", None)
        if saved_learned is not None:
            rw_mod.LEARNED = {}
        try:
            facts = [
                _defuse_row_facts(
                    rw_mod, text,
                    frozenset(extra_reads[i]) if extra_reads and i in extra_reads else frozenset(),
                )
                for i, text in enumerate(texts)
            ]
        finally:
            if saved_learned is not None:
                rw_mod.LEARNED = saved_learned
    ruleless_warnings: list[dict[str, object]] = [
        {"kind": "ruleless", "row": i, "reg": "", "sass": texts[i].strip(),
         "msg": (f"instruction {i} (pc 0x{i * 16:x}, origin={origins[i]}) {texts[i].strip()}: "
                 f"the analytic R/W tier has no rule for it; the def-use scan takes every "
                 f"register it names as read and written (the scheduler of record "
                 f"classifies it with the arch's oracle-attested tier)")}
        for i, f in enumerate(facts) if f.ruleless and i in check]
    # each register's def rows in order: its first def and the next def after a read are lookups
    all_defs: dict[str, list[int]] = {}
    for i, f in enumerate(facts):
        for reg in f.writes:
            all_defs.setdefault(reg, []).append(i)

    def _row_tag(i: int) -> str:
        return f"instruction {i} (pc 0x{i * 16:x}, origin={origins[i]})"

    last_def: dict[str, int] = {}
    warnings: list[dict[str, object]] = list(ruleless_warnings)
    reported_clobbers: set[tuple[str, int]] = set()
    pristine_reads: dict[str, list[int]] = {}
    for i, f in enumerate(facts):
        for reg in f.reads:
            def_row = last_def.get(reg)
            if def_row is None:
                if i not in check or reg in _DEFUSE_LIVE_IN:
                    continue
                msg = (
                    f"{_row_tag(i)} {texts[i].strip()}: reads {reg} with no def "
                    "anywhere earlier in the kernel (linear scan)"
                )
                if reg not in f.named:
                    anchor = _defuse_pair_anchor(reg, f.named, f.all_reads)
                    if anchor is not None and anchor in last_def:
                        j = last_def[anchor]
                        msg += (
                            f"; reads {anchor}:{reg} but only {anchor} has a reaching def "
                            f"({_row_tag(j)} {texts[j].strip()}) — {reg}'s defining instruction "
                            "may have been dropped or not cloned as presumed-dead "
                            "(implicit wide-operand half)"
                        )
                defs = all_defs.get(reg, ())
                later = bisect.bisect_right(defs, i)
                if later < len(defs):
                    j = defs[later]
                    msg += (
                        f"; a LATER def exists ({_row_tag(j)} {texts[j].strip()}) — it reaches "
                        "this read only around a loop backedge; verify it executes first"
                    )
                warnings.append(
                    {"kind": "no-reaching-def", "row": i, "reg": reg, "sass": texts[i].strip(), "msg": msg}
                )
            else:
                if i in check:
                    continue
                if def_row not in check:
                    # a pristine read bound to a pristine def, for the loop-carried pass below
                    pristine_reads.setdefault(reg, []).append(i)
                    continue
                if reg not in facts[def_row].implicit:
                    continue  # explicit edited dest: an intentional value patch
                if not all_defs[reg][0] < def_row:
                    continue  # fresh register: normal wide-dest chain use
                if _defuse_reads_value_whole(reg, f, facts[def_row], lambda b: last_def.get(b) == def_row):
                    continue
                key = (reg, def_row)
                if key in reported_clobbers:
                    continue
                reported_clobbers.add(key)
                msg = (
                    f"{_row_tag(i)} {texts[i].strip()}: reads {reg} whose nearest def is edited "
                    f"{_row_tag(def_row)} {texts[def_row].strip()} writing it IMPLICITLY as a "
                    "wide-dest half — it shadows an earlier def this unedited read may still "
                    "expect (moved load clobbering a live pair/base?)"
                )
                warnings.append(
                    {"kind": "clobbered-pair-base", "row": i, "reg": reg, "sass": texts[i].strip(), "msg": msg}
                )
        for reg in f.writes:
            last_def[reg] = i

    # loop-carried clobbered-pair-base: an edited row's implicit write reaches an earlier pristine reader
    # around a backward branch (arcs from each row's displacement, target = pc + disp)
    backedges = [(b, b + f.back) for b, f in enumerate(facts) if f.back is not None and b + f.back >= 0]
    if backedges:
        for k in sorted(check):
            if not (0 <= k < len(facts)):
                continue
            for reg in sorted(facts[k].implicit, key=_defuse_sort_key):
                if (reg, k) in reported_clobbers:
                    continue
                if not all_defs[reg][0] < k:
                    continue  # fresh register: normal wide-dest chain use
                hit = next(
                    (
                        (i, b, t)
                        for i in pristine_reads.get(reg, ())
                        if i < k
                        for (b, t) in backedges
                        if b >= k and t <= i and not _defuse_reads_value_whole(
                            reg, facts[i], facts[k],
                            # nothing on the path from the write round the back edge to the read rewrites the base
                            lambda base: not any(k < d <= b or t <= d < i for d in all_defs.get(base, ())))
                    ),
                    None,
                )
                if hit is None:
                    continue
                i, b, t = hit
                reported_clobbers.add((reg, k))
                msg = (
                    f"{_row_tag(i)} {texts[i].strip()}: reads {reg} BEFORE edited "
                    f"{_row_tag(k)} {texts[k].strip()} writing it IMPLICITLY as a wide-dest "
                    f"half; the backward branch at {_row_tag(b)} (to instruction {t}) can "
                    "carry the clobbered value into this read on the next iteration "
                    "(loop-carried pair/base clobber?)"
                )
                warnings.append(
                    {"kind": "clobbered-pair-base", "row": i, "reg": reg, "sass": texts[i].strip(), "msg": msg}
                )
    return warnings


def _emit_defuse_warnings(warnings: list[dict[str, object]], *, label: str, strict: bool) -> None:
    for item in warnings:
        _session.emit(f"defuse-warning: {label}: {item['msg']}", file=sys.stderr)
    if strict and warnings:
        raise ValueError(
            f"{label}: {len(warnings)} def-use safety warning(s) upgraded to an error by --strict-defuse"
        )


def _prepare_defuse_inputs(words: list[int], arch: str | None) -> tuple[list[str], dict[int, set[str]]]:
    """Decode ``words`` and attach any hidden descriptor pair UR reads on ``HIDDEN_ARCHES``."""
    from kerneltools.sassedit import hidden_desc as _hidden_desc
    texts = _text._decode_words(words)
    if arch is None:
        sm = _session.material_sm()
        resolved_arch = f"sm_{sm}" if sm else None
    else:
        resolved_arch = arch
    hidden = _hidden_desc.hidden_ur_reads_for_words(texts, words, resolved_arch)
    if not hidden:
        return texts, {}
    extra = {i: {f"UR{u}" for u in urs} for i, urs in hidden.items()}
    for i, urs in hidden.items():
        if _hidden_desc._global_address(texts[i]) is not None and not _hidden_desc._DESC_ANY.search(texts[i]):
            texts[i] = _hidden_desc._spelled(texts[i], urs[0], resolved_arch)
    return texts, extra


def _defuse_check_words(
    words: list[int], origins: list[str], *, label: str, strict: bool = False,
    check_rows: list[int] | None = None, arch: str | None = None,
) -> tuple[str, list[dict[str, object]]]:
    """Decode, def-use check and warnings for a final word list: (status, warnings), status
    "no-edited-rows", "skipped" (no sass_rw: not clean), "ok" or "warnings". Raises only when strict."""
    if check_rows is None:
        if not any(origin == "new" for origin in origins):
            return ("no-edited-rows", [])
    elif not check_rows:
        return ("no-edited-rows", [])
    try:
        rw_mod = _load_sass_rw()
    except ValueError as exc:
        if strict:
            raise
        _session.emit(f"defuse-warning: {label}: check skipped: {exc}", file=sys.stderr)
        return ("skipped", [])
    texts, extra_reads = _prepare_defuse_inputs(words, arch)
    warnings = _defuse_check_rows(texts, origins, check_rows=check_rows, rw_mod=rw_mod, extra_reads=extra_reads)
    _emit_defuse_warnings(warnings, label=label, strict=strict)
    return ("warnings" if warnings else "ok", warnings)


def _defuse_check_deleted_words(
    words_after: list[int], origins_after: list[str], removed_sass: str, *, label: str,
    strict: bool = False, arch: str | None = None,
) -> tuple[str, list[dict[str, object]]]:
    """The delete path's def-use guard (bug class (a) by a "dead" def dropped): every surviving reader of
    a register the removed row defined must still have a reaching def; findings are the
    no-reaching-def warnings on that write set. Same contract as _defuse_check_words."""
    try:
        rw_mod = _load_sass_rw()
    except ValueError as exc:
        if strict:
            raise
        _session.emit(f"defuse-warning: {label}: check skipped: {exc}", file=sys.stderr)
        return ("skipped", [])
    with _DEFUSE_SCAN_LOCK:
        saved_learned = getattr(rw_mod, "LEARNED", None)
        if saved_learned is not None:
            rw_mod.LEARNED = {}
        try:
            removed_writes = set(_defuse_tracked(rw_mod.classify(removed_sass).writes))
        finally:
            if saved_learned is not None:
                rw_mod.LEARNED = saved_learned
    if not removed_writes or not words_after:
        return ("ok", [])
    texts_after, extra_reads = _prepare_defuse_inputs(words_after, arch)
    all_warnings = _defuse_check_rows(
        texts_after, origins_after, check_rows=range(len(words_after)),
        rw_mod=rw_mod, extra_reads=extra_reads,
    )
    warnings = [
        dict(
            item,
            msg=f"{item['msg']} — its def was DELETED as presumed-dead ({removed_sass.strip()})",
        )
        for item in all_warnings
        if item["kind"] == "no-reaching-def" and item["reg"] in removed_writes
    ]
    _emit_defuse_warnings(warnings, label=label, strict=strict)
    return ("warnings" if warnings else "ok", warnings)


# imported last: import cycles are harmless
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
