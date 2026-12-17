"""The global-memory descriptor (``desc[AUTO]``, the hidden sm_80/89 pair) and raw words' register
footprints, for the bind stage (docs/INLINE_SASS_RAW.md)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import force
from .errors import InlineSassError
from .bind_core import (_BANK_MOVERS, _NEG_PRED_RE, _UNIT_RE, _classify_guarded, _classify_row, _refuse,
                        _sass_rw)
from .syntax import ParsedRow


# The default global-memory descriptor's constant-bank slot (exp6_desc_markers/FINDINGS.md §1: every default
# descriptor in 10/10 probes and 234-269 cubins per arch). Loading the slot, as ptxas does, survives driver
# changes; a createpolicy descriptor is a different object desc[AUTO] must never copy. sm_80/sm_89 (hidden in
# the word, docs/INLINE_SASS.md §22): nvcc 13.4 loads it with `ULDC.64 UR4, c[0x0][0x118]`. Of the kernels in
# the scheduler bundle's sm_8x chunks whose global-memory words name one pair, every sm_89 one (5,890) and
# 5,645 of 7,023 sm_80 ones load it from 0x118 (2% also load another slot into the pair elsewhere); the other
# 1,378 sm_80 kernels (prebuilt cuBLAS-style kernels, field UR0) load it nowhere, and none loads it from
# another slot only.
_DEFAULT_DESC_SLOT: Dict[str, Tuple[str, int]] = {
    "sm_80": ("ULDC.64", 0x118),
    "sm_89": ("ULDC.64", 0x118),
    "sm_90a": ("ULDC.64", 0x208),
    "sm_100a": ("LDCU.64", 0x358),
    "sm_103a": ("LDCU.64", 0x358),
    "sm_120a": ("LDCU.64", 0x358),
}


def _desc_pair(free_ur: Set[int], avoid: Set[int], who: str) -> None:
    """Refuse when no even UR pair is free for the descriptor load; vsass places the pair (design §5)."""
    pair = next((u for u in sorted(free_ur)
                 if u % 2 == 0 and (u + 1) in free_ur
                 and u not in avoid and (u + 1) not in avoid), None)
    if pair is None:
        raw_note = (
            " after excluding the raw UR uses in the block ("
            f"{', '.join('UR%d' % u for u in sorted(set(avoid) & free_ur))})"
            if set(avoid) & free_ur else "")
        raise _refuse(
            "scratch_pool_dry",
            f"{who}: desc[AUTO] needs a free EVEN UR pair to materialize the descriptor load, and the "
            f"region's free uniform set ({', '.join('UR%d' % u for u in sorted(free_ur)) or 'empty'}) "
            f"has no aligned pair{raw_note}. The fix: free two uniform "
            "registers, or move the block", free_ur=sorted(free_ur))


def _hidden_desc_block(body_rows: List[ParsedRow], facts, bound: Set[str],
                       arch: str, who: str) -> None:
    """sm_80/86/87/89 (docs/INLINE_SASS.md §22): a block reads the function's hidden descriptor pair through
    its global-memory rows (the row rules ran in ``hidden_desc.spell_rows``) and never owns it: a ``$`` binder
    bound to it, or a row naming it, refuses ``hidden_desc_ur``. Never forceable: the cost is a wrong
    address, not a slow kernel."""
    from . import regflow_edge as _rf
    if not _rf.is_hidden_desc_arch(arch):
        return
    hidden = set(getattr(facts, "hidden_desc_units", ()) or ())
    if not hidden:
        return
    hit = sorted(hidden & bound)
    if hit:
        raise _refuse(
            "hidden_desc_ur",
            f"{who}: a $ binder is bound to {', '.join(hit)}, which the function's global-memory ops read "
            f"as their hidden descriptor on {arch}; the block would own the descriptor. The fix: rebuild "
            "so the binder lands elsewhere (another input order or -O level), or build for sm_90a or newer",
            units=hit, hidden_desc_units=sorted(hidden), arch=arch)
    for r in body_rows:
        named = sorted(hidden & {t for t in r.raw_regs if _UNIT_RE.fullmatch(t)})
        if named:
            raise _refuse(
                "hidden_desc_ur",
                f"{who}: line {r.line}: {r.opcode} names {', '.join(named)}, which the function's "
                f"global-memory ops read as their hidden descriptor on {arch} (decoded from the "
                "instruction words). The fix: use a scratch class (UV*) or another free uniform register",
                line=r.line, units=named, hidden_desc_units=sorted(hidden),
                arch=arch)


def _hidden_desc_writes(body_rows: List[ParsedRow], concrete: List[str],
                        facts, arch: str, who: str) -> None:
    """After placement no row may read or write a hidden descriptor UR (wide operands and interpolated names
    included) but through a global-memory row's own ``desc[...]`` operand, which the encoding turns into
    the word's hidden field."""
    hidden = set(getattr(facts, "hidden_desc_units", ()) or ())
    if not hidden:
        return
    for r, txt in zip(body_rows, concrete):
        cls = _classify_row(_DESC_OPERAND_RE.sub("", txt), who, r.line)
        hit = sorted(hidden & (set(cls.writes) | set(cls.reads)))
        if hit:
            how = "writes" if hidden & set(cls.writes) else "reads"
            raise _refuse(
                "hidden_desc_ur",
                f"{who}: line {r.line}: {txt!r} {how} {', '.join(hit)}, which the "
                f"function's global-memory ops read as their hidden descriptor on {arch}; "
                "a block reads that pair only through its global-memory rows and never names or writes it. "
                "The fix: use another uniform register", line=r.line, units=hit,
                hidden_desc_units=sorted(hidden), arch=arch)


#: a descriptor operand, ``desc[UR4]``
_DESC_OPERAND_RE = re.compile(r"\bdesc\[[^\]]*\]")


def _resolve_desc(inst, free_ur: Set[int], who: str,
                  avoid: Set[int] = frozenset(),
                  arch: Optional[str] = None,
                  token: str = "UD0"):
    """-> (ur, materialized, prefix_text or None) for desc[AUTO] (D19, exp6_desc_markers).

    Reuse a dominating load of the arch's default slot. Otherwise (no descriptor, a createpolicy custom
    one, or a non-dominating load) materialize a default-slot load into the virtual pair ``token``.
    ``avoid`` holds the raw UR indices the body names: a raw write would clobber the descriptor. On the
    hidden-descriptor arches the rules are stricter (``_resolve_hidden_desc``)."""
    from . import regflow_edge as _rf
    d = inst.desc
    default = _DEFAULT_DESC_SLOT.get(arch or "")
    hidden = bool(arch) and _rf.is_hidden_desc_arch(arch)
    # The matcher reports several URs with ur=None, so ambiguity is checked first.
    if d is not None and len(d.distinct_urs) > 1:
        at = "; ".join(f"UR{u} at {', '.join(rs[:3])}" + (f" and {len(rs) - 3} more" if len(rs) > 3 else "")
                       for u, rs in sorted(d.ur_rows.items()))
        raise _refuse(
            "descriptor_ambiguous",
            f"{who}: the function uses {len(d.distinct_urs)} distinct descriptor URs "
            f"({', '.join('UR%d' % u for u in d.distinct_urs)}) on its global loads and stores"
            + (f" ({at})" if at else "") + ", so "
            "desc[AUTO] cannot tell which is the plain global descriptor and refuses rather than guess. "
            "A cache-hinted load (ld.global.L2::cache_hint, an evict_first or evict_last policy) "
            "carries its policy as its own descriptor and is the usual second one, and a __noinline__ "
            "callee that reloads the descriptor into its own UR counts too. The fix: build that "
            "load without the hint, or move it to another kernel. "
            + (f"On {arch} the pairs are decoded from the instruction words, and a block never names "
               "the register (write the row plain or with desc[AUTO])" if hidden else
               "Naming a live descriptor register in the block (desc[URn]) is refused like any raw "
               "register that is not free, unless forced"),
            distinct_urs=list(d.distinct_urs))
    if hidden:
        return _resolve_hidden_desc(d, default, free_ur, avoid, arch, who, token)
    if getattr(d, "refusal", None):
        raise InlineSassError(d.refusal.get("code", "computed_descriptor"),
                              f"{who}: {d.refusal.get('error', '')}", detail=d.refusal.get("detail"))
    if d is None or d.ur is None:
        # zero-desc fallback: no global traffic in the function at all
        if default is None:
            raise _refuse(
                "no_descriptor",
                f"{who}: the block uses desc[AUTO] but the function has no desc[URn] use, and arch {arch!r} "
                f"is not in the measured default-slot table ({', '.join(sorted(_DEFAULT_DESC_SLOT))}; "
                "analysis/inline_sass_probes/exp6_desc_markers), so the descriptor cannot be materialized "
                "safely. The fix: build for a measured arch, or drop the desc[AUTO] row",
                arch=arch)
        mn, slot = default
        _desc_pair(free_ur, avoid, who)
        return None, True, f"{mn} {token}, c[0x0][{slot:#x}]"
    if d.mnemonic is None or d.slot is None:
        raise _refuse(
            "no_descriptor",
            f"{who}: the function uses desc[UR{d.ur}] but the matcher could not learn its "
            "constant-bank load (no single unguarded LDCU.64/ULDC.64 with one slot), so the "
            "binder cannot materialize a copy. The fix: rebuild; if it persists, report "
            "the kernel shape", ur=d.ur)
    if default is not None and (d.mnemonic, d.slot) != default:
        # A createpolicy custom descriptor: copying it would apply its policy to the block.
        mn, slot = default
        _desc_pair(free_ur, avoid, who)
        return None, True, f"{mn} {token}, c[0x0][{slot:#x}]"
    if d.load_row is not None:
        return d.ur, False, None
    _desc_pair(free_ur, avoid, who)
    return None, True, f"{d.mnemonic} {token}, c[0x0][{d.slot:#x}]"


def _resolve_hidden_desc(d, default, free_ur: Set[int], avoid: Set[int], arch: str, who: str, token: str):
    """desc[AUTO] (or a plain global-memory row) on sm_80/86/87/89 (docs/INLINE_SASS.md §22): the block reads
    the function's own pair k, read from its global-memory words, when one unguarded default-slot load is the
    only def of k and dominates the block; with no global-memory op in the function it loads the default
    slot into a free even pair. Every other shape refuses by name."""
    if d is None or not getattr(d, "from_words", False):
        raise _refuse(
            "inline_sass_hidden_desc",
            f"{who}: on {arch} the function's global-memory descriptor is read from the instruction words, "
            "and this match carries none. The fix: match from the cubin (match_cubin), which keeps every "
            "row's word", arch=arch)
    if getattr(d, "refusal", None):
        raise InlineSassError(d.refusal.get("code", "computed_descriptor"),
                              f"{who}: {d.refusal.get('error', '')}", detail=d.refusal.get("detail"))
    if d.ur is None:
        if default is None:
            raise _refuse(
                "no_descriptor",
                f"{who}: the function has no global-memory op, and {arch} is not in the measured "
                f"default-slot table ({', '.join(sorted(_DEFAULT_DESC_SLOT))}), so the descriptor cannot be "
                "loaded. The fix: build for sm_89 or sm_80", arch=arch)
        mn, slot = default
        _desc_pair(free_ur, avoid, who)
        return None, True, f"{mn} {token}, c[0x0][{slot:#x}]"
    if default is None or (d.mnemonic, d.slot) != default:
        raise _refuse(
            "descriptor_policy",
            f"{who}: the function's global-memory ops read UR{d.ur}:UR{d.ur + 1}, loaded by "
            f"{d.mnemonic} from c[0x0][{d.slot:#x}], not from the default slot "
            f"({'%s c[0x0][%#x]' % default if default else 'none measured for ' + str(arch)}): a custom "
            "(createpolicy, cache-hint) descriptor, whose policy a block must not borrow. The fix: build the "
            "kernel's loads without the cache hint, or keep the block's global-memory ops in CUDA",
            ur=d.ur, slot=d.slot, arch=arch)
    if d.load_row is None:
        raise _refuse(
            "descriptor_not_dominating",
            f"{who}: the function's global-memory ops read UR{d.ur}:UR{d.ur + 1} ({d.mnemonic} "
            f"c[0x0][{d.slot:#x}]), but no single unguarded load of it dominates the block with nothing else "
            "writing the pair, so the block cannot prove it reads that descriptor. The fix: load something "
            "from global memory in CUDA before the block (ptxas then loads the descriptor before it), or "
            "move every global-memory op of the kernel into the block", ur=d.ur, arch=arch)
    return d.ur, False, None


def _fence_note(facts) -> str:
    """A note naming the row that makes regflow count every register as read, or "" when there is none: a CALL it
    cannot summarise (``call_fence_rows``) first, as region._live_after_is_readable names them, else a poison row
    (``opaque_rows``: regflow's sets for it are not exact, so it fences every register). A dry pool's refusal and a
    raw register's live reason carry it, and the serve keeps it (serve/inline_sass_errors.py:_plain). It states
    only what regflow does there, never that the row is the cause: a register can also be live because a later row
    really reads it."""
    fence = list(getattr(facts, "call_fence_rows", ()) or ())
    opaque = list(getattr(facts, "opaque_rows", ()) or ())
    if not fence and not opaque:
        return ""
    r = (fence or opaque)[0]
    try:
        pc = f"{int(facts.program.addrs[r]):#x}"
        text = facts.program.texts[r].strip()
    except Exception:                                    # noqa: BLE001
        pc, text = f"row {r}", ""
    shown = f" {text!r}" if text else ""
    if fence:
        return (f" (the CALL at {pc}{shown} can run after the block, and regflow cannot "
                "summarise its callee, so it counts that CALL as reading every register)")
    return (f" (the row at {pc}{shown} can run after the block, and regflow does not know exactly which "
            "registers it reads and writes, so it counts that row as reading every register)")


def _raw_reason(name: str, idx: int, facts, bound: Set[str]) -> str:
    if name in (getattr(facts, "hidden_desc_units", None) or ()):
        return ("it holds the function's hidden global-memory descriptor "
                f"({facts.arch})")
    if name in bound:
        return "it is bound to a $ binder"
    if name in facts.live_in_lo:
        return "it is live into the region" + _fence_note(facts)
    if name in facts.live_in_after:
        return "it is live after the region" + _fence_note(facts)
    from . import regflow_edge as _rf
    diverged = _rf.diverged_reason(facts, name)
    if diverged:
        return diverged
    if name.startswith("R") and not name.startswith("UR") \
            and idx in getattr(facts, "reserve", set()):
        return ("it is in the budget-law reserve "
                f"{{R{facts.regcount - 2}, R{facts.regcount - 1}}}")
    return "it is above the region's budget ceiling"


def _raw_footprint(body_rows: List[ParsedRow], rendered: List[str],
                   clobber: Sequence[str], bound: Set[str], who: str
                   ) -> Tuple[Set[str], List[Dict[str, Any]]]:
    """Units the raw words touch: sass_rw on each decoded word plus clobber(...) (INLINE_SASS_RAW.md R3)."""
    rw = _sass_rw()
    foot: Set[str] = set(clobber)
    report: List[Dict[str, Any]] = []
    for row, txt in zip(body_rows, rendered):
        if row.word is None:
            continue
        cls = _classify_guarded(rw, txt)
        if cls is None or cls.unknown:
            raise _refuse(
                "raw_footprint_unknown",
                f"{who}: the raw word on line {row.line} decodes to {txt!r}, and sass_rw "
                "has no read/write rule for it, so the tool cannot keep its registers away "
                "from the block's scratch. v1 ships only raw words sass_rw can classify",
                line=row.line, text=txt)
        units = set(cls.reads | cls.writes)
        units |= {t for t in row.raw_regs if _UNIT_RE.fullmatch(t)}
        bank = _BANK_MOVERS.get(row.base_opcode)
        if bank is not None:
            need = {f"{bank}{k}" for k in range(7)}
            if not need <= set(clobber):
                force.check(_refuse(
                    "raw_footprint_unbounded",
                    f"{who}: the raw word on line {row.line} is {row.base_opcode}, whose mask-selected "
                    f"predicates sass_rw leaves out (D23); declare the whole bank: clobber({bank}0-{bank}6)",
                    line=row.line))
        units.discard("RZ"), units.discard("URZ")
        units = {u for u in units if _UNIT_RE.fullmatch(u)}
        hit = sorted(units & bound)
        if hit:
            force.check(_refuse(
                "raw_word_touches_binder",
                f"{who}: the raw word on line {row.line} ({txt}) touches {', '.join(hit)}, a "
                "binder's register; a raw word cannot know which register a binder gets. The "
                "fix: move the value through a text row (MOV R40, $x), then use R40 in the word",
                line=row.line, units=hit))
        foot |= units
        report.append({"line": row.line, "word": f"{row.word:032x}",
                       "decoded": txt, "footprint": sorted(units),
                       "footprint_source": "derived"})
    return foot, report


def _raw_tokens(row: ParsedRow) -> List[str]:
    """The raw register names a row spells: its operands, negated predicates and guard."""
    toks = list(row.raw_regs) + _NEG_PRED_RE.findall(row.text)
    if row.guard is not None:
        g = row.guard.lstrip("@!")
        if g not in ("PT", "UPT") and not g.startswith(("VP", "UVP")):
            toks.append(g)
    return toks


def _same_class_not_free(rows: List[ParsedRow], free: Set[str], cls: str) -> Set[str]:
    """Every raw name of file ``cls`` the block spells that is not free, so one refusal lists them all."""
    return {t for row in rows for t in _raw_tokens(row)
            if (m := _UNIT_RE.match(t)) and m.group(1) == cls and t not in free}


def _check_raw(rows: List[ParsedRow], facts, bound: Set[str],
               who: str) -> Tuple[Optional[int], Set[str]]:
    """Raw R/UR/P/UP legality -> (grown regcount or None, raw names admitted). Forced names are admitted."""
    free = facts.free_names()
    grow_want: Optional[int] = None
    admitted: Set[str] = set()
    live = set(facts.live_in_lo) | set(facts.live_in_after)
    seen: Set[str] = set()
    for row in rows:
        for tok in _raw_tokens(row):
            if tok in seen:
                continue
            seen.add(tok)
            if tok in free:
                continue
            m = _UNIT_RE.match(tok)
            cls, idx = (m.group(1), int(m.group(2))) if m else ("?", -1)
            if cls == "R":
                if facts.grow_allowed and idx > facts.grow_floor \
                        and tok not in live and tok not in bound:
                    grow_want = max(grow_want or 0, idx + 3)
                    admitted.add(tok)
                    continue
                why = _raw_reason(tok, idx, facts, bound)
                fix = ("write a scratch V0 instead, or pick a register "
                       "from the free set")
                if not facts.grow_allowed and idx > facts.grow_floor \
                        and tok not in live and tok not in bound:
                    # only when the caller turned growth off (on_pressure 'strict')
                    fix = ("this register is above the function's declared "
                           "count and growth is off for this patch — allow "
                           "it (on_pressure 'auto'), or " + fix)
                force.check(_refuse(
                    "raw_register_not_free",
                    f"{who}: raw register {tok} is not free at the region: {why}. The fix: {fix}",
                    line=row.line, register=tok,
                    free_r=list(facts.free_r)))
                # forced: used as written; above the count, the count grows
                if idx > facts.grow_floor:
                    grow_want = max(grow_want or 0, idx + 3)
                admitted.add(tok)
                continue
            note = (" UR never grows on any arch;"
                    if cls == "UR" else
                    " the predicate file cannot grow;" if cls in ("P", "UP")
                    else "")
            hint = (" (if this names the global descriptor, write "
                    "desc[AUTO])" if cls == "UR" else "")
            others = sorted(_same_class_not_free(rows, free, cls) - {tok})
            more = (f" The block's other names in this file that are not free either: {', '.join(others)}."
                    if others else "")
            force.check(_refuse(
                "raw_register_not_free",
                f"{who}: raw register {tok} is not free at the region: "
                f"{_raw_reason(tok, idx, facts, bound)}.{note}{more} The fix: use "
                f"a scratch class (V*/UV*/VP*) or a free register{hint}",
                line=row.line, register=tok, also_not_free=others))
            admitted.add(tok)                # forced: used as written
    return grow_want, admitted
