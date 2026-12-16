"""ktime's structural refusals (D13): calls it cannot follow, unproven jump tables, branches
to no row, each listed as a blocker record so one round shows them all."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..sasstext import own_ret_base
from .facts import KtimeUnavailable, _call_target, cfg_module
from .model import PROBE_POINTER, KtimeError, row_ref

# The row baking a CALL's return address and the register RET.REL returns through, as the
# edit lane re-bakes them (kerneltools.sass_workflow BAKED_RET_RE).
_BAKED_RET_RE = re.compile(
    r"^(?:@\S+\s+)?(?:MOV|IMAD\.MOV\.U32)\s+(R\d+),\s*(?:RZ,\s*RZ,\s*)?"
    r"(0x[0-9a-fA-F]+|\d+)\s*;?\s*$")

_RET_REG_RE = re.compile(r"^(?:@\S+\s+)?RET\.REL(?:\.[A-Z0-9]+)*\s+(R\d+)\b")

_CALL_FORM = "CALL.REL.NOINC"

_BAKED_SCAN_ROWS = 64

# ptxas's slow path for an unproven-converged warp shuffle (__cuda_sm70_shflsync_*).
_SHFL_HELPER = "shflsync"

_SHFL_HELPER_FIX = (
    "Fix: keep the shuffle in converged code: pass the full warp "
    "(0xffffffff) as the __shfl_*_sync mask, and move the shuffle out of "
    "any early return, branch or loop that not every lane of the warp "
    "takes the same way, so all 32 lanes reach it together")


def callee_name(text: str, addrs: Sequence[int],
                labels: Optional[Dict[str, int]]) -> Optional[str]:
    """The symbol nvdisasm prints at the hex-resolved CALL target, or None. A warp-shuffle
    helper's name wins, else the alphabetically first; a symbol the text still names is
    outside this function and used as is."""
    outside = outside_callee(text)
    if outside:
        return outside
    tgt = _call_target(text) if "CALL.REL" in text else None
    if not labels or tgt is None:
        return None
    row = {a: i for i, a in enumerate(addrs)}.get(tgt)
    names = sorted(n for n, r in labels.items()
                   if r == row and not n.startswith(".L"))
    if row is None or not names:
        return None
    return next((n for n in names if _SHFL_HELPER in n), names[0])


def call_hint(callee: Optional[str]) -> Optional[str]:
    """What a refused CALL into ``callee`` likely means in source terms, or None. Worded as
    the usual cause: ptxas 13.4 emitted no such helper for any trigger tried."""
    if callee and _SHFL_HELPER in callee:
        return (f"The CALL goes to {callee}, ptxas's slow-path helper for a "
                "warp shuffle (__shfl_*_sync): ptxas calls it instead of "
                "emitting SHFL when it cannot prove the shuffle converged, "
                "usually because the mask is not the full warp, or the "
                "shuffle sits after an early return or inside a branch or "
                f"loop where lanes may part. {_SHFL_HELPER_FIX}")
    return None


# Label resolution swaps in a hex pc only for this function's labels, so a name left in a
# CALL text is outside it.
_OUTSIDE_CALLEE_RE = re.compile(r"`\(([^)\s]+)\)")


def outside_callee(text: str) -> Optional[str]:
    """The symbol a CALL names outside this function (an -rdc build), or None."""
    m = _OUTSIDE_CALLEE_RE.search(text or "") if "CALL" in (text or "") else None
    name = m.group(1) if m else None
    return None if not name or name.startswith(".L") else name


def callee_words(callee: Optional[str], hint: Optional[str],
                 labels_read: bool, text: str = "",
                 addrs: Optional[Sequence[int]] = None) -> str:
    """How a call refusal names the callee: `` (callee NAME)``, nothing when ``hint`` leads
    the message, else why it has no name, so a reader knows the hint was looked for."""
    if callee:
        if hint:
            return ""
        if outside_callee(text) == callee:
            return f" (callee {callee}, a function outside this one)"
        return f" (callee {callee})"
    tgt = _call_target(text) if "CALL.REL" in (text or "") else None
    if text and tgt is None:
        return (" (its callee could not be named: the CALL gives no pc to look "
                "up, a register or absolute target)")
    if tgt is not None and addrs is not None and tgt not in set(addrs):
        return (f" (its callee could not be named: its target 0x{tgt:x} is "
                f"not a row of this function)")
    if not labels_read:
        return " (its callee could not be named: no nvdisasm labels were read)"
    return " (its callee could not be named: no symbol at its target)"


def cubin_syscall_offsets(cubin, function: str) -> List[int]:
    from .driver import syscall_offsets  # driver imports this module
    if isinstance(cubin, (bytes, bytearray)):
        data = bytes(cubin)
    else:
        with open(cubin, "rb") as fh:
            data = fh.read()
    return syscall_offsets(data, function)


@dataclass(frozen=True)
class IndirectTargets:
    """What a cubin says about one function's indirect branches."""
    # {branch byte offset: target byte offsets} from EIATTR_INDIRECT_BRANCH_TARGETS; None
    # when there is no record to trust (``why`` says which).
    raw: Optional[Dict[int, Tuple[int, ...]]]
    why: Optional[str] = None
    const2: bytes = b""  # .nv.constant2.<fn>, where ptxas puts its jump tables
    order: Optional[Dict[int, Tuple[int, ...]]] = None  # raw in record order, duplicates kept


def cubin_indirect_targets(cubin, function: str) -> IndirectTargets:
    """The function's indirect-branch record and jump-table bytes, read through sass-isa's
    regflow.brtargets. Never raises for an unreadable cubin: ``raw`` is None with the reason,
    and a function with an indirect branch refuses by name (_check_cfg)."""
    from ..inline_sass import regflow_edge as _rfe
    from .driver import elf_section  # driver imports this module
    if isinstance(cubin, (bytes, bytearray)):
        data = bytes(cubin)
    else:
        try:
            with open(cubin, "rb") as fh:
                data = fh.read()
        except OSError as e:
            return IndirectTargets(None, f"the cubin could not be read ({e})")
    try:
        mod = _rfe.stall_mods().get("brtargets")
    except Exception as e:  # noqa: BLE001 (no checkout)
        if type(e).__name__ != "InlineSassError":
            raise
        raise KtimeUnavailable(str(e)) from e  # it names the fix already
    if mod is None or not hasattr(mod, "load_indirect_targets_bytes"):
        return IndirectTargets(
            None, "the sass-isa checkout predates "
                  "regflow.brtargets.load_indirect_targets_bytes")
    funcs = mod.load_indirect_targets_bytes(data).funcs
    try:
        ordered = (mod.load_indirect_targets_bytes(data, ordered=True).funcs
                   .get(function))
    except TypeError:  # a sass-isa from before ``ordered``
        ordered = None
    sec = elf_section(data, ".nv.constant2." + function)
    const2 = data[sec[0]:sec[0] + sec[1]] if sec else b""
    if function not in funcs or funcs[function] == {}:
        return IndirectTargets(
            None, "the cubin carries no EIATTR_INDIRECT_BRANCH_TARGETS record "
                  "for it", const2)
    if funcs[function] is None:
        return IndirectTargets(
            None, "its EIATTR_INDIRECT_BRANCH_TARGETS record is malformed",
            const2)
    return IndirectTargets(
        {int(k): tuple(int(t) for t in v) for k, v in funcs[function].items()},
        None, const2,
        {int(k): tuple(int(t) for t in v) for k, v in ordered.items()}
        if ordered else None)


_BRX_REFUSAL_WORDS = {
    "no_indirect_sites": "the indirect transfer is no BRX/BRXU/JMX row (a "
                         "branch through a register or the constant bank)",
    "ambiguous_addrs": "two rows share an address",
    "sites_uncovered": "the cubin's EIATTR_INDIRECT_BRANCH_TARGETS record "
                       "does not list every indirect branch",
    "record_at_nonsite": "the record lists a row that is no indirect branch",
    "empty_targets": "the record lists a branch with no targets",
    "target_off_boundary": "the record lists a target that is no instruction "
                           "of the function",
}


def _brx_words(code: Optional[str]) -> str:
    if code and code.startswith("unsupported_root:"):
        roots = code.split(":", 1)[1]
        return (f"{roots} has no target record ktime trusts (only BRX, BRXU "
                "and JMX resolve)")
    return _BRX_REFUSAL_WORDS.get(code or "", code or "unknown")


def _brx_overlay(function: str, texts: Sequence[str], addrs: Sequence[int],
                 ics: Sequence[int], arch: str, cfg,
                 record: Optional[IndirectTargets], metas=None):
    """(cfg', {BRX row: target rows}, None) when the cubin's record proves every indirect
    branch, else (cfg, {}, why).

    Uses sass-isa's own overlay over a Program built as FunctionLiveness builds it, so the
    planner's and the liveness graph split the same blocks. With ``metas`` the base CFG is
    rebuilt with the proven landings first, so BSSY/BSYNC pairing follows them (the
    Llama-1B kernel lost 56 resume edges without that)."""
    if record is None:
        return cfg, {}, ("no cubin was read (rows only), so ptxas's "
                         "EIATTR_INDIRECT_BRANCH_TARGETS record is unknown")
    if record.raw is None:
        return cfg, {}, record.why or "no record"
    from ..inline_sass import regflow_edge as _rfe
    m = _rfe.stall_mods()
    mask = (1 << 64) - 1
    encodings = [(int(ic) & mask, int(ic) >> 64) for ic in ics]
    with _rfe.TIER_LOCK:
        _rfe.load_rw_tiers(arch)
        prog = m["program"].Program(list(texts), list(addrs), name=function,
                                    arch=arch, encodings=encodings,
                                    branch_targets=dict(record.raw))
    if prog.brx_targets is None:
        return cfg, {}, _brx_words(prog.brx_refusal)
    if metas is not None:
        cfg = cfg_module().build_cfg(texts, addrs, metas,
                                   landings=prog.brx_targets)
    cfg2, ok = m["liveness"].apply_brx_overlay(cfg, prog)
    if not ok:
        return cfg, {}, "an indirect branch does not end its block"
    return cfg2, {int(k): tuple(int(t) for t in v)
                  for k, v in prog.brx_targets.items()}, None


def _syscall_rows(function: str, texts: Sequence[str], addrs: Sequence[int],
                  cfg, metas: Sequence[tuple],
                  offsets: Optional[Sequence[int]]) -> Dict[int, int]:
    """{CALL row: LEPC row} of every system-routine call (printf, assert) in ptxas's form,
    by SASS trace's check; any other CALL.ABS refuses here (D13). ``offsets`` None (no
    cubin): {}, and call_bakes refuses every CALL.ABS."""
    if offsets is None:
        return {}
    from ..sasstrace import slots as _slots
    from ..sasstrace.model import SasstraceError
    try:
        return _slots.syscall_sites(function, texts, addrs, cfg.block_of,
                                    lambda k: metas[k][1], offsets)
    except SasstraceError as e:
        d = dict(e.detail or {})
        i = int(d.get("row", -1))
        callee = outside_callee(texts[i])
        fix = (f"build the callee into this function: mark {callee} "
               f"__forceinline__, or, when it is in this source file, build "
               f"without -rdc so ptxas makes it a subroutine in this "
               f"function's own section, which ktime can follow" if callee else
               f"time a build without this call ({_slots.NDEBUG_FIX})")
        raise KtimeError(
            "ktime_call_rel",
            f"function {function!r}: the CALL at {row_ref(i)} "
            f"(0x{addrs[i]:x}, {texts[i].strip()!r})"
            + (f" (callee {callee}, a function outside this one)" if callee else "")
            + f" {d.get('why')}. ktime "
            f"follows two call forms: a local subroutine a CALL.REL.NOINC "
            f"reaches (FP64 divide / sqrt: the edit lane re-bakes its "
            f"return pc), and a call to a system routine (vprintf from a "
            f"printf, __assertfail from an assert) in ptxas's form, whose "
            f"LEPC the edit lane re-aims at the row right after the CALL. "
            f"Any other call would return to a row that moved. Fix: {fix}",
            detail={"function": function, "rows": [i], "row": i,
                    "first_text": texts[i], "why": d.get("why"),
                    "callee": callee}) from e


def call_bakes(function: str, texts: Sequence[str], roots: Sequence[str],
                 addrs: Sequence[int], metas: Sequence[tuple],
                 syscalls: Optional[Dict[int, int]] = None,
                 labels: Optional[Dict[str, int]] = None,
                 lines: Optional[Sequence] = None,
                 indirect_targets: Optional[Dict[int, Tuple[int, ...]]] = None,
                 prove: bool = True,
                 collect: Optional[List[dict]] = None,
                 unproven_indirect: Sequence[int] = (),
                 restores: Optional[Dict[int, tuple]] = None) -> Dict[int, int]:
    """{call_row: baking_row} for every local-subroutine CALL, or a D13 refusal.

    ptxas bakes a CALL's return pc as an immediate (``MOV R10, 0x200``) and the callee
    returns through ``RET.REL R10``; the edit lane re-bakes it, so FP64 divide and sqrt time
    like any code. Refused by name: another call form, no RET.REL, no unclobbered bake
    above the CALL, or a bake sass-isa's return-address proof does not license (the proof
    the edit lane and identity gate ask). Syscalls are carried and left out.

    ``prove=False`` skips the proof. ``collect``: append one blocker record per CALL instead
    of raising; a proof failing only through an unproven indirect branch is recorded as
    ``consequence_of`` it. ``restores``: a dict from a caller whose build writes a return
    address back; a CALL whose proof fails only because a kernel row may read the address
    after the return then passes, and ``restores[call_row]`` is ``(baked pc, registers)``
    for ``Emitter._write_returns_back``.
    """
    sys_rows = set(syscalls or ())
    calls = [i for i, r in enumerate(roots) if r == "CALL" and i not in sys_rows]
    if not calls:
        return {}
    ret_regs = set()
    for t, r in zip(texts, roots):
        # A RET that can never return (classified a NOP) is no return point.
        m = _RET_REG_RE.match(t.strip()) if r == "RET" else None
        if m:
            ret_regs.add(m.group(1))

    def refuse(i: int, why: str) -> None:
        callee = callee_name(texts[i], addrs, labels)
        hint = call_hint(callee)
        line = lines[i] if lines is not None and i < len(lines) else None
        line = line if isinstance(line, int) and not isinstance(line, bool) else None
        raise KtimeError(
            "ktime_call_rel",
            f"function {function!r}: the CALL at {row_ref(i)} (0x{addrs[i]:x}, "
            f"{texts[i].strip()!r}"
            + (f", from line-table line {line}" if line is not None else "")
            + ")"
            f"{callee_words(callee, hint, bool(labels), texts[i], addrs)} {why}. "
            + (f"{hint}. If a rebuild still calls the helper, time a build "
               "without this call form. " if hint else "")
            + "ktime follows two call "
            "forms: a CALL.REL.NOINC whose return pc a MOV above it bakes "
            "into a register the callee only returns through (FP64 divide / "
            "sqrt, ptxas's integer divide helpers; the edit lane re-bakes "
            "it), and a call to a system routine (vprintf from a printf, "
            "__assertfail from an assert) in ptxas's LEPC form, listed on "
            "the function's EIATTR_SYSCALL_OFFSETS; this one it cannot "
            "follow." + ("" if hint else " Fix: time a build without this call form")
            + " (" + PROBE_POINTER + ")",
            detail={"function": function, "rows": calls, "row": i,
                    "first_text": texts[i], "why": why, "callee": callee,
                    "labels_read": bool(labels), "line": line})

    out: Dict[int, int] = {}
    proofs: dict = {}   # every CALL's proof reads one classification and walk of these rows

    def _one(i: int) -> int:
        head = texts[i].strip().split()
        op = head[1] if head and head[0].startswith("@") and len(head) > 1 \
            else (head[0] if head else "")
        if op != _CALL_FORM:
            refuse(i, f"is a {op} (not {_CALL_FORM}, and not a call to a "
                      "system routine: the callee or the return idiom is "
                      "unknown)")
        if not ret_regs:
            refuse(i, "has no RET.REL row anywhere in the function")
        if i + 1 >= len(texts):
            refuse(i, "is the last row: it has no return point")
        ret_pc = addrs[i + 1]
        found, others = None, []
        for j in range(i - 1, max(-1, i - 1 - _BAKED_SCAN_ROWS), -1):
            m = _BAKED_RET_RE.match(texts[j].strip())
            if m is None or int(m.group(2), 0) != ret_pc:
                continue
            clobbered = any(m.group(1) in metas[k][1] for k in range(j + 1, i))
            if m.group(1) in ret_regs and not clobbered:
                found = j
                break
            # The callee may copy the baked register into its RET.REL register (dsv4_mhc);
            # as in the edit lane, one such row, not overwritten.
            others.append((j, clobbered))
        if found is None and len(others) > 1:
            refuse(i, f"has {len(others)} rows above it that bake its "
                      f"return pc 0x{ret_pc:x} into different registers "
                      f"({[texts[j].strip() for j, _c in others]}); the "
                      "edit lane cannot tell the address from a constant")
        if found is None and others and not others[0][1]:
            found = others[0][0]
        if found is None:
            refuse(i, f"has no row above it that bakes its return pc "
                      f"0x{ret_pc:x} into a register unclobbered before "
                      f"the CALL (RET.REL registers: {sorted(ret_regs)})")
        # Ask sass-isa's return-address proof, so the plan refuses exactly where the build
        # would.
        ok, why = (_return_proof(texts, addrs, found, i, function,
                                 frozenset(sys_rows), indirect_targets, shared=proofs)
                   if prove else (True, None))
        if not ok and restores is not None:
            # the proof once more, for a build that writes the address back after the CALL
            restore: dict = {}
            if _return_proof(texts, addrs, found, i, function, frozenset(sys_rows),
                             indirect_targets, shared=proofs, restore=restore)[0]:
                restores[i] = (int(ret_pc), tuple(restore["registers"]))
                return found
        if not ok:
            refuse(i, f"bakes its return pc 0x{ret_pc:x} at {row_ref(found)} "
                      f"({texts[found].strip()!r}), but sass-isa's "
                      f"return-address proof does not hold, so KernelBox "
                      f"cannot re-bake it once ktime's rows move the CALL "
                      f"(the return-address proof: {_proof_rows(why)})")
        return found

    for i in calls:
        try:
            out[i] = _one(i)
        except KtimeError as e:
            if collect is None:
                raise
            rec = _blocker_record(e, "call", i, texts, addrs, lines)
            named = _open_transfer_rows(rec.get("why") or str(e))
            hit = [r for r in named if r in set(unproven_indirect)]
            if hit:
                rec["consequence_of"] = int(hit[0])
            collect.append(rec)
    return out


# The proof's words for an open transfer; a CALL refused only for this is a consequence of
# that branch. Exact prefixes only.
_OPEN_TRANSFER_REASONS = (
    "a transfer lands where no row names",
    "the callee has a transfer the CFG cannot name",
    "a transfer the CFG cannot name",
)

_NAMED_ROW_RE = re.compile(r"\(row #(\d+)\)")


def _open_transfer_rows(why: str) -> List[int]:
    """0-based rows a proof's open-transfer reason names, or [] for any other reason."""
    if not any(m in why for m in _OPEN_TRANSFER_REASONS):
        return []
    return [int(n) - 1 for n in _NAMED_ROW_RE.findall(why)]


def _blocker_record(e: "KtimeError", kind: str, row: Optional[int],
                    texts: Sequence[str], addrs: Sequence[int],
                    lines: Optional[Sequence] = None) -> dict:
    """One structural blocker as a record: code, row (``ref`` as the SASS pane numbers it),
    pc, text, source line, callee, reason and the refusal's message."""
    d = dict(e.detail or {})
    ln = None
    if row is not None and lines is not None and 0 <= row < len(lines):
        ln = lines[row] if isinstance(lines[row], int) \
            and not isinstance(lines[row], bool) else None
    rec = {"code": e.code, "kind": kind, "message": str(e), "_error": e}
    if row is not None:
        rec.update(row=int(row), ref=row_ref(row), pc=int(addrs[row]),
                   text=texts[row].strip())
    if ln is not None:
        rec["line"] = ln
    for k in ("callee", "why"):
        if d.get(k):
            rec[k] = d[k]
    return rec


_PROOF_ROW_RE = re.compile(r"\brow (\d+)\b")


def _proof_rows(why) -> str:
    """The proof's reason with 0-based rows shown as the SASS pane numbers them."""
    return _PROOF_ROW_RE.sub(lambda m: f"row {row_ref(int(m.group(1)))}",
                             str(why))


def _return_proof(texts: Sequence[str], addrs: Sequence[int], def_row: int,
                  call_row: int, function: str, syscalls,
                  indirect_targets=None, shared=None, restore=None) -> Tuple[bool, Any]:
    """sass-isa's return-address proof, asked as the identity gate asks it:
    (True, registers) or (False, why). ``shared``: one walk of the rows for every CALL.
    ``restore``: return_address_proof's."""
    from .verify import return_address_proof
    return return_address_proof(list(texts), list(addrs), def_row, call_row,
                  function=function, syscalls=syscalls,
                  indirect_targets=indirect_targets, shared=shared, restore=restore)


# The end of a ktime_cfg_unresolved refusal for an unproven jump table
# (tests/test_ktime_refusal_words.py pins it).
JUMP_TABLE_ADVICE = (
    "ktime times a jump table (BRX), and SASS trace traces one, from the "
    "compiler's own list of its targets; each refuses only when that list is "
    "missing or unreadable. A jump table usually comes "
    "from a switch, but nvcc also folds an if/else-if chain of several "
    "equality tests on one value (4 or more in our tests) into one. To avoid "
    "one: at most 3 cases per nesting level (nest the chain); look the value "
    "up in a __constant__ table; turn a ternary chain into selects; or test a "
    "bitmask (if (mask >> i & 1)) in an unrolled loop. For per-iteration "
    "__mark__ guards, use nested range tests (if (step < 28) { if (step < 24) "
    "... }), not an equality chain.")


def _check_cfg(function: str, cfg, brx_targets: Optional[Dict] = None,
               brx_why: Optional[str] = None,
               collect: Optional[List[dict]] = None) -> None:
    """D13 ktime_cfg_unresolved: a branch to no row, or an indirect branch without
    compiler-proven targets. A jump table the record fully proves is ordinary control flow;
    a count that differs from the proven sites still refuses."""
    st = cfg.stats
    bad = {}
    if st.get("bra_unresolved"):
        bad["bra_unresolved"] = int(st["bra_unresolved"])
    proven = len(brx_targets or ())
    if st.get("term_indirect") and int(st["term_indirect"]) != proven:
        bad["term_indirect"] = int(st["term_indirect"])
    if not bad:
        return
    if bad.get("term_indirect") and brx_why is None:
        brx_why = (f"{proven} of them are proven, the rest are no BRX/BRXU/JMX "
                   "row" if proven else "no record proves them")
    what = "; ".join(
        x for x in (
            f"{bad['term_indirect']} indirect branch(es) (BRX/JMX: a jump table) "
            f"without compiler-proven targets ({brx_why})"
            if bad.get("term_indirect") else "",
            f"{bad['bra_unresolved']} branch(es) whose target is not an "
            f"instruction of the function" if bad.get("bra_unresolved") else "")
        if x)
    fix = []
    if bad.get("bra_unresolved"):
        fix.append("Fix: remove the branch whose target is not an instruction "
                   "boundary.")
    if bad.get("term_indirect"):
        fix.append("Fix: time the cubin ptxas wrote, whose "
                   "EIATTR_INDIRECT_BRANCH_TARGETS record lists the targets, or "
                   "remove the indirect branch. " + JUMP_TABLE_ADVICE)
    err = KtimeError(
        "ktime_cfg_unresolved",
        f"function {function!r} has {what}, so ktime cannot know every place "
        f"control can go. Without that it cannot prove which registers "
        f"are free for its clocks, so it refuses. " + " ".join(fix),
        detail={"function": function, "stats": bad, "why": brx_why})
    if collect is None:
        raise err
    collect.append({"code": err.code, "kind": "cfg", "message": str(err),
                    "stats": bad, "why": brx_why, "_error": err})


_INDIRECT_ROOTS = ("BRX", "BRXU", "JMX", "JMXU")

_BRANCH_TARGET_RE = re.compile(r"(0x[0-9a-fA-F]+)\s*;?\s*$")


def _cfg_row_blockers(function: str, texts: Sequence[str], roots: Sequence[str],
                      addrs: Sequence[int], brx_targets: Dict[int, Tuple[int, ...]],
                      brx_why: Optional[str], stats: Optional[Dict] = None,
                      lines: Optional[Sequence] = None) -> List[dict]:
    """One record per row the CFG counts as unresolved: a branch to no row, a branch
    through a register or c[], an unproven BRX/JMX. Counts no row scan reaches get one
    row-less record each, so detail.blockers is never shorter than detail.stats."""
    from rsi_core.sass_text import may_take
    cfgm = cfg_module()
    out: List[dict] = []
    pcs = set(int(a) for a in addrs)

    def add(kind: str, i: int, text: str) -> None:
        e = KtimeError("ktime_cfg_unresolved", text,
                       detail={"function": function, "row": i, "why": brx_why})
        out.append(_blocker_record(e, kind, i, texts, addrs, lines))

    for i, r in enumerate(roots):
        where = f"{row_ref(i)} (0x{addrs[i]:x}, {texts[i].strip()!r})"
        if r in ("BRA", "JMP"):
            if not may_take(texts[i]):
                continue  # never taken: no edge, no count
            m = _BRANCH_TARGET_RE.search(texts[i])
            if m is None:
                add("indirect", i, f"the branch at {where} goes through a "
                                   "register or constant, so its targets are unknown")
            elif int(m.group(1), 16) not in pcs:
                add("branch", i, f"the branch at {where} targets {m.group(1)}, "
                                 "which is not an instruction of the function")
        elif cfgm.indirect(r) and i not in brx_targets:
            add("indirect", i, f"the indirect branch at {where} has no "
                               f"compiler-proven targets ({brx_why or 'no record proves it'})")
    st = stats or {}
    want_ind = max(0, int(st.get("term_indirect", 0)) - len(brx_targets))
    have_ind = sum(1 for r in out if r["kind"] == "indirect")
    want_br = int(st.get("bra_unresolved", 0))
    have_br = sum(1 for r in out if r["kind"] == "branch")
    for kind, short in (("indirect", want_ind - have_ind), ("branch", want_br - have_br)):
        for _ in range(max(0, short)):
            e = KtimeError(
                "ktime_cfg_unresolved",
                "a transfer the CFG counts as unresolved is not on a branch "
                f"row the scan reaches (an {kind} collective or return)",
                detail={"function": function})
            out.append(_blocker_record(e, "cfg", None, texts, addrs, lines))
    return out


def structural_blockers(function: str, texts: Sequence[str], roots: Sequence[str],
                        addrs: Sequence[int], metas: Sequence[tuple], cfg, *,
                        brx_targets: Optional[Dict[int, Tuple[int, ...]]] = None,
                        brx_why: Optional[str] = None,
                        syscalls: Optional[Dict[int, int]] = None,
                        syscall_error: Optional["KtimeError"] = None,
                        labels: Optional[Dict[str, int]] = None,
                        lines: Optional[Sequence] = None,
                        check_calls: bool = True,
                        restores: Optional[Dict[int, tuple]] = None
                        ) -> Tuple[Optional["KtimeError"], List[dict], Dict[int, int]]:
    """Every structural refusal of one function at once, so one round shows all blockers.

    -> (primary, records, call_map): ``primary`` is the first refusal in the order the
    checks always ran (syscall, cfg, calls), with the code and message a single check
    raised; None when nothing refuses. ``call_map`` holds the CALLs that passed.
    ``restores``: call_bakes'.
    """
    brx_targets = brx_targets or {}
    records: List[dict] = []
    primary: Optional[KtimeError] = syscall_error
    if syscall_error is not None:
        d = syscall_error.detail or {}
        row = d.get("row")
        records.append(_blocker_record(
            syscall_error, "syscall", row if isinstance(row, int) and row >= 0 else None,
            texts, addrs, lines))
    agg: List[dict] = []
    _check_cfg(function, cfg, brx_targets, brx_why, collect=agg)
    unproven: List[int] = []
    if agg:
        if primary is None:
            primary = agg[0]["_error"]
        rows = _cfg_row_blockers(function, texts, roots, addrs, brx_targets,
                                 brx_why, cfg.stats, lines)
        records.extend(rows)
        unproven = [r["row"] for r in rows if r["kind"] == "indirect"]
    call_map: Dict[int, int] = {}
    if check_calls:
        call_recs: List[dict] = []
        # After a syscall refusal the syscall map is unknown, so calls are checked without
        # the proof and other CALL.ABS rows are not judged.
        call_map = call_bakes(function, texts, roots, addrs, metas,
                                syscalls=syscalls, labels=labels, lines=lines,
                                indirect_targets=brx_targets, collect=call_recs,
                                unproven_indirect=unproven,
                                prove=syscall_error is None, restores=restores)
        seen = {r["row"] for r in records if r.get("row") is not None}
        call_recs = [r for r in call_recs
                     if (r["row"] not in seen or "consequence_of" in r)
                     and not (syscall_error is not None and ".ABS" in r["text"])]
        records.extend(call_recs)
        if primary is None:
            first = next((r for r in call_recs if "consequence_of" not in r), None)
            if first is not None:
                primary = first["_error"]
    if primary is not None and not unproven:
        # List what regflow's liveness would refuse next too, never as a refusal of its own.
        records.extend(_liveness_blockers(function, texts, addrs, metas,
                                          brx_targets, records, lines))
    return primary, records, call_map


def _liveness_blockers(function: str, texts: Sequence[str], addrs: Sequence[int],
                       metas: Sequence[tuple], brx_targets: Dict[int, Tuple[int, ...]],
                       records: List[dict], lines: Optional[Sequence]) -> List[dict]:
    """One record per transfer regflow's liveness cannot follow (an unpaired BSYNC, an
    unproven callee RET, a landing no row names), skipping rows already named."""
    try:
        unk = cfg_module().unknown_transfers(own_ret_base(texts, addrs, function),
                                           list(addrs), list(metas),
                                           landings=brx_targets or None)
    except Exception:  # noqa: BLE001
        return []
    seen = {r["row"] for r in records if r.get("row") is not None}
    out: List[dict] = []
    for i in sorted((set(unk.rows) - set(brx_targets)) | set(unk.unproven)):
        if i in seen:
            continue
        where = f"{row_ref(i)} (0x{addrs[i]:x}, {texts[i].strip()!r})"
        why = ("a BSYNC that no BSSY pairs on every path" if i in unk.bsync else
               "a callee RET whose return no proof ties to its CALLs"
               if i in unk.unproven else "a transfer whose landing no row names")
        e = KtimeError(
            "ktime_cfg_unresolved",
            f"function {function!r}: regflow's register liveness cannot follow "
            f"control at {where}: {why}, so ktime cannot prove which registers "
            "are free for its clocks",
            detail={"function": function, "row": i, "why": why})
        out.append(_blocker_record(e, "liveness", i, texts, addrs, lines))
    return out


def _blocker_shown(r: dict) -> str:
    """One blocker as raise_collected's message names it: its row and text, or, for a transfer
    the CFG counts on no row the scan reaches (_cfg_row_blockers), which has no row, saying so."""
    if "ref" not in r:
        return "a transfer the CFG counts on no row the scan reaches"
    return f"{r['ref']} {r['text']!r}" + (f" (line-table line {r['line']})" if r.get("line") else "")


def raise_collected(function: str, primary: "KtimeError", records: List[dict]) -> None:
    """Raise ``primary`` (same code and words) with every blocker in detail['blockers'];
    with several independent ones the message gains a sentence naming them."""
    public = [{k: v for k, v in r.items() if k != "_error"} for r in records]
    indep = [r for r in public if "consequence_of" not in r]
    detail = dict(primary.detail or {})
    detail["blockers"] = public
    message = str(primary)
    if len(indep) > 1:
        shown = "; ".join(_blocker_shown(r) for r in indep[:6])
        extra = (f" This function has {len(indep)} structural blockers in all "
                 f"(detail.blockers lists each with its row, pc and line): {shown}"
                 + (f"; and {len(indep) - 6} more" if len(indep) > 6 else "")
                 + ".")
        # Before the first "Fix:", so the prefix and the pinned closing advice stay.
        at = message.find(" Fix:")
        message = message + extra if at < 0 else message[:at] + extra + message[at:]
    raise KtimeError(primary.code, message, detail)


def attach_where(records: List[dict], cubin, function: str) -> None:
    """Add the line table's source file:line and inline chain to each record with a pc."""
    pcs = [r["pc"] for r in records if r.get("pc") is not None]
    if not pcs or cubin is None:
        return
    try:
        if isinstance(cubin, (str, os.PathLike)):
            with open(cubin, "rb") as fh:
                cubin = fh.read()
        from . import where as _where
        got = _where.source_map(bytes(cubin), function, pcs)
    except Exception:  # noqa: BLE001
        return
    for r in records:
        w = got.get(r.get("pc"))
        if w is not None:
            r["where"] = w.record()
            r["where_words"] = _where.words(w)
