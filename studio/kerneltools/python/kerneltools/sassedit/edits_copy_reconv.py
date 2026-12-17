"""Dual-copy reconvergence proof helpers extracted from sassedit.edits."""
from __future__ import annotations

import re

from rsi_core.sass_text import definite_writes

#: a branch every lane of a warp takes alike: a plain BRA, or a BRA.U on a uniform predicate, whose UP
#: registers are warp state; no guard, and a numeric displacement
_WARP_WIDE_BRA_RE = re.compile(r"^BRA(?:\.U\s+!?UP[0-6]\s*,\s*|\s+)(?:-?0x[0-9a-fA-F]+|-?\d+)\s*;?$")
#: a row no lane falls through: an unguarded EXIT, or an unguarded plain BRA
_NO_FALL_THROUGH_RE = re.compile(r"^(?:EXIT|BRA\s+(?:-?0x[0-9a-fA-F]+|-?\d+))\s*;?$")
#: the roots that may send a lane anywhere but the next row, or end it
_LEAVING_ROOTS = frozenset({"BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "BREAK", "BSSY", "BSYNC",
                            "WARPSYNC", "ENDCOLLECTIVE", "EXIT", "KILL", "BPT", "CALLU", "CALLA", "JCAL",
                            "LONGJMP", "RETU", "PRET", "RTT", "TRAP"})
#: a jump table's roots: one that the proof's EIATTR_INDIRECT_BRANCH_TARGETS record lists lands on its listed rows
_JUMP_TABLE_ROOTS = frozenset({"BRX", "BRXU"})
#: the roots whose landing no anchor or displacement names
_LANDS_ANYWHERE_ROOTS = frozenset({"BRX", "BRXU", "JMX", "JMXU", "JMP", "BREAK", "CALLU", "CALLA", "JCAL",
                                   "LONGJMP", "RETU", "PRET", "RTT", "TRAP"})
#: a BREAK of a convergence barrier, `[@[!]Pn] BREAK[.RELIABLE] [[!]Pm, ]Bk`: it takes its lanes out of barrier
#: Bk and transfers nothing, so a lane runs on to the next row, as the scheduler of record's control-flow graph
#: reads every BREAK (sass-isa/tools/stall/sass_sched/cfg.py, build_cfg's terminator edges: `elif r ==
#: "BREAK": ft()  # no control transfer`). In a dual copy's proof only an original row of this shape
#: reads as a fall-through; any other BREAK, and every one of ours, still may land anywhere. (barrier_flow's
#: return proof reads a BREAK as a BSYNC that may resume at a BSSY's label: that is where a barrier's lanes
#: meet again, which this proof, reading where each lane goes next, does not need.)
_BARRIER_BREAK_RE = re.compile(r"^(?:@!?P[0-6T]\s+)?BREAK(?:\.RELIABLE)?\s+(?:!?P[0-6T]\s*,\s*)?B\d+$")
#: the barriers no row between a moved bake and its RET may be, beside _LEAVING_ROOTS's convergence ones: a
#: block's, a barrier register move, and the memory and dependency barriers
_BARRIER_ROOTS = frozenset({"BAR", "BMOV", "MEMBAR", "DEPBAR", "ERRBAR"})
#: ptxas's collective around a shuffle in a function that calls (softmax_forward_kernel5's, 11 llm.c kernels'):
#: `WARPSYNC.COLLECTIVE Rm, L`, the SHFL, `ENDCOLLECTIVE`, and its label L the row right after the ENDCOLLECTIVE.
#: In a dual copy the copy of such a collective and the copy of its ENDCOLLECTIVE are freed together, as
#: a copied BSSY and BSYNC are. An unguarded collective names either a mask register or all lanes (.ALL,
#: as in kbm_moe_decode) and one label. No row between may leave the straight line and nothing lands inside.
_COLLECTIVE_RE = re.compile(r"^WARPSYNC\.COLLECTIVE(?:\s+R\d+\s*,\s*|\.ALL\s+)(?:-?0x[0-9a-fA-F]+|-?\d+)\s*;?$")
_END_COLLECTIVE_RE = re.compile(r"^ENDCOLLECTIVE\s*;?$")
_MOVE_RE = re.compile(r"^MOV\s+(?P<dst>R\d+),\s*(?P<src>R\d+)$")
_ZERO_HIGH_RES = (re.compile(r"^HFMA2\s+(?P<dst>R\d+),\s*-RZ,\s*RZ,\s*0,\s*0$"),
                  re.compile(r"^MOV\s+(?P<dst>R\d+),\s*(?:0x0|RZ)$"))


def _copy_lands_anywhere(text: str) -> bool:
    """For a dual copy's proof, whether a row's landing is named by no anchor or displacement: a
    _LANDS_ANYWHERE_ROOTS root, but for a barrier BREAK (_BARRIER_BREAK_RE), which falls through."""
    return _root(text) in _LANDS_ANYWHERE_ROOTS and not _BARRIER_BREAK_RE.match(text)


def _ret_through_moved_bake(texts: list[str], origins, landed: set[int], registers, ret: int,
                            bake: str) -> bool:
    """Whether the RET at row ``ret`` returns through the bake register ``bake`` by ptxas's moved-bake shape
    (_MOVED_BAKE_ROWS), read on the RET's own straight run of original rows (``origins`` not "new"), which
    the copy copies in order. The unguarded MOV into the low half must be close to the RET. The high
    half may have been zeroed earlier. Neither write can be skipped or undone, and the run between
    them and the RET cannot change the bake, transfer control or cross a barrier."""
    m = _common.RET_REL_REG_RE.match(texts[ret])
    if m is None or _guard_of(texts[ret]) is not None or origins[ret] == "new":
        return False
    reg = m.group("reg")
    high = f"R{int(reg[1:]) + 1}"
    if high == bake:
        return False
    moved = zeroed = False
    for k in range(ret - 1, -1, -1):
        if not moved and ret - k - 1 > _edits._MOVED_BAKE_ROWS:
            return False
        if k + 1 in landed or origins[k] == "new":
            return False
        t = texts[k]
        root = _root(t)
        if root in _LEAVING_ROOTS or root in _BARRIER_ROOTS:
            return False
        if not moved and (mv := _MOVE_RE.match(t)) and mv.group("dst") == reg:
            if mv.group("src") != bake:
                return False
            if zeroed:
                return True
            moved = True
            continue
        if any((z := rx.match(t)) is not None and z.group("dst") == high for rx in _ZERO_HIGH_RES):
            if zeroed:
                return False
            if moved:
                return True
            zeroed = True
            continue
        rw = registers(t)
        if rw is None or high in rw[1] or bake in rw[1] or (not moved and reg in rw[1]):
            return False
    return False


#: a register whose value a row may read: a general, uniform or predicate one (RZ, URZ, PT and UPT are
#: constants)
_VALUE_REGISTER_RE = re.compile(r"U?R\d+|U?P\d+")


def _root(text: str) -> str:
    t = text.strip()
    t = t.split(None, 1)[1] if t.startswith("@") and " " in t else t
    return t.split(None, 1)[0].split(".", 1)[0] if t else ""


# How a system call of the body finds its return and its routine (the reported case's rule 4, which the reported case reads for the reported case's
# allow-list too). ``texts`` are the rows' plain texts, ``landed`` the rows a lane may land on, and
# ``registers`` is _operand_registers bound to the operand model.

def _operand_registers(rw_mod, text: str) -> tuple[set[str], set[str]] | None:
    """(the registers ``text`` reads, the ones it writes), or None when the operand model has no rule for it or
    cannot read it."""
    try:
        c = _defuse._classify_analytic_cached(rw_mod, text)
    except Exception:                           # noqa: BLE001 - unreadable: frees nothing
        return None
    if c.ruleless:
        return None
    return ({str(r).split(".", 1)[0] for r in (c.reads or ())},
            {str(r).split(".", 1)[0] for r in (c.writes or ())})


def _run_start(texts, landed, c: int, lo: int) -> int:
    """The first row of row c's straight run, down to row lo: no row from it to the row above c sends a lane
    anywhere but the next row, and no row after it, c included, is one a lane may land on."""
    k = c
    while k > lo and k not in landed and _root(texts[k - 1]) not in _LEAVING_ROOTS:
        k -= 1
    return k


def _unwritten(texts, registers, regs: set[str], lo: int, hi: int) -> bool:
    """Whether no row after row lo and before row hi writes a register of ``regs``, by an operand model that
    reads every one of them."""
    for u in range(lo + 1, hi):
        rw = registers(texts[u])
        if rw is None or rw[1] & regs:
            return False
    return True


def _own_lepc(texts, landed, registers, c: int, lo: int) -> int | None:
    """The row of the LEPC above the system call at row c, down to row lo, that forms its return address: the
    nearest LEPC above it, an unguarded `LEPC R20`, on c's own straight run, with R20 and R21 unwritten between
    them; else None. Whether it names the row after c is the caller's to judge."""
    k = next((k for k in range(c - 1, lo - 1, -1) if _root(texts[k]) == "LEPC"), None)
    m = _common.LEPC_RE.match(texts[k]) if k is not None else None
    if m is None or m.group("reg") != "R20" or texts[k].startswith("@") or k < _run_start(texts, landed, c, lo):
        return None
    return k if _unwritten(texts, registers, {"R20", "R21"}, k, c) else None


def _routine_rows(texts, origins, landed, registers, j: int, first: int) -> list[tuple[int, str, int]] | None:
    """How the system call at original row j finds its routine: the rows on j's own straight run, down to row
    ``first``, that compute its register pair Rn and Rn+1 from constants alone, as ``(row, register, the row that
    reads it)``, read upwards from j (ptxas's `MOV R0, <slot>` then `LDC.64 Rn, c[0x4][R0]`). Each is original
    and unguarded, has a root of _ROUTINE_ROOTS and writes the whole register, and every register a row of them
    reads is written by a row of them above it. None for any other way."""
    m = re.match(r"^CALL\.ABS\.NOINC\s+R(\d+)$", texts[j])
    if m is None:
        return None
    need = {f"R{m.group(1)}": j, f"R{int(m.group(1)) + 1}": j}  # a register -> the last row that reads it
    out: list[tuple[int, str, int]] = []
    for k in range(j - 1, _run_start(texts, landed, j, first) - 1, -1):
        if not need:
            break
        rw = registers(texts[k])
        if rw is None:
            return None
        hit = rw[1] & set(need)
        if not hit:
            continue
        if (origins[k] == "new" or _root(texts[k]) not in _edits._ROUTINE_ROOTS
                or _guard_of(texts[k]) is not None or not hit <= definite_writes(texts[k], rw[1])):
            return None
        out += [(k, x, need.pop(x)) for x in sorted(hit)]
        for x in sorted(rw[0]):
            if _VALUE_REGISTER_RE.fullmatch(x) and x not in need:
                need[x] = k
    return None if need else out


def _body_system_call(texts, origins, landed, registers, listed, first: int, i: int) -> bool:
    """Whether original row i is a system call that returns to the row right after it and calls its own
    routine: an unguarded `CALL.ABS.NOINC Rn` at an origin ``listed`` names (EIATTR_SYSCALL_OFFSETS'), whose own
    LEPC (_own_lepc, down to row ``first``) is an original row that names the row after it, and whose routine
    its own straight run computes (_routine_rows), with no row between each of those rows and the row that
    reads its register writing that register."""
    pc = _project._parse_map_uint(origins[i], 32) if origins[i] != "new" else None
    if pc is None or pc not in listed or not _common.CALL_ABS_RE.match(texts[i]):
        return False
    k = _own_lepc(texts, landed, registers, i, first)
    if k is None or origins[k] == "new":
        return False
    try:
        named = _project._parse_map_uint(origins[k], 32) + int(_common.LEPC_RE.match(texts[k]).group("target"), 0)
    except (TypeError, ValueError):
        return False
    rows = _routine_rows(texts, origins, landed, registers, i, first)
    here = _run_start(texts, landed, i, first)
    return named == pc + 16 and rows is not None \
        and all(here <= d < u and _unwritten(texts, registers, {x}, d, u) for d, x, u in rows)


def _copy_reconvergence(decoded, origins, attrs, ret_regs, proof_copy_of=None, *,
                        proof_rows: tuple[int, int],
                        syscalls: set[int] | None = None,
                        jump_tables: dict[int, tuple[int, ...]] | None = None) -> tuple[set[int], set[int]] | None:
    """``(BSSY and BSYNC rows and ptxas's collectives with their ENDCOLLECTIVE rows (_COLLECTIVE_RE), rows that
    branch to themselves)`` of a dual copy (ktime's and SASS Trace's,
    dualcopy.py) that pass the proof of a CALL the edit re-proves, or None, and then every row keeps
    its refusal. _proven_return asks only while the retargeting refuses what it cannot re-aim (no
    --allow-skips), and ``proof_rows`` is that proof's own (the original row it holds the address from, the
    original CALL). ``syscalls`` is that proof's own list too: the origins of the CALLs that
    EIATTR_SYSCALL_OFFSETS names, the only ones granted the system-call ABI. A system call is an unguarded
    `CALL.ABS.NOINC Rn` at an origin the list names, so its routine lies outside the function, and it
    returns through R20:R21, which the `LEPC R20` above it forms (the risk is the proof's own: it trusts
    ptxas's list and the ABI). ``jump_tables`` is that proof's own as well, ``{BRX origin pc: target origin
    pcs}`` from the cubin's EIATTR_INDIRECT_BRANCH_TARGETS: a BRX or BRXU it lists, with every target an
    original row, lands on those rows and nowhere else. The copy's map is its rows' ``COPYOF``
    (ktime's copy) or ``proof_copy_of`` (a recipe insert op's ``return_proof_origins``, SASS Trace's copy);
    no map, or two that disagree, frees nothing.
    A branch to itself that carries no anchor lands on its own row, as the retargeting reads it. The copy
    is the run of inserted rows after the last original row, and its rows qualify together, only when all
    of these hold.
    1. Every row the map names lies in the copy and names a row of the input.
    2. The copy starts where the function does: its first copied row, past rows of ours at its start, is
       the copy of the first original row, the function's entry. (A copied callee's entry is not the copy's:
       by 3, a lane outside every callee reaches it only by a copied CALL, which lands there by its anchor.)
       Every copied row is its original's, guard and modifiers included, and none is passed over for never
       running: a PC-relative one by its anchor landing on the copy of its original's target (rows of ours
       may come first there, but no row of a seam), or, for a branch to itself, by carrying no anchor; a RET.REL by returning
       relative to its original's base; a copied return-pc bake by changing only its immediate, from the
       return pc of an original CALL to that of the CALL's copy (dualcopy.rebake_returns), and only when it
       is the bake that 3 finds for that copy; a copied `LEPC R20` by changing only its displacement, and
       only when it is the LEPC that 3 finds for a copied system call (dualcopy.copy_body relabels it, and
       dualcopy.check_syscall_returns checks it); and every other row by its original's text. The copy keeps
       its original's order: a copied row a lane may run on from is followed, past rows of ours, by the copy
       of its original's next row, and when that next row has no copy there, the copy frees nothing. So
       only a copied row that stops every lane (an unguarded EXIT, BRA or RET), or the copy of a row with no
       next original row (the function's last row, or one whose next row the edit removed), may be followed
       by rows of ours alone. A copied ptxas collective (_COLLECTIVE_RE) is freed only with the copy of the
       ENDCOLLECTIVE right above its label, when it lands on the copied row right after that ENDCOLLECTIVE's
       copy, no row of the copy between them (copied or ours) may leave the straight line, and nothing lands
       past the collective up to that ENDCOLLECTIVE; either alone keeps its refusal. A copy that holds the
       same collective twice frees only its later pair. A listed BRX has no copy: its seam stands in its place
       (dualcopy.jump_table_rows), the rows of ours after the copy of the row above it, up to the last branch
       before the next copied row. Each branch of the seam lands by its anchor on the first copy row of a
       listed target, or for a guarded BRX of the row below it, and the last one is unguarded, so no lane
       runs on past it into the rows of ours that follow (the next row's own); only the copy the seam follows
       may be followed by it, and a branch to the BRX lands in its seam. A copied BRX still frees nothing.
    3. No row of the copy that may run leaves it. A lane enters a callee only by a CALL to its entry and
       runs no RET outside one: the original rows a lane may run from the function's entry, outside every
       callee, hold no RET and no row of a callee. A callee is the original rows a call may run before it
       returns, read along every way on, and a row whose way on cannot be read frees nothing. The original
       of every copied CALL.REL moves, and its return row stays, so the retargeting re-proves that original
       CALL with a proof of its own, which asks this rule with its own rows (unless the CALL can never call,
       `@!PT CALL`, in the copy too); the copy of a CALL.REL that keeps its pc, or has no return row, frees
       nothing. Every copied CALL.REL has a bake of its own return pc, into the register that every copied
       RET.REL of its callee returns through, or that ptxas's moved-bake shape copies into that RET's register
       right above it (_ret_through_moved_bake needs both `MOV Rr, Rb` and a zeroing of Rr+1 on the straight
       run ending in `RET Rr`). The inserted row the proof finds for that bake is the copy's
       re-baked copy of an original row that bakes the CALL's return pc (2), and for the copy of the CALL
       whose proof asks, of the row that proof holds the address from. So in an edit that passes, the bake
       of every copied CALL copies the bake its original's own proof holds: for a copy that re-bakes a row
       that only looks like it, this frees nothing for that CALL's own proof, and the copy's BSSY refuses
       there. From that bake to the CALL the copy is one straight run, as retaddr asks of the original's: no
       row between them sends a lane anywhere but the next row, and no row lands after the bake, the CALL
       included. No row of ours between them writes R1 or reaches local memory, where the return pc may be
       spilled. When no inserted row bakes that pc, and the copy has a row to free, this raises the
       inserted-CALL refusal, once 1, 4, the start, the copy's last row, the copy's own rows, its order,
       the walk outside every callee, the move of every copied CALL.REL's original, every copied CALL.REL
       that has a bake and every copied system call pass, and before the checks of the changed rows and
       of a RET that ends the copy; it does not read the unbaked CALL's own callee. Otherwise, and for
       a bake into another register, the copy frees nothing. No row of ours that runs on into a copied
       callee row, or that one runs on into, writes a register that a copied row of that callee names,
       writes R1 or reaches local memory. A copied CALL that is not PC-relative frees nothing unless it
       is a copied system call: its original's text, and its original a system call that 4 admits. Its own
       LEPC, the nearest LEPC above it, is the copy of its original's own LEPC (for the copy of the CALL
       whose proof asks, of the LEPC that proof holds the address from), unguarded, and names the copy row
       right after the CALL, so the routine returns into the copy; from that LEPC to the CALL the copy is
       one straight run on which no row writes R20 or R21. When that LEPC names another row, and the copy
       has a row to free, this raises the copied-LEPC refusal, at the point of the inserted-CALL refusal
       and after it. The copied CALL also calls its original's routine. A call's routine is the one its
       register pair Rn and Rn+1 holds, and the original CALL's own straight run computes the pair from
       constants alone: read upwards, the rows that write a register the CALL, or another of those rows,
       reads are original and unguarded, are a MOV, an IMAD or a constant-bank LDC (so no row of ours can
       change what they load) and write the whole register, and every register they read is written so
       above them (ptxas's `MOV R0, <slot>` then `LDC.64 Rn, c[0x4][R0]`). At the call each of those rows
       (for a copied CALL, its copy) lies on the call's own straight run, and no row between it and the
       row that reads its register writes that register. Every row of ours in the copy has a class the
       operand model reads, and none transfers anywhere, except that a row of ours may be an EXIT, a
       branch to itself, or a branch of a listed BRX's seam, whose rows run inside a callee when the BRX is
       one of its rows. The copy's last row that may run, past ptxas's padding, is an unguarded EXIT or
       BRA, or a copied unguarded RET.REL that is one of the copied returns of a callee whose bake holds
       (SASS Trace copies only the reachable rows, so its copy may end in its callee's RET). A RET of ours
       or a guarded one there frees nothing.
    4. Only warps that ran no original row enter the copy: every transfer before the first original row is
       a branch every lane of the warp takes alike, to the first original row or the copy's first row; no
       row at or after the first original row lands before it, and none outside the copy lands in it or
       falls into it; every original CALL that may run is a CALL.REL to an immediate, or a system call
       whose own LEPC, the nearest LEPC above it in the body, is an original unguarded `LEPC R20` that
       names the row after it, on one straight run on which no row writes R20 or R21, and which calls its
       own routine, as 3 reads a call's routine (the retargeting re-aims that LEPC at the row after the
       CALL, a row of the body); every original PC-relative row lands by its displacement, and a listed BRX on
       its listed rows; and no other row may land anywhere (BRX, JMX, JMP, a BREAK of any form but a barrier's,
       an opaque transfer). A barrier BREAK
       (_BARRIER_BREAK_RE) transfers nothing and falls through, as the scheduler of record's control-flow graph
       reads it; one of ours, or one between a copied CALL's bake and that CALL, still refuses.
    By 4 a warp that runs a copy row has run no original row, and all its lanes are in the copy. By 2's
    start, order and landings its lanes run the copy's rows as the original's run, and by 3 a lane outside
    every callee enters a callee only by a copied CALL, after that CALL's bake on one straight run. That
    bake re-bakes the copy of the bake its original's proof holds, so the callee's copied rows carry the
    copy's return pc where the original's carry the original's, and return through it into the copy. A
    copied system call calls its original's routine, which runs no row of the function and returns through
    the address its own LEPC formed, the copy row right after it; so the warp never leaves the copy. It
    runs no row where an original CALL's address is live, and no copy BSSY re-arms a barrier an original
    BSYNC waits on (the B registers are warp state). By 2 and 3 the copy reconverges
    and returns as the original does, on copy rows."""
    from rsi_core.sass_text import never_runs
    copy_of = _attrs._copy_of_rows(origins, attrs) if attrs is not None else {}
    if proof_copy_of:
        if copy_of and copy_of != proof_copy_of:
            return None                         # two maps that disagree
        copy_of = dict(proof_copy_of)
    original = [i for i, o in enumerate(origins) if o != "new"]
    if not copy_of or not original or attrs is None:
        return None
    texts = [re.sub(r"\.reuse\b", "", s.split("//", 1)[0]).strip().rstrip(";").strip() for s in decoded]
    first, last, n = original[0], original[-1], len(decoded)
    in_copy = range(last + 1, n)
    row_of: dict[int, int] = {}
    for i in original:
        pc = _project._parse_map_uint(origins[i], 32)
        if pc is None:
            return None
        row_of[pc] = i
    if any(r not in in_copy or o not in row_of for r, o in copy_of.items()):
        return None
    # 2: the copy starts where the function does. Past rows of ours at its start, where the prologue's branch
    # lands, its first copied row is the copy of the first original row, the function's entry.
    if row_of[copy_of[min(copy_of)]] != first:
        return None
    lands = {i: t for i, _s, t in _edits._region_branch_targets(decoded, origins, attrs)}
    landed = {t for t in lands.values() if t is not None}
    # the listed jump tables, by the BRX's row: each lands on its listed rows, all original ones
    tables: dict[int, tuple[int, ...]] = {}
    for b_pc, targets in (jump_tables or {}).items():
        b = row_of.get(b_pc)
        if b is not None and _root(texts[b]) in _JUMP_TABLE_ROOTS and targets and all(t in row_of for t in targets):
            tables[b] = tuple(targets)
    landed |= {row_of[t] for targets in tables.values() for t in targets}
    runs = [not never_runs(t) for t in texts]
    rw_mod = _defuse._load_sass_rw()

    def registers(text: str) -> tuple[set[str], set[str]] | None:
        return _operand_registers(rw_mod, text)

    def anchored(r: int) -> bool:
        return (_attrs._attrs_branch_target(attrs[r]) is not None
                or _attrs._attrs_branch_anchor_rel(attrs[r]) is not None)

    def copy_landing(r: int, target_pc: int) -> bool:
        """Whether row r lands by its anchor on the first copy row of the input row at ``target_pc`` (our own
        uncopied rows may come first)."""
        q = lands.get(r)
        if q is None or q not in in_copy:
            return False
        if row_of.get(target_pc) in seams:
            return q in seams[row_of[target_pc]]  # a listed BRX: into the seam that stands in its place
        while q in in_copy and q not in copy_of and q not in seam_of:
            q += 1                              # past rows of ours, but never through a seam, whose rows branch
        return copy_of.get(q) == target_pc

    def last_running(end: int, floor: int) -> int:
        """The last row at or before ``end``, down to ``floor``, that is not ptxas's padding (a NOP that
        nothing lands on)."""
        k = end
        while k > floor and texts[k] == "NOP" and k not in landed:
            k -= 1
        return k

    def stops(i: int) -> bool:
        """Whether no lane runs on from row i into the next row: it runs and is an unguarded EXIT, BRA or
        RET."""
        t = texts[i]
        return runs[i] and bool(_NO_FALL_THROUGH_RE.match(t) or (_root(t) == "RET" and _guard_of(t) is None))

    listed = set(syscalls or ())

    def system_call(i: int) -> bool:
        """Whether original row i is a system call: an unguarded `CALL.ABS.NOINC Rn` at an origin the list
        names."""
        return origins[i] != "new" and bool(_common.CALL_ABS_RE.match(texts[i])) \
            and _project._parse_map_uint(origins[i], 32) in listed

    def run_start(c: int, lo: int) -> int:
        return _run_start(texts, landed, c, lo)

    def unwritten(regs: set[str], lo: int, hi: int) -> bool:
        return _unwritten(texts, registers, regs, lo, hi)

    def own_lepc(c: int, lo: int) -> int | None:
        return _own_lepc(texts, landed, registers, c, lo)

    def lepc_names(k: int) -> int | None:
        """The pc the LEPC at row k names: an original's by its origin, a row of the copy's by its own row."""
        try:
            disp = int(_common.LEPC_RE.match(texts[k]).group("target"), 0)
        except (AttributeError, ValueError):
            return None
        if k in in_copy:
            return 16 * k + disp
        return None if origins[k] == "new" else _project._parse_map_uint(origins[k], 32) + disp

    def routine_rows(j: int) -> list[tuple[int, str, int]] | None:
        return _routine_rows(texts, origins, landed, registers, j, first)

    def calls_its_routine(c: int, j: int, lo: int) -> bool:
        """Whether the system call at row c (the body's original row j, or j's copy) calls j's routine: it
        finds it as routine_rows reads j's, and at c each of those rows (for a copy, its copy) lies on c's
        own straight run down to row lo, with no row between it and the row that reads its register writing
        that register."""
        rows = routine_rows(j)
        if rows is None:
            return False

        def at(k: int) -> int | None:
            if c == j or k == j:
                return c if k == j else k
            copies = [q for q, p in copy_of.items() if p == _project._parse_map_uint(origins[k], 32)]
            return copies[0] if len(copies) == 1 else None

        here = run_start(c, lo)
        for d, x, u in rows:
            qd, qu = at(d), at(u)
            if qd is None or qu is None or not here <= qd < qu or not unwritten({x}, qd, qu):
                return False
        return True

    def body_system_call(i: int) -> bool:
        """Whether original row i is a system call that returns to the row right after it and calls its own
        routine (4)."""
        return _body_system_call(texts, origins, landed, registers, listed, first, i)

    def rebake(t: str, t_o: str) -> tuple[bool, int] | None:
        """For a copy row whose text ``t`` is not its original's ``t_o``, when ``t`` is ``t_o`` with only its
        baked immediate changed and ``t_o``'s immediate is the return pc of an original CALL that has one
        copy: (whether ``t``'s immediate is the return pc of that copy, the copy's row). None for any other
        difference. The row must still be the bake the proof finds for that copy (judged below)."""
        mc, mo = _common.BAKED_RET_RE.match(t), _common.BAKED_RET_RE.match(t_o)
        if mc is None or mo is None or mc.group("head") != mo.group("head") \
                or mc.group("tail") != mo.group("tail"):
            return None
        try:
            imm, call_pc = int(mc.group("imm"), 0), int(mo.group("imm"), 0) - 16
        except ValueError:
            return None
        copies = [q for q, p in copy_of.items() if p == call_pc]
        if call_pc not in row_of or _root(texts[row_of[call_pc]]) != "CALL" or len(copies) != 1:
            return None
        return imm == 16 * (copies[0] + 1), copies[0]

    def walk(entry_pc: int, enter_calls: bool) -> set[int] | None:
        """The original rows a lane may run from ``entry_pc`` along every way on (a fall-through, a
        PC-relative target, a CALL's return point, and with ``enter_calls`` the CALL's target too) up to
        the rows no lane runs on from, or None when a row's way on cannot be read. With ``enter_calls``
        these are the rows a call to ``entry_pc`` may run before it returns (its callee); without it, from
        the function's entry, the rows a lane may run outside every callee. A system call's way on is the
        row after it, where its routine returns (4 judges each that may run)."""
        seen: set[int] = set()
        todo = [entry_pc]
        while todo:
            pc = todo.pop()
            i = row_of.get(pc)
            if i is None:
                return None
            if i in seen:
                continue
            seen.add(i)
            t, root = texts[i], _root(texts[i])
            if i in tables:
                todo.extend(tables[i])
                if _guard_of(t) is not None:
                    todo.append(pc + 16)        # where its guard is false
                continue
            if _copy_lands_anywhere(t) or (root == "CALL" and not _IMMEDIATE_CALL_RE.match(t)
                                           and not system_call(i)):
                return None
            m = _common.PCREL_RE.match(t)
            if m is not None and root != "RET" and (enter_calls or root != "CALL"):
                try:
                    todo.append(pc + int(m.group("target"), 0))
                except ValueError:
                    return None
            if not stops(i):
                todo.append(pc + 16)            # it may fall through, or a CALL returns there
        return seen

    # 4: the rows outside the copy
    for i in range(last + 1):
        if not runs[i]:
            continue
        t, root = texts[i], _root(texts[i])
        # only an original barrier BREAK falls through here: one of ours refuses, as it did before
        if (_copy_lands_anywhere(t) and i not in tables) or (root == "BREAK" and origins[i] == "new"):
            return None
        if origins[i] != "new":
            if (root == "CALL" and not _IMMEDIATE_CALL_RE.match(t) and not body_system_call(i)) \
                    or (i in lands and lands[i] is None):
                return None
        elif i < first:
            # the prologue: a branch there sends every lane of the warp one way, into the body or the copy
            if root in _LEAVING_ROOTS and not (_WARP_WIDE_BRA_RE.match(t) and lands.get(i) in (first, last + 1)):
                return None
        elif (i in lands and (lands[i] is None or lands[i] in in_copy)) or _UNANCHORED_TRANSFER_RE.match(t):
            return None                         # an inserted row in the body that may go into the copy
    if any(t is not None and t < first for i, t in lands.items() if i >= first):
        return None
    if not _NO_FALL_THROUGH_RE.match(texts[last_running(last, first)]):
        return None                             # a lane may run off the original body into the copy
    # the copy's last row that may run is an unguarded EXIT or BRA, or a copied unguarded RET that returns
    # through a bake 3 proves (judged below)
    end = last_running(n - 1, last + 1)
    end_ret = None
    if not _NO_FALL_THROUGH_RE.match(texts[end]):
        if end not in copy_of or _root(texts[end]) != "RET" or not stops(end):
            return None
        end_ret = end
    # 2: the copy keeps its original's order (judged below), read through each row's next and last copied rows
    after: dict[int, int | None] = {}           # each row of the copy -> the next copied row after it
    nxt = None
    for r in reversed(in_copy):
        after[r] = nxt
        if r in copy_of:
            nxt = r
    before: dict[int, int | None] = {}          # each row of the copy -> the last copied row before it
    prv = None
    for r in in_copy:
        before[r] = prv
        if r in copy_of:
            prv = r
    # 2: each listed BRX's seam, the rows of ours after the copy of the row above it, up to its last branch
    copies = {o: r for r, o in copy_of.items()}
    seams: dict[int, range] = {}                # a listed BRX's row -> its seam's rows
    goes: dict[int, set[int]] = {}              # a listed BRX's row -> the pcs a lane there may go to
    for b, targets in tables.items():
        pc = _project._parse_map_uint(origins[b], 32)
        above = copies.get(pc - 16)
        if pc in copies or above is None:
            return None                         # a copied BRX, or no copy of the row above to place its seam
        goes[b] = set(targets) | ({pc + 16} if _guard_of(texts[b]) is not None else set())
        # the seam ends at its last branch, which must be unguarded: the rows of ours after it, up to the next
        # copied row, are that row's own (SASS Trace's vote and records), and no lane falls into them from the seam
        region = range(above + 1, n if after[above] is None else after[above])
        end = next((r for r in reversed(region) if runs[r] and _root(texts[r]) == "BRA"), None)
        if end is None or not _NO_FALL_THROUGH_RE.match(texts[end]):
            return None                         # a lane might run on past the seam
        seams[b] = range(above + 1, end + 1)
    seam_of = {r: b for b, rows in seams.items() for r in rows}
    # 3 and 2: the copy's own rows
    freed: set[int] = set()
    loops: set[int] = set()
    collectives: dict[int, int] = {}            # the pc of the original row above a copied collective's label -> it
    ends: dict[int, int] = {}                   # a copied ENDCOLLECTIVE's original pc -> it
    calls: list[tuple[int, int]] = []           # (a copied CALL, its callee's entry pc)
    wrong_bakes: list[int] = []
    baked_for: dict[int, int] = {}              # a rebaked copy row -> the copied CALL it names
    system_calls: list[int] = []                # the copied system calls
    relabelled: set[int] = set()                # copied LEPC rows whose displacement is not their original's
    for r in in_copy:
        t, root = texts[r], _root(texts[r])
        o = copy_of.get(r)
        if o is None:
            # ours: a class the operand model reads, and no transfer but an EXIT or a branch to itself
            if registers(t) is None:
                return None
            if not runs[r]:
                continue
            if t == "BRA 0x0" and not anchored(r):
                loops.add(r)
            elif root == "BRA" and r in seam_of and any(copy_landing(r, p) for p in goes[seam_of[r]]):
                pass                            # a branch of a listed BRX's seam, to where the BRX may go
            elif root in _LEAVING_ROOTS and root != "EXIT":
                return None
            continue
        j = row_of[o]
        if _root(texts[j]) != root or _copy_lands_anywhere(t):
            return None
        mr, mo = _common.PCREL_RE.match(t), _common.PCREL_RE.match(texts[j])
        if mr is not None or mo is not None:
            if mr is None or mo is None or mr.group("head").strip() != mo.group("head").strip() \
                    or mr.group("tail").strip() != mo.group("tail").strip():
                return None
            try:
                disp_c, disp_o = int(mr.group("target"), 0), int(mo.group("target"), 0)
            except ValueError:
                return None
            to_itself = disp_c == disp_o == 0 and not anchored(r)
            if not (to_itself or copy_landing(r, o + disp_o)):
                return None
            if root == "CALL":
                calls.append((r, o + disp_o))
            elif root == "BSSY":
                freed.add(r)
            elif root == "WARPSYNC" and _COLLECTIVE_RE.match(t) and not to_itself:
                collectives[o + disp_o - 16] = r     # freed with its ENDCOLLECTIVE's copy, below
            elif root == "BRA" and to_itself:
                loops.add(r)                    # a copy of the function's own branch to itself
        elif root == "CALL":
            # a copied CALL that is not PC-relative: only a copied system call, judged below with its LEPC
            if t != texts[j] or not body_system_call(j):
                return None
            system_calls.append(r)
        elif root == "LEPC" and t != texts[j]:
            mr, mo = _common.LEPC_RE.match(t), _common.LEPC_RE.match(texts[j])
            if mr is None or mo is None or mr.group("head") != mo.group("head") \
                    or mr.group("tail") != mo.group("tail"):
                return None
            relabelled.add(r)                   # judged below: it must be a copied system call's own LEPC
        elif root == "RET":
            mr, mo = _common.RET_REL_TARGET_RE.match(t), _common.RET_REL_TARGET_RE.match(texts[j])
            try:
                same = (mr is not None and mo is not None
                        and mr.group("head").strip() == mo.group("head").strip()
                        and 16 * r + int(mr.group("target"), 0) == o + int(mo.group("target"), 0))
            except ValueError:
                same = False
            if not same:
                return None
        elif t != texts[j]:
            got = rebake(t, texts[j])
            if got is None:
                return None
            if got[0]:
                baked_for[r] = got[1]           # judged below: it must be that CALL's own bake
            else:
                wrong_bakes.append(r)           # judged below: its CALL has no bake of its own return pc
        elif root == "BSYNC":
            freed.add(r)
        elif root == "ENDCOLLECTIVE" and _END_COLLECTIVE_RE.match(t):
            ends[o] = r
    # 2: the copy keeps its original's order. A copied row a lane may run on from is followed, past rows of
    # ours, by the copy of its original's next row; when that next row has no copy there (none at all, or
    # another row's copy comes first) the copy frees nothing. So only a copied row that stops every lane, or
    # the copy of a row with no next original row, may be followed by rows of ours alone.
    for r, o in copy_of.items():
        if row_of.get(o + 16) in seams and seams[row_of[o + 16]].start == r + 1:
            continue                            # the seam of the listed BRX below follows, and no lane runs past it
        if not stops(r) and copy_of.get(after[r]) != (o + 16 if o + 16 in row_of else None):
            return None
    # ptxas's collective (_COLLECTIVE_RE): a copied WARPSYNC.COLLECTIVE is freed with the copy of the
    # ENDCOLLECTIVE right above its label, when it lands on the copied row right after that ENDCOLLECTIVE's copy
    # (that occurrence of the label, not a later copy of the same row), no row of the copy between them, copied
    # or ours, may leave the straight line, and nothing lands past the collective up to its ENDCOLLECTIVE, so a
    # lane enters it only at its start; either alone keeps its
    # refusal
    for e, c in collectives.items():
        end = ends.get(e)
        if end is None or not c < end:
            continue
        q = lands.get(c)
        while q is not None and q in in_copy and q not in copy_of and q not in seam_of:
            q += 1                              # past rows of ours, as copy_landing reads the landing
        if q == after[end] and all(_root(texts[u]) not in _LEAVING_ROOTS for u in range(c + 1, end)) \
                and not landed & set(range(c + 1, end + 1)):
            freed |= {c, end}
    # 3: a lane enters a callee only by a CALL to its entry, and runs no RET outside one. By 2 the copy runs
    # as its original does, so the original's rows show it: those a lane may run from the function's entry
    # outside every callee hold no RET and no row of a callee.
    outside = walk(_project._parse_map_uint(origins[first], 32), enter_calls=False)
    if outside is None or any(_root(texts[i]) == "RET" for i in outside):
        return None
    # 3: each copied CALL's bake, the straight run from it to the CALL, and the rows of ours in its callee
    unbaked: list[int] = []
    bakes: dict[int, int] = {}                  # a copied CALL -> the bake the proof finds for it
    returns_through_a_bake: set[int] = set()    # the copied RET.REL rows of the callees whose bake holds
    for c, entry in calls:
        # the original of every copied CALL moves, and its return row stays, so the retargeting re-proves that
        # CALL with a proof of its own, which asks with its own row (the cut on the bake below), unless it can
        # never call (`@!PT CALL`), in the copy too; the copy of a CALL that keeps its pc, or has no return
        # row, is not re-proved that way, and frees nothing
        o = copy_of[c]
        if o + 16 not in row_of or 16 * row_of[o] == o:
            return None
        b = _find_inserted_baked_return_row(decoded, origins, c, ret_regs)
        if b is None:
            unbaked.append(c)
            continue
        bakes[c] = b
        # the bake is the copy's re-baked copy of an original row that bakes this CALL's return pc (2), which
        # lies in the copy: a row of ours that bakes the same pc, below a copied spill of the original's pc,
        # frees nothing
        if baked_for.get(b) != c:
            return None
        # for the copy of the CALL whose proof asks, the bake copies the row that proof holds the address from:
        # a re-baked copy of a constant that only looks like the bake, beside an unchanged copy of the real one
        # that the callee reloads from the stack or copies into its RET's register, frees nothing
        if row_of[o] == proof_rows[1] and row_of[copy_of[b]] != proof_rows[0]:
            return None
        # from the bake to the CALL the copy is one straight run, as retaddr asks of the original's: no row
        # between them sends a lane anywhere but the next row, and no row lands after the bake, the CALL
        # included, so every lane that runs the CALL ran the bake and only the rows between
        if any(_root(texts[u]) in _LEAVING_ROOTS for u in range(b + 1, c)) or any(b < t <= c for t in landed):
            return None
        for u in range(b + 1, c):
            # the CALL's return pc may be spilled to the stack on its way there (retaddr's slot), so no row of
            # ours between the bake and the CALL writes R1 or reaches local memory
            if u not in copy_of and ("R1" in registers(texts[u])[1]
                                     or _LOCAL_OR_GENERIC_MEMORY_RE.match(texts[u])):
                return None
        rows = walk(entry, enter_calls=True)
        if rows is None or rows & outside:
            return None
        body = {q for q, p in copy_of.items() if row_of[p] in rows}
        reg = _common.BAKED_RET_RE.match(decoded[b].strip()).group("reg")
        returns = [(q, _common.RET_REL_REG_RE.match(texts[q])) for q in body if _root(texts[q]) == "RET"]
        # each copied RET returns through the bake's register, or through ptxas's move of it right above the
        # RET, read on the original rows, which the copy's rows copy in order (2)
        if not returns or any(m is None or (m.group("reg") != reg and not _ret_through_moved_bake(
                texts, origins, landed, registers, row_of[copy_of[q]], reg)) for q, m in returns):
            return None
        returns_through_a_bake |= {q for q in body if _root(texts[q]) == "RET"}
        named: set[str] = set()
        for q in body:
            rw = registers(texts[q])
            if rw is None:
                return None
            named |= rw[0] | rw[1]
        for u in in_copy:
            # a row of ours runs inside the callee when it runs on into a callee row, or a callee row runs
            # on into it (by 2, only past the copy of a row with no next original row), or it is in the seam
            # of a listed BRX of the callee
            inside = after[u] in body or (before[u] in body and not stops(before[u])) or seam_of.get(u) in rows
            if u in copy_of or not inside:
                continue
            writes = registers(texts[u])[1]     # every row of ours has a class (above)
            if writes & named or "R1" in writes or _LOCAL_OR_GENERIC_MEMORY_RE.match(texts[u]):
                return None
    # 3: each copied system call returns through its own LEPC, the copy of its original's own, and calls its
    # original's routine
    misnamed: list[tuple[int, int]] = []        # (an own LEPC that names another row, its copied system call)
    own_lepcs: set[int] = set()
    for c in system_calls:
        j = row_of[copy_of[c]]
        k_o, k = own_lepc(j, first), own_lepc(c, last + 1)     # 4 found the original's
        if k is None or copy_of.get(k) != _project._parse_map_uint(origins[k_o], 32) \
                or (j == proof_rows[1] and k_o != proof_rows[0]) or not calls_its_routine(c, j, last + 1):
            return None
        own_lepcs.add(k)
        if lepc_names(k) != 16 * (c + 1):
            misnamed.append((k, c))
    if (freed or loops) and unbaked:
        r = unbaked[0]
        raise ValueError(
            f"inserted CALL at pc 0x{r * 16:x} ({decoded[r].strip()!r}) in a copy of the function: no inserted row "
            f"above it bakes its return pc 0x{(r + 1) * 16:x} into a register a RET.REL returns through, so the "
            "copy's reconvergence rows cannot pass. Bake the copy's own return pc right above it")
    if (freed or loops) and misnamed:
        k, c = misnamed[0]
        raise ValueError(
            f"inserted LEPC at pc 0x{k * 16:x} ({decoded[k].strip()!r}) in a copy of the function names pc "
            f"0x{lepc_names(k):x}, not the row right after the copied system CALL at pc 0x{c * 16:x}, so the "
            "routine would return to the wrong row, and the copy's reconvergence rows cannot pass. "
            f"Name pc 0x{(c + 1) * 16:x}, the row right after the CALL")
    if unbaked or wrong_bakes or misnamed:
        return None
    if any(bakes.get(c) != r for r, c in baked_for.items()):
        return None                             # a changed row that is not its CALL's own bake
    if relabelled - own_lepcs:
        return None                             # a changed LEPC that is no copied system call's own
    if end_ret is not None and end_ret not in returns_through_a_bake:
        return None                             # the copy ends in a RET no proven bake returns through
    return freed, loops

# imported last: import cycles are harmless
from kerneltools.sassedit import attrs as _attrs  # noqa: E402
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import defuse as _defuse  # noqa: E402
from kerneltools.sassedit import edits as _edits  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit.edits_retaddr import (  # noqa: E402
    _IMMEDIATE_CALL_RE,
    _LOCAL_OR_GENERIC_MEMORY_RE,
    _UNANCHORED_TRANSFER_RE,
    _find_inserted_baked_return_row,
    _guard_of,
)
