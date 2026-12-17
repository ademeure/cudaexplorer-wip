"""Return-address proof and rebake helpers extracted from sassedit.edits."""
from __future__ import annotations

import re

def _ret_rel_registers(decoded: list[str]) -> set[str]:
    """The registers every RET.REL returns through; a RET that never returns (`@!PT RET.REL`) returns
    through nothing."""
    from rsi_core.sass_text import never_transfers
    out: set[str] = set()
    for sass in decoded:
        m = _common.RET_REL_REG_RE.match(sass)
        if m and not never_transfers(sass.strip().rstrip(";")):
            out.add(m.group("reg"))
    return out


def _rows_write(rows: list[str], reg: str) -> bool:
    """Whether any row writes ``reg``, a pair or quad half included (`LDG.E.64 R4` writes R5), by the
    scheduler of record's operand model; a row it has no rule for writes everything it names."""
    if not rows:
        return False
    rw_mod = _defuse._load_sass_rw()
    with _defuse._DEFUSE_SCAN_LOCK:
        saved_learned = getattr(rw_mod, "LEARNED", None)
        if saved_learned is not None:
            rw_mod.LEARNED = {}
        try:
            return any(reg in _defuse._classify_analytic_cached(rw_mod, row).writes for row in rows)
        finally:
            if saved_learned is not None:
                rw_mod.LEARNED = saved_learned


def _retaddr_module():
    from kerneltools.sassedit import sched as _sched_mod
    _sched_mod.stall_on_path(required=True)
    from sass_sched import retaddr
    return retaddr


def _base_program(decoded: list[str], origins: list[str]):
    """The original program as far as it survives: pristine rows at their origin pcs with absolute
    targets, ``(texts, addrs, base_of)``."""
    from rsi_core.sass_text import absolute_targets
    texts, addrs, base_of = [], [], []
    for sass, origin in zip(decoded, origins):
        if origin == "new":
            base_of.append(None)
            continue
        base_of.append(len(texts))
        t = sass.strip().rstrip(";").strip()
        # a RET.REL's base is a displacement in our spelling too (nvdisasm prints it as the function's
        # label)
        mr = _RET_REL_BASE_RE.match(t)
        if mr is not None:
            try:
                t = mr.group(1) + hex(int(origin, 0) + int(mr.group(2), 0))
            except ValueError:
                pass
        texts.append(t)
        addrs.append(int(origin, 0))
    return absolute_targets(texts, addrs), addrs, base_of


_RET_REL_BASE_RE = re.compile(r"^(.*\bRET\.REL(?:\.\w+)*\s+R\d+\s+)(-?0x[0-9a-fA-F]+|-?\d+)\s*$")


def _jump_table_landings(jump_tables, addrs, texts):
    """The scheduler CFG reads a BRX's landings only inside sass_sched.cfg.jump_table_landings under
    these exact texts; without it a switch beside a CALL reads as open and the proof refuses."""
    import contextlib
    if not jump_tables:
        return contextlib.nullcontext()
    _edits._retaddr_module()  # puts the stall dir on sys.path
    from sass_sched import cfg
    by_addr = {addrs[b]: tuple(addrs[t] for t in ts) for b, ts in jump_tables.items()}
    return cfg.jump_table_landings(by_addr, list(texts))


#: the rows that may reach a stack slot: a local store or load, and a generic one (shared, global and
#: constant forms name their space)
_LOCAL_OR_GENERIC_MEMORY_RE = re.compile(r"^(?:@\S+\s+)?(?:STL|LDL|ST|LD|ATOM|RED)(?:\.|\s)")


def _proven_return(decoded: list[str], origins: list[str], def_idx: int,
                   call_idx: int, syscalls: set[int] | None = None,
                   indirect: dict[int, tuple[int, ...]] | None = None,
                   shared: dict | None = None,
                   attrs: list[str] | None = None,
                   skips_refused: bool = False,
                   proof_copy_of: dict[int, int] | None = None,
                   restore_rows: frozenset[int] | None = None,
                   copied_syscalls: set[int] | None = None) -> tuple[bool, object]:
    """``(True, registers)`` when pristine row ``def_idx`` provably holds the return address of the CALL
    at ``call_idx`` (sass_sched.retaddr.proven_return_address), else ``(False, why)``: the only licence
    to re-bake an immediate (a heuristic 'unique MOV' re-baked data). Raises ValueError when an
    inserted row reads or writes the address where it is live: no re-bake fixes a broken return.
    ``shared``: proven_return_address's own, kept by a caller that asks about several CALLs of the
    same ``decoded``, ``origins`` and ``indirect``. ``attrs``: the rows' attrs, whose branch anchors name
    where an inserted branch lands (its displacement goes stale when rows move); without them an
    inserted branch where the address is live refuses. ``skips_refused``: the retargeting runs without
    --allow-skips, so it refuses every branch, return and return point it reads but cannot re-aim, and
    each of those lands where this proof reads it. Only then may inserted reconvergence rows pass, by
    one of two exceptions: _reconvergence_away_from_address and _copy_reconvergence.
    Under --allow-skips a skipped row keeps its old word, so neither runs and every inserted
    reconvergence row keeps its refusal. A JMP the retargeting cannot
    read it leaves unchanged in either mode, and _reconvergence_away_from_address refuses that itself.
    ``proof_copy_of``: ``{row: input origin it copies}``, the dual copy's map that a recipe insert op's
    ``return_proof_origins`` carries (SASS Trace's copy, which carries no COPYOF); only
    _copy_reconvergence reads it. ``restore_rows``: the rows a recipe insert op's ``restores_return``
    marked. Where the proof fails and such rows right after the CALL write the address back
    (_written_back), the proof is asked once more with its ``restore=``, and holds only when it names
    exactly the registers those rows write (RETADDR.md "An address the edit writes back")."""
    if origins[def_idx] == "new" or origins[call_idx] == "new":
        return False, "an inserted row"
    texts, addrs, base_of = _base_program(decoded, origins)
    row_at = {a: k for k, a in enumerate(addrs)}
    jump_tables = {row_at[b]: tuple(row_at[t] for t in ts)
                   for b, ts in (indirect or {}).items()
                   if b in row_at and ts and all(t in row_at for t in ts)}
    # the only CALLs granted the system-call ABI: an unknown external callee may read R20 as data
    sys_rows = {base_of[i] for i, o in enumerate(origins)
                if o != "new" and int(o, 0) in (syscalls or ())}
    live: set[int] = set()
    # the registers that may hold the address on entry to each live row: a callee may fill a register
    # with it only later (its out register, copied to right before the RET)
    holders: dict[int, frozenset] = {}
    must_holders: dict[int, frozenset] = {}
    def proof(**more):
        return _edits._retaddr_module().proven_return_address(
            texts, addrs, base_of[def_idx], base_of[call_idx], live_rows=live,
            syscalls=sys_rows, shared=shared, holders=holders, must_holders=must_holders,
            **({"indirect_targets": jump_tables} if jump_tables else {}), **more)

    try:
        with _jump_table_landings(jump_tables, addrs, texts):
            ok, got = proof()
            wrote_back = False
            # only a retargeting that refuses what it cannot re-aim keeps every branch off the inserted rows
            back = _edits._written_back(decoded, origins, attrs, def_idx, call_idx, restore_rows, syscalls) \
                if not ok and skips_refused and attrs is not None else set()
            if back:
                # a failed proof filled none of live, holders and must_holders
                restore: dict = {}
                again = proof(restore=restore)
                if again[0] and set(restore["registers"]) == back:
                    ok, got, wrote_back = again[0], again[1], True
    except Exception as exc:                            # noqa: BLE001
        return False, f"the return-address proof is unavailable ({exc})"
    if not ok:
        return False, got
    regs = set(got)
    rw_mod = _defuse._load_sass_rw()
    n = len(decoded)

    def first_original(k):
        """The original row at or after edited row ``k``: where a row inserted at ``k`` runs into."""
        return next((base_of[j] for j in range(k, n) if base_of[j] is not None), None)

    def exits(k, own_rows=False):
        """Does a lane that lands on edited row ``k`` end there, at an original, unguarded EXIT? With
        ``own_rows`` it asks instead for a block of the edit's that leads nowhere else. It runs inserted rows only until
        an unguarded EXIT of either kind, and no branch of the block lands outside it, from the block's
        first inserted row to that EXIT (a branch to the row below the EXIT would be a way out)."""
        if k is None:
            return False
        if not own_rows:
            return base_of[k] is not None and _UNGUARDED_EXIT_RE.match(decoded[k].strip()) is not None
        first = end = k
        while first > 0 and base_of[first - 1] is None:
            first -= 1
        while end < n and base_of[end] is None and not _UNGUARDED_EXIT_RE.match(decoded[end].strip()):
            end += 1
        if end == n or not _UNGUARDED_EXIT_RE.match(decoded[end].strip()):
            return False
        return all(landing[i] is not None and first <= landing[i] <= end
                   for i in range(first, end) if i in landing)

    # where each inserted branch lands, by its anchor (None: unprovable)
    landing = {i: t for i, _s, t in _edits._region_branch_targets(decoded, origins, attrs)
               if origins[i] == "new"} if attrs is not None else {}
    away = _edits._reconvergence_away_from_address(decoded, origins, landing, first_original, live,
                                                   syscalls=syscalls, attrs=attrs) if skips_refused else set()
    copy = _edits._copy_reconvergence(decoded, origins, attrs, _ret_rel_registers(decoded), proof_copy_of,
                                      proof_rows=(def_idx, call_idx), syscalls=syscalls, jump_tables=indirect) \
        if skips_refused and live and attrs is not None else None
    if copy is not None:
        # a dual copy's own BSSY and BSYNC rows, collectives and branches to themselves, which only warps that never
        # run an original row reach
        freed, loops = copy
        away |= freed
        landing.update({r: r for r in loops})

    for i, (sass, origin) in enumerate(zip(decoded, origins)):
        if origin != "new":
            continue
        # an inserted row runs on the way into the next original row, so the address is live there
        # exactly when it is live on entry to that row (right after the CALL it is dead)
        nxt = first_original(i + 1)
        why = _inserted_transfer_breaks_return(sass, nxt, landing.get(i), first_original, live, holders,
                                               must_holders, regs, reconverges_away=i in away,
                                               exits=exits if wrote_back else None)
        if why is not None:
            fix = ("Leave reconvergence rows out of an edit that moves a CALL's return, or keep its rows in "
                   "place" if why.startswith("re-aims") else
                   "Branch only between rows that hold the address in the same places, or place the row where "
                   "the address is dead (before its defining row, or after the CALL)")
            raise ValueError(
                f"inserted row {sass.strip()!r} at pc 0x{i * 16:x} {why}, while the return address of the "
                f"CALL at origin={origins[call_idx]} (baked by {decoded[def_idx].strip()!r}) is live in this "
                f"function: the edit could break that CALL's return. {fix}")
        if nxt not in live:
            continue  # runs where the value is dead
        c = _defuse._classify_analytic_cached(rw_mod, sass.strip().rstrip(";").strip())
        touched = {str(r).split(".", 1)[0] for r in (c.reads or ())} | \
            {str(r).split(".", 1)[0] for r in (c.writes or ())}
        held = set(holders.get(nxt, regs))
        slots = sorted(h for h in held if h.startswith("L"))
        moves_frame = "R1" in {str(r).split(".", 1)[0] for r in (c.writes or ())}
        if slots and (_LOCAL_OR_GENERIC_MEMORY_RE.match(sass.strip()) or moves_frame or c.ruleless
                      or re.match(r"^(?:@\S+\s+)?CALL", sass.strip())):
            # the address sits in a stack slot there (a register-starved call site spills it): a local or
            # generic store may overwrite it, a load reads it as data, and a move of R1 aims the reload
            # elsewhere
            raise ValueError(
                f"inserted row {sass.strip()!r} at pc 0x{i * 16:x} reaches local memory while the return "
                f"address of the CALL at origin={origins[call_idx]} (baked by {decoded[def_idx].strip()!r}) "
                f"sits in the stack slot {', '.join('[R1+%s]' % h[1:] for h in slots)}: the edit could break "
                "that CALL's return. Place the row where the address is dead (before its defining row, or "
                "after the CALL), or keep it off local memory")
        if touched & held or c.ruleless:
            # the address is the CALL's return address: a broken return, refused outright (an inserted
            # `MOV R6, RZ` sent the RET to pc 0)
            raise ValueError(
                f"inserted row {sass.strip()!r} at pc 0x{i * 16:x} "
                f"{'may touch' if c.ruleless else 'touches'} "
                f"{sorted(touched & held) or sorted(held)}, which holds the return address "
                f"of the CALL at origin={origins[call_idx]} (baked by "
                f"{decoded[def_idx].strip()!r}) where it is live: the edit would break "
                f"that CALL's return. Use another register, or place the row where the "
                f"address is dead (before its defining row, or after the CALL)")
    if copy is not None and copied_syscalls is not None:
        # Rule 3 proved each copied system call, including the LEPC it
        # returns through, against this original call and its defining row.
        copied_syscalls.add(int(origins[call_idx], 0))
    return True, regs


#: the one row that writes a return address back: an unguarded `MOV Rn, <pc>`
_WRITE_BACK_RE = re.compile(r"^MOV\s+(?P<reg>R\d+),\s*(?P<imm>0x[0-9a-fA-F]+)\s*;?$")


def _written_back(decoded: list[str], origins: list[str], attrs: list[str], def_idx: int, call_idx: int,
                  restore_rows: frozenset[int] | None, syscalls: set[int] | None = None) -> set[str]:
    """The registers that the edit's own rows right after the CALL at ``call_idx`` write its return address
    back into: the rows from the one after the CALL on that ``restore_rows`` holds (a recipe insert op's
    ``restores_return``), each an inserted, unguarded `MOV Rn, <imm>` with the immediate that the defining
    row ``def_idx`` bakes, one per register. Empty when the row after the CALL is not such a row, when any
    marked row of that run is anything else, and when an inserted branch is anchored on one of them. The
    CALL returns to the first of them (the retargeting re-bakes the address to the row after the CALL), and
    an unguarded CALL never falls through. Empty too when an original row may land on any row
    (_an_original_row_lands_anywhere: a `JMP P0, 0x50` keeps its old pc, which may now be one of these rows;
    the reported case; ``syscalls`` are the origins EIATTR_SYSCALL_OFFSETS lists). A retargeting
    that refuses what it cannot re-aim lands every other
    original branch on an original row and every inserted one on its anchor, which is an original row or
    the inserted row its ``BRTGT=@`` names. So only lanes that returned run them."""
    baked = _common.BAKED_RET_RE.match(decoded[def_idx])
    regs: set[str] = set()
    i = call_idx + 1
    while baked is not None and i < len(decoded) and i in (restore_rows or ()):
        m = _WRITE_BACK_RE.match(decoded[i].strip())
        if (origins[i] != "new" or m is None or m.group("reg") in regs
                or int(m.group("imm"), 0) != int(baked.group("imm"), 0)):
            return set()
        regs.add(m.group("reg"))
        i += 1
    if regs and _an_original_row_lands_anywhere(
            decoded, origins, _edits._returning_system_calls(decoded, origins, attrs, set(syscalls or ()))):
        return set()
    for k, origin in enumerate(origins if regs else ()):
        rel = _attrs._attrs_branch_anchor_rel(attrs[k]) if origin == "new" and k < len(attrs) else None
        if rel is not None and call_idx < k + rel[0] < i:
            return set()
    return regs


#: an inserted row that leaves the straight line: a branch, a jump, a call, a return, a reconvergence
_TRANSFER_ROOTS = frozenset({"BRA", "JMP", "BRX", "JMX", "CALL", "RET", "BREAK", "JMXU", "BRXU", "BSYNC",
                             "ENDCOLLECTIVE"})


def _places(hs) -> str:
    return ", ".join("[R1+%s]" % h[1:] if h.startswith("L") else h for h in sorted(hs)) or "nothing"


#: a convergence barrier named as an operand, B0 to B15 (as bind's _BARRIER_TOKEN reads one)
_BARRIER_OPERAND_RE = re.compile(r"(?<![\w.$])B(\d{1,2})\b")
#: the only reconvergence rows the allow-list frees, as bind writes them: an unguarded `BSSY Bk, target` with
#: no predicate operand, and an unguarded `BSYNC Bk` (either may carry modifiers, as `BSSY.RECONVERGENT`)
_PLAIN_RECONVERGENCE_RE = re.compile(
    r"^(?:(?P<bssy>BSSY)(?:\.[A-Z0-9_]+)*\s+B\d{1,2}\s*,\s*[^,;\s]+|BSYNC(?:\.[A-Z0-9_]+)*\s+B\d{1,2})\s*;?$")
#: the barriers a pair may take beside an admitted system call: B6 to B11, the ones ptxas itself keeps
#: across a system call (637,018 of 637,095 in the reported case's census). The B registers are warp
#: state, and ptxas gives a callee it compiles the barriers its callers do not hold across the CALL, so a
#: system routine may well run its own BSSY on B0 to B5 and re-aim the BSYNC a pair's lanes wait at. bind takes
#: these there too (inline_sass/bind.py, _reconverge)
_SYSTEM_CALL_BARRIERS = range(6, 12)
#: the rarer call, return and jump forms, whose landing no text names (sass_sched/cfg.py's _OPAQUE_ROOTS)
_OPAQUE_TRANSFER_RE = re.compile(r"^(?:@\S+\s+)?(?:CALLU|CALLA|JCAL|LONGJMP|RETU|PRET|RTT)\b")
_UNGUARDED_EXIT_RE = re.compile(r"^EXIT\s*;?$")
#: a mnemonic's root as every decoder of the repo spells one, the row's closing `;` aside: `__HIR0X1E0`,
#: `<no-variant>` and `<undecoded>` are the spellings of a word that none of them reads
_MNEMONIC_ROOT_RE = re.compile(r"[A-Z][A-Z0-9_]*$")       # UCGABAR_WAIT is one
#: a row that may go to a row no anchor names: an indirect jump, an absolute JMP, a CALL that is not
#: PC-relative, a return through a register, or one of the opaque forms
_UNANCHORED_TRANSFER_RE = re.compile(
    r"^(?:@\S+\s+)?(?:BRXU?|JMXU?|JMP|CALL|RET|CALLU|CALLA|JCAL|LONGJMP|RETU|PRET|RTT)\b")
#: the original CALL the allow-list reads as landing on a row it can name: a CALL.REL to an immediate, with at
#: most predicate operands before it. A system call _returning_system_calls admits is the one other;
#: any other (`CALL.REL.NOINC R4 0x0`, `CALL.REL.NOINC P0, R4 0x0`, a `CALL.ABS.NOINC R4` at an origin
#: EIATTR_SYSCALL_OFFSETS leaves out, a guarded one, or one whose LEPC or routine is not its own) may land on
#: any row
_IMMEDIATE_CALL_RE = re.compile(
    r"^(?:@\S+\s+)?CALL\.REL(?:\.[A-Z0-9]+)*\s+(?:!?U?P(?:\d+|T)\s*,\s*)*(?:-?0x[0-9a-fA-F]+|-?\d+)\s*;?$")
#: any JMP. The retargeting re-aims only one that `_common.JMP_ABS_RE` reads (an absolute target with no operand
#: or modifier before it) and that aims at an original row; it leaves any other (`JMP P0, 0x30`, `JMP.U 0x30`)
#: at its old pc, which may now be any row
_JMP_RE = re.compile(r"^(?:@\S+\s+)?JMP\b")


def _returning_system_calls(decoded, origins, attrs, listed: set[int]) -> set[int]:
    """The original rows of an edited function that are system calls returning to the row right after them
   : those the reported case's rule 4 admits (_body_system_call), each with its own original LEPC naming the row
    after it and calling the routine its own straight run computes, so no row of ours aims it elsewhere. A lane
    lands, by the retargeting's reading, on each PC-relative row's target and each original JMP's; while an
    original indirect jump (BRX, BRXU, JMX, JMXU) may run, no straight run is known, and none qualifies. The
    routine's own rows lie outside the function. The lanes that run it are outside the pair's mask, but the B
    registers are warp state, so the caller frees a pair beside such a call only on one of
    _SYSTEM_CALL_BARRIERS, which ptxas itself keeps across system calls (RETADDR.md)."""
    from rsi_core.sass_text import never_runs
    texts = [re.sub(r"\.reuse\b", "", s.split("//", 1)[0]).strip().rstrip(";").strip() for s in decoded]
    original = [i for i, o in enumerate(origins) if o != "new"]
    if not listed or not original or any(
            _root(texts[i]) in {"BRX", "BRXU", "JMX", "JMXU"} and not never_runs(texts[i]) for i in original):
        return set()
    row_of = {_project._parse_map_uint(origins[i], 32): i for i in original}
    landed = {t for _i, _s, t in _edits._region_branch_targets(decoded, origins, attrs) if t is not None}
    for i in original:
        jmp = _common.JMP_ABS_RE.match(texts[i])
        try:
            if jmp is not None and int(jmp.group("target"), 0) in row_of:
                landed.add(row_of[int(jmp.group("target"), 0)])
        except ValueError:
            return set()
    rw_mod = _defuse._load_sass_rw()

    def registers(text: str) -> tuple[set[str], set[str]] | None:
        return _operand_registers(rw_mod, text)

    return {i for i in original if _body_system_call(texts, origins, landed, registers, listed, original[0], i)}


def _lands_anywhere(text: str, pc: int | None, origin_pcs: set[int]) -> bool:
    """Whether the original row at ``pc`` may land on any row, an inserted one too: a CALL that is not a
    CALL.REL to an immediate (the caller passes over the system calls it admits), an opaque
    transfer, a JMP that the retargeting cannot read and so leaves unchanged, naming its old
    target pc, or a JMP or PC-relative row aimed at no original row. The retargeting refuses that
    last itself, and the callers ask only where it refuses rather than skips, so this check
    repeats that refusal."""
    if (_common.CALL_RE.match(text) and not _IMMEDIATE_CALL_RE.match(text)) or _OPAQUE_TRANSFER_RE.match(text):
        return True
    absolute, relative = _common.JMP_ABS_RE.match(text), _common.PCREL_RE.match(text)
    try:
        if _JMP_RE.match(text):
            return absolute is None or int(absolute.group("target"), 0) not in origin_pcs
        return relative is not None and (pc is None or pc + int(relative.group("target"), 0) not in origin_pcs)
    except ValueError:
        return True


def _an_original_row_lands_anywhere(decoded, origins, system_calls: set[int]) -> bool:
    """Whether some original row that may run, other than the admitted ``system_calls``
    (_returning_system_calls), may land on any row (_lands_anywhere)."""
    from rsi_core.sass_text import never_runs
    origin_pcs = {_project._parse_map_uint(o, 32) for o in origins if o != "new"}
    return any(o != "new" and i not in system_calls and not never_runs(decoded[i].strip())
               and _lands_anywhere(decoded[i].strip(), _project._parse_map_uint(o, 32), origin_pcs)
               for i, o in enumerate(origins))


def _reconvergence_away_from_address(decoded, origins, landing, first_original, live,
                                     syscalls=None, attrs=None) -> set[int]:
    """The inserted BSSY and BSYNC rows that provably neither run nor resume where this CALL's return
    address is live, by the liveness the inserted-branch check uses; every other reconvergence
    row keeps its refusal. A barrier's rows qualify together, and only when all of these hold.
    Every row of the function that names the barrier is an inserted, unguarded `BSSY Bk, target` or
    `BSYNC Bk` (so no original row, and no row the proof followed, resumes through it or re-aims it, and
    every lane that reaches one runs it). They are one BSSY and one BSYNC: lanes that split before two
    blocks of one barrier may run both at once, and one block's BSSY then re-aims the BSYNC the other's
    lanes wait at (barrier_flow's warp_rearm), and lanes a first BSYNC
    released may wait again at a second. The BSSY opens a block that the
    BSYNC closes, with only inserted rows and no CALL between them, and its anchored target lies after the
    BSYNC and runs into the same original row as the BSYNC. No inserted row that may run, outside the
    block, can go into it past its BSSY, by its anchored landing or by a landing no anchor proves. Every
    original CALL that may run is a CALL.REL to an immediate or a system call that returns to the row right
    after it (one at an origin ``syscalls``, EIATTR_SYSCALL_OFFSETS' list, names, that
    _returning_system_calls reads with ``attrs``; beside one that may run, only a pair on one of
    _SYSTEM_CALL_BARRIERS qualifies), no original row that may run is an opaque transfer (CALLU,
    RTT and the like), and every original JMP or PC-relative row that may run is one the retargeting reads
    and aims at an original row, since any other may land on any row.
    The caller asks only of a retargeting that refuses what it reads but cannot re-aim
    (_proven_return's ``skips_refused``); so an original branch or CALL lands only on a row that carries an
    original origin (such a system call calls the routine its own straight run computes, which runs no row
    of the function and returns through the address its own LEPC formed; the retargeting re-aims that LEPC at
    the row after the CALL, or refuses, or with 64 or more rows between them re-aims it unproven at the
    original row it named: the reported case), a CALL returns to the row right after it, which lies past the BSSY only
    when the CALL does and the block holds none, or, so unpaired, to that original row, which the block,
    holding only inserted rows, never holds, and an original row falls into the block only at its BSSY. So a
    lane reaches the BSYNC only through the BSSY that armed it. Every
    PC-relative row inside the block that may run lands, by its anchor, on a row after the BSSY up to
    the BSYNC, and no row there that may run is a transfer whose landing no anchor proves, so a lane
    leaves the block only through the BSYNC or by ending, and no lane
    re-arms the BSSY while others wait at the BSYNC. Both rows, and so the resume
    point, run into an original row where the address is dead, read in the rows' order by
    ``first_original``. bind's own pair around a block that may split the warp, on a barrier no
    other row of the function names, placed away from the CALL's live rows, is the case it accepts when
    no other pair bind writes in the function takes the same barrier and the function's original rows
    meet the conditions above (RETADDR.md lists them for bind too): bind keeps a block's branches to
    labels of the same block, and a transfer its list leaves out (BRXU, JMXU, CALLU, CALLA, RETU) has a
    landing no anchor proves, so a block that holds one that may run frees nothing."""
    from rsi_core.sass_text import never_runs
    system_calls = _edits._returning_system_calls(decoded, origins, attrs, set(syscalls or ())) \
        if attrs is not None else set()
    beside_system_call = bool(system_calls)        # an admitted system call is unguarded, so it may run

    if _an_original_row_lands_anywhere(decoded, origins, system_calls):
        return set()
    rows_of: dict[str, list[int]] = {}
    for i, sass in enumerate(decoded):
        for b in set(_BARRIER_OPERAND_RE.findall(sass.split("//", 1)[0])):
            rows_of.setdefault(b, []).append(i)
    # the inserted rows that may run (a row that never runs goes nowhere),
    # and of them those that may land anywhere: a PC-relative row whose landing no anchor proves, or a
    # transfer that has no PC-relative landing at all
    may_run = [i for i, o in enumerate(origins) if o == "new" and not never_runs(decoded[i].strip())]
    unanchored = {i for i in may_run
                  if (landing[i] is None if i in landing else _UNANCHORED_TRANSFER_RE.match(decoded[i].strip()))}

    def blocks(bssys, bsyncs):
        """``{BSSY row: its last BSYNC row}`` when each BSYNC closes the block that the nearest BSSY before
        it opens, with only inserted rows and no CALL between them, and that BSSY's target forward of the
        BSYNC and running into the same original row, so the only resume point is where the rows
        themselves run; else None. (Each refuses a case: a BSYNC that no BSSY armed, a BSSY aimed
        at another CALL's callee, a CALL inside a block whose callee runs
        another block of the barrier, and a target behind the BSYNC that loops back to it.)"""
        last: dict[int, int] = {}
        for e in bsyncs:
            s = max((i for i in bssys if i < e), default=None)
            if s is None or any(origins[j] != "new" or _common.CALL_RE.match(decoded[j])
                                for j in range(s + 1, e)) \
                    or landing[s] <= e or first_original(landing[s]) != first_original(e + 1):
                return None
            last[s] = e
        return last

    def entered(s, e):
        """Whether an inserted row outside the block from BSSY row ``s`` to BSYNC row ``e`` may go into
        it past the BSSY."""
        return any(not s <= i < e and (i in unanchored or (landing.get(i) is not None and s < landing[i] <= e))
                   for i in may_run)

    def leaves(s, e):
        """Whether a row inside the block from BSSY row ``s`` to BSYNC row ``e`` may go out of it before the
        BSYNC: with a landing no anchor proves, or one anchored outside the rows after the BSSY up to the
        BSYNC (back to its own BSSY too, which re-arms the barrier while lanes wait at the
        BSYNC)."""
        return any(s < i < e and (i in unanchored or (landing.get(i) is not None and not s < landing[i] <= e))
                   for i in may_run)

    away: set[int] = set()
    for barrier, rows in rows_of.items():
        if beside_system_call and int(barrier) not in _SYSTEM_CALL_BARRIERS:
            continue                    # a system routine may run its own BSSY on it (_SYSTEM_CALL_BARRIERS)
        shapes = {i: _PLAIN_RECONVERGENCE_RE.match(decoded[i].split("//", 1)[0].strip()) for i in rows}
        if any(origins[i] != "new" or shapes[i] is None for i in rows):
            continue
        bssys = [i for i in rows if shapes[i].group("bssy")]
        # one BSSY and one BSYNC: lanes that split before two blocks of one barrier may run both at once, and
        # one block's BSSY then re-aims the BSYNC the other's lanes wait at,
        # and lanes a first BSYNC released may wait again at a second
        if len(bssys) != 1 or len(rows) != 2 or landing.get(bssys[0]) is None:
            continue
        last = blocks(bssys, [i for i in rows if i not in bssys])
        if last is None or set(last) != set(bssys) \
                or any(entered(s, e) or leaves(s, e) for s, e in last.items()):
            continue
        # where each of the rows runs, and so where each BSYNC resumes: original rows, all dead
        if any(first_original(i + 1) is None or first_original(i + 1) in live for i in rows):
            continue
        away.update(rows)
    return away

def _inserted_transfer_breaks_return(sass, nxt, target, first_original, live, holders, must_holders, regs,
                                     reconverges_away=False, exits=None):
    """Why the inserted row ``sass`` (running into original row ``nxt``, its branch landing on edited row
    ``target``, None when unprovable) may send a path past the rows the return-address proof followed, or
    None. The proof ran over the original rows, so a new edge from ``a`` (``nxt``) to ``b`` (the original
    row ``target`` runs into) keeps it when it lands where the address is dead, or when the address is
    live at ``a`` too, every place that holds it on every path into ``b`` holds it on every path into
    ``a`` (the RET is proven by those), and every place that may hold it at ``a`` may at ``b`` (so no new
    place carries it on). A branch whose landing this cannot prove, a return, an indirect jump, a call or
    a reconvergence, where the address is live, refuses. ``reconverges_away``: a BSSY or BSYNC that
    _reconvergence_away_from_address proved runs and resumes only where the address is dead, or
    one of a dual copy that _copy_reconvergence proved only warps that run no original row reach.
    ``exits``: given when the proof holds only because the edit writes the address back, a test
    for an edited row where a lane ends: an original, unguarded EXIT, or (second argument) a block of the
    edit's that only ends at one. The rows below the write-back then read the
    address as data, and that proof holds only while no transfer of the function goes through data, which
    it showed over the original edges. So the edit may add no edge between original rows, but one among
    the rows that hold the address, which the checks above keep true to the proof: a lane that
    left the rows that hold the re-baked value could carry it to a reader, and a lane that entered
    another callee could return through an address written back. A branch may then only land among the
    inserted rows it sits in or on the row they run into, stay among the rows that hold the address (as
    above), or land on an EXIT. From a row where the address is not held it may also land on inserted rows
    that run into nothing but an EXIT and that no branch leaves (ktime's exit block): the lane holds no
    re-baked value and runs no
    original row again but that EXIT. No reconvergence row, no other transfer and no row that no decoder
    reads may be inserted."""
    t = sass.strip()
    t = t.split(None, 1)[1] if t.startswith("@") and " " in t else t
    # the engine closes every row with `;`, and a row without operands carries it on its mnemonic (`ENDCOLLECTIVE;`)
    root = t.split(None, 1)[0].split(".", 1)[0].split(";", 1)[0] if t else ""
    from rsi_core.sass_text import never_runs
    collective = root == "WARPSYNC" and ".COLLECTIVE" in t.split(None, 1)[0]
    # a BSSY, a BMOV into a barrier register, or a BMOV.CLEAR of one re-aims where a later BSYNC resumes,
    # wherever it sits; a BMOV that only saves a barrier into a register (`BMOV.32 R4, B0`) does not
    op, _, operands = t.partition(" ")
    rearms = root == "BSSY" or (root == "BMOV" and (re.match(r"\s*B\d+\b", operands) is not None
                                                    or ".CLEAR" in op))
    if exits and _OPAQUE_TRANSFER_RE.match(sass.strip()) and not never_runs(sass.strip()):
        return "leaves the straight line (a return, an indirect jump or a call)"    # RTT, CALLU and the like
    if exits and not _MNEMONIC_ROOT_RE.match(root) and not never_runs(sass.strip()):
        return "is a row no decoder reads, so it could be a transfer"       # as sass_sched's CFG takes it
    if (root not in _TRANSFER_ROOTS and not collective and not rearms) or never_runs(sass.strip()):
        return None
    if rearms or root in ("BSYNC", "ENDCOLLECTIVE") or collective:
        # its resume point is another row's (a BSSY's target, a collective's label), which this does not
        # follow: refused while any return address is being proven, unless its barrier is one that only
        # rows running and resuming where the address is dead name
        return "re-aims or takes a reconvergence" if live and (exits or not reconverges_away) else None
    if root in ("BRA", "JMP"):
        if target is None:
            # it may land on any row, so on one where the address is live
            return "branches to a row whose landing cannot be proven" if live else None
        b = first_original(target)
        if b not in live:
            if exits and b != nxt and not exits(target) and not (nxt not in live and exits(target, True)):
                return ("leaves the rows it was inserted among, in a function where the edit writes a "
                        "return address back")
            return None                         # it lands where the address is dead
        if nxt not in live:
            return "branches from where the address is dead to where it is live"
        lost = set(must_holders.get(b, regs)) - set(must_holders.get(nxt, regs))
        if lost:
            return (f"branches to where {_places(lost)} must hold the address on every path from where "
                    f"only {_places(must_holders.get(nxt, regs))} does")
        new = set(holders.get(nxt, regs)) - set(holders.get(b, regs))
        if new:
            return f"branches to where {_places(new)} may not hold the address from where it may"
        return None
    if nxt in live or exits:
        return "leaves the straight line (a return, an indirect jump or a call)"
    return None


def _find_baked_return_row(
    decoded: list[str], origins: list[str], call_idx: int, ret_old: int,
    ret_regs: set[str] | None = None, syscalls: set[int] | None = None,
    indirect: dict[int, tuple[int, ...]] | None = None, shared: dict | None = None,
    attrs: list[str] | None = None, skips_refused: bool = False,
    proof_copy_of: dict[int, int] | None = None, restore_rows: frozenset[int] | None = None,
) -> tuple[int | None, list[str]]:
    """``(row, why)``: the one pristine row above the CALL that bakes ``ret_old`` and is proven its
    return address, or None with why each candidate failed. No fallback: a row that only looks like the
    old pc is a constant. ``skips_refused``, ``proof_copy_of`` and ``restore_rows``: _proven_return's."""
    lo = max(0, call_idx - _common.BAKED_RET_SCAN_ROWS)
    proven: list[int] = []
    why_not: list[str] = []
    for j in range(call_idx - 1, lo - 1, -1):
        m = _common.BAKED_RET_RE.match(decoded[j])
        if m is None or origins[j] == "new":
            continue
        if int(m.group("imm"), 0) != ret_old:
            continue
        ok, why = _edits._proven_return(decoded, origins, j, call_idx, syscalls=syscalls, indirect=indirect,
                                        shared=shared, attrs=attrs, skips_refused=skips_refused,
                                        proof_copy_of=proof_copy_of, restore_rows=restore_rows)
        if ok:
            proven.append(j)
        else:
            why_not.append(f"{decoded[j].strip()!r}: {why}")
    return (proven[0] if len(proven) == 1 else None), why_not


def _find_inserted_baked_return_row(
    decoded: list[str], origins: list[str], call_idx: int, ret_regs: set[str],
) -> int | None:
    """The inserted row above the inserted CALL that already bakes its final return pc into a register
    nothing writes before the CALL, or None. No scan window: the author places the row."""
    ret_new = (call_idx + 1) * 16
    call_guard = _guard_of(decoded[call_idx])
    others: list[tuple[int, bool]] = []
    for j in range(call_idx - 1, -1, -1):
        m = _common.BAKED_RET_RE.match(decoded[j])
        if m is None or origins[j] != "new" or int(m.group("imm"), 0) != ret_new:
            continue
        clobbered = _rows_write(decoded[j + 1:call_idx], m.group("reg"))
        # a guarded bake counts only when the CALL has the same guard and no row between names the
        # predicate (`@P0 MOV R6, <pc>` then `@!P0 CALL` returned through a stale R6)
        guard = _guard_of(decoded[j])
        if guard is not None:
            pred = re.compile(rf"(?<![A-Z0-9_@!]){re.escape(guard.lstrip('@!'))}(?![0-9])")
            if guard != call_guard or any(
                    pred.search(decoded[k]) or decoded[k].strip().startswith("R2P")
                    for k in range(j + 1, call_idx)):
                clobbered = True
        if m.group("reg") in ret_regs and not clobbered:
            return j
        others.append((j, clobbered))
    if len(others) == 1 and not others[0][1]:
        return others[0][0]
    return None


def _lepc_return_row(decoded: list[str], origins: list[str], call_idx: int,
                     ret_old: int, syscalls: set[int] | None = None,
                     indirect: dict[int, tuple[int, ...]] | None = None,
                     attrs: list[str] | None = None, proof_copy_of: dict[int, int] | None = None,
                     copied_syscalls: set[int] | None = None) -> int | None:
    """The pristine ``LEPC R20`` that forms the return address of the ``CALL.ABS.NOINC`` at ``call_idx``
    (a system routine: vprintf, __assertfail), in ptxas's form, or None; _retarget_lepc re-aims it."""
    lo = max(0, call_idx - _common.BAKED_RET_SCAN_ROWS)
    for j in range(call_idx - 1, lo - 1, -1):
        m = _common.LEPC_RE.match(decoded[j].strip())
        if m is None:
            continue
        if origins[j] == "new":
            return None
        try:
            target = int(origins[j], 0) + int(m.group("target"), 0)
        except ValueError:
            return None
        if target != ret_old:
            return None
        try:
            if _edits._syscall_return_call(decoded, origins, j, m, target,
                                           syscalls=syscalls, indirect=indirect, attrs=attrs,
                                           skips_refused=bool(proof_copy_of), proof_copy_of=proof_copy_of,
                                           copied_syscalls=copied_syscalls) != call_idx:
                return None
        except ValueError:
            return None  # unproven: the CALL loop refuses
        return j
    return None


def _guard_of(sass: str) -> str | None:
    """A row's guard as written; None when unguarded (``@PT`` is no guard)."""
    head = sass.strip().split(None, 1)
    if not head or not head[0].startswith("@") or head[0] in ("@PT", "@UPT"):
        return None
    return head[0]


def _pristine_ret_rel_base(words: list[int], origins: list[str], decoded: list[str]) -> int | None:
    """The absolute target every pristine RET.REL returns relative to (ptxas's return pcs are
    function-relative), read before this pass re-encodes; None when absent, unparsable or disagreeing."""
    bases: set[int] = set()
    for word, origin, sass in zip(words, origins, decoded):
        if origin == "new" or not _common.RET_REL_RE.match(sass.strip()):
            continue
        try:
            t = _jsonl._ret_rel_target_from_word(word, int(origin, 0))
        except SystemExit:
            return None
        if t is None:
            return None
        bases.add(t)
    return next(iter(bases)) if len(bases) == 1 else None


def _rebake_return_word(word: int, pc: int, sass: str, new_ret: int) -> int:
    m = _common.BAKED_RET_RE.match(sass)
    if m is None:
        raise ValueError(f"not a baked return-address row: {sass!r}")
    new_sass = f"{m.group('head')}0x{new_ret:x}{m.group('tail')}"
    new_word = _asm._assemble_sass_word_quiet(new_sass, control=_asm._control_from_word(word))
    decoded = _jsonl._nvdisasm_word_at_pc(new_word, pc)
    m2 = _common.BAKED_RET_RE.match(decoded)
    if m2 is None or int(m2.group("imm"), 0) != new_ret or m2.group("reg") != m.group("reg"):
        raise ValueError(
            f"baked return address validation failed after re-encode: wanted "
            f"{m.group('reg')} = 0x{new_ret:x}, got {decoded!r}"
        )
    return new_word

# imported last: import cycles are harmless
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import attrs as _attrs  # noqa: E402
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import defuse as _defuse  # noqa: E402
from kerneltools.sassedit import edits as _edits  # noqa: E402
from kerneltools.sassedit import jsonl as _jsonl  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit.edits_copy_reconv import (  # noqa: E402
    _body_system_call,
    _operand_registers,
    _root,
)
