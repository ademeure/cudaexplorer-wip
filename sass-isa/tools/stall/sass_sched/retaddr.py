"""Is this immediate a return address? The proof both re-bakers trust.

Re-baking a constant that only looks like the old return pc corrupts data,
so KernelBox's retargeter and ktime's identity gate both ask
``proven_return_address``, and anything it cannot prove refuses. The three
phases (straight run, callee returns, dead after return) are in RETADDR.md.
"""
from __future__ import annotations

#: the most rows one walk may visit (a function far larger refuses)
WALK_CAP = 200_000

import re

from rsi_core.sass_text import definite_writes

#: the only spellings that bake a return pc: `MOV Rn, imm`,
#: `IMAD.MOV.U32 Rn, RZ, RZ, imm` (and ptxas's system-call LEPC)
_DEF_REL_RE = re.compile(r"^(?:MOV|IMAD\.MOV\.U32)\s+(R\d+),\s*(?:RZ,\s*RZ,\s*)?"
                         r"(0x[0-9a-fA-F]+|\d+)\s*$")
_DEF_ABS_RE = re.compile(r"^LEPC\s+R20,\s*(0x[0-9a-fA-F]+|\d+)\s*$")
#: a system call: `CALL.ABS.NOINC Rn` (the routine's address in a register)
_SYSCALL_RE = re.compile(r"^CALL\.ABS\.NOINC\s+R\d+\s*$")
#: the only copies that carry the address unchanged: `MOV Rd, Rs` (no mask or
#: 0xf) and `IMAD.MOV.U32 Rd, RZ, RZ, Rs`
_COPY_RE = re.compile(r"^(?:MOV\s+(R\d+),\s*(R\d+)(?:,\s*0xf)?"
                      r"|IMAD\.MOV\.U32\s+(R\d+),\s*RZ,\s*RZ,\s*(R\d+))\s*$")
#: a return through a register, base 0 (the function's first pc)
_RET_RE = re.compile(r"^RET\.REL(?:\.NODEC)?\s+(R\d+)\s+(-?0x[0-9a-fA-F]+|-?\d+)\s*$")
_GUARD_RE = re.compile(r"^@\S+\s+")
_UNIFORM_GUARD_RE = re.compile(r"^@!?UP[0-6]$")
#: rows where a diverged warp may switch paths, and the other path may rewrite
#: a uniform predicate: a `@UPn` shield ends at one (when unsure, a row is one)
_SCHED_POINTS = frozenset({"YIELD", "NANOSLEEP", "WARPSYNC", "BSSY", "BSYNC", "BAR",
                           "SYNCS", "ACQBULK", "CALL", "RET", "EXIT", "KILL", "BPT",
                           "BREAK", "ENDCOLLECTIVE"})


def _covers(off, width, slots):
    """Does a store of ``width`` bytes at R1 + ``off`` (None: anywhere) cover every one of ``slots``?"""
    return off is not None and all(off <= int(x[1:], 16) and int(x[1:], 16) + 4 <= off + width
                                   for x in slots)


def _guard(text, guard_of):
    """The row's guard, @PT read as none."""
    g = guard_of(text or "").replace(" ", "")
    return "" if g == "@PT" else g


def _body(text):
    """The row's text, its @-guard and `;` cut."""
    t = (text or "").split(";", 1)[0].strip()
    return _GUARD_RE.sub("", t, count=1).strip()
#: the rows that transfer control (as the classifier reads them)
_CONTROL_ROOTS = frozenset({"BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "EXIT",
                            "RET", "CALL", "KILL", "BREAK", "BSYNC", "BSSY",
                            "WARPSYNC", "ENDCOLLECTIVE", "BPT"})
#: the roots whose PC-relative literal names a row control may land on
_LANDING_ROOTS = frozenset({"BRA", "JMP", "CALL", "BSSY", "WARPSYNC"})


def _syscall_reads():
    """The registers a system routine may read (regflow.syscall's ABI)."""
    from regflow.syscall import ARG_R, RETURN_PAIR, STACK_R
    return {"R%d" % r for r in (STACK_R,) + tuple(ARG_R) + tuple(RETURN_PAIR)}


def _regs(rs):
    return {str(r).split(".", 1)[0] for r in (rs or ())}


def proven_return_address(texts, addrs, def_row, call_row, live_rows=None,
                          syscalls=None, indirect_targets=None, shared=None, holders=None,
                          must_holders=None, restore=None):
    """``(True, registers)`` when the immediate ``def_row`` defines is the
    return address of the CALL at ``call_row`` (RETADDR.md), else
    ``(False, why)``; fails closed. ``live_rows`` receives every row the value
    must reach the RET through (no edit may touch it there). ``holders``
    receives, for each of those rows, the registers that may hold the value on
    entry to it: the defining row's up to the CALL, and in the callee each row's
    own, so an edit may touch any other register there (a callee that copies the
    address into its out register only before the RET). ``must_holders``
    receives, for the same rows, the registers that hold it on every path into
    the row (the must-dataflow the RET is proven by; none on a row that a
    callee which never returns runs), so an edit that adds an edge can be
    checked against it. ``syscalls``: the
    CALL rows EIATTR_SYSCALL_OFFSETS lists (a CALL.ABS outside it refuses).
    ``indirect_targets``: ``{BRX row: (target rows)}``, a jump table's
    compiler-proven landings; any other key or target refuses. ``shared``: a
    dict the caller keeps while it asks about several CALLs of the same
    ``texts``, ``addrs`` and ``indirect_targets`` under the same jump-table and
    trap scopes, so the kernel is classified and walked once, not per CALL; it
    holds what it was built for, and other rows raise ValueError. ``restore``:
    a dict from a caller whose edit writes the address back right after the
    CALL (RETADDR.md "An address the edit writes back"); phase 3 then lets a
    row that is no transfer read it, and ``restore["registers"]`` receives the
    registers that edit must write. None (every caller but that edit's) asks
    the proof as it always was."""
    if shared is not None:
        made_for = _made_for(texts, addrs, indirect_targets)
        if shared.setdefault("for", made_for) != made_for:
            raise ValueError("proven_return_address: shared= was built for other rows, "
                             "addresses or jump-table targets")
    return _prove(texts, addrs, def_row, call_row, live_rows, syscalls,
                  indirect_targets, {} if shared is None else shared, False, holders,
                  must_holders, restore)


def _made_for(texts, addrs, indirect_targets):
    """What a ``shared=`` context holds proofs for: the rows, their addresses and the jump tables."""
    return (tuple(texts), tuple(int(a) for a in addrs),
            tuple(sorted((int(k), tuple(int(t) for t in ts))
                         for k, ts in (indirect_targets or {}).items())))


def _build_context(texts, addrs, indirect_targets, ctx):
    """Fill ``ctx`` with the classification and graph every proof over ``texts`` reads: the
    refined metas and their roots, reads and writes, the validated jump tables (``proven``,
    ``bad``), ``build_cfg``'s graph, ``unknown_transfers`` and the unguarded traps (``traps``).
    None when filled; else why the rows cannot be classified, and ``ctx`` keeps nothing."""
    from analyze_deps import refine_metas
    from barrier_flow import trap_rows
    from sass_sched.cfg import build_cfg, metas_for, unknown_transfers
    n = len(texts)
    try:
        # the refined view: the raw classifier misses UR2UP's mask writes
        metas = refine_metas(texts, metas_for(texts))
        roots = [m[3] for m in metas]
        proven, bad = {}, None
        for k, ts in (indirect_targets or {}).items():
            k, ts = int(k), tuple(int(t) for t in ts)
            if not (0 <= k < n) or roots[k] not in ("BRX", "BRXU", "JMX") \
                    or not ts or any(not 0 <= t < n for t in ts):
                bad = "the jump-table targets name row %d, no BRX with rows to land on" % k
                break
            proven[k] = ts
        cfg = unk = None
        if bad is None:
            # the BSSY pairing follows the proven jump-table landings (the
            # Llama-1B div_u16 CALL); no ``indirect_targets``: the context's
            land = proven or None
            cfg = build_cfg(texts, addrs, metas, landings=land)
            unk = unknown_transfers(texts, addrs, metas, cfg, landings=land)
    except Exception as e:                          # noqa: BLE001
        return "the rows cannot be classified (%s)" % type(e).__name__
    ctx.update(metas=metas, roots=roots, reads=[_regs(m[0]) for m in metas],
               writes=[_regs(m[1]) for m in metas], proven=proven, bad=bad, cfg=cfg, unk=unk,
               traps=frozenset(trap_rows(roots, texts)))
    return None


def _prove(texts, addrs, def_row, call_row, live_rows, syscalls,
           indirect_targets, ctx, nested, holders=None, must_holders=None, restore=None):
    """``proven_return_address`` with a classification/CFG cache ``ctx``;
    ``nested`` stops after phase 2 with ``(True, the callee's rows)``."""
    from rsi_core.sass_text import PCREL_RE, may_skip, never_runs
    from verify_barriers import call_target, guard_of, opcode_tok
    from barrier_flow import local_access, slot_name, slot_overlaps
    import sass_rw
    rw_classify = sass_rw.classify

    n = len(texts)
    if not (0 <= def_row < call_row < n):
        return False, "the defining row is not above the CALL"
    if "cfg" not in ctx:
        failed = _build_context(texts, addrs, indirect_targets, ctx)
        if failed is not None:
            return False, failed
    if ctx["bad"] is not None:
        return False, ctx["bad"]
    roots, reads, writes = ctx["roots"], ctx["reads"], ctx["writes"]
    proven, cfg, unk = ctx["proven"], ctx["cfg"], ctx["unk"]
    if roots[call_row] != "CALL":
        return False, "row %d is no CALL the classifier reads" % call_row
    for k in (def_row, call_row):
        if guard_of(texts[k] or "").replace(" ", "") not in ("", "@PT"):
            return False, "row %d is guarded" % k
    if may_skip(texts[call_row]):
        # a predicate operand (`CALL.REL.NOINC P0, 0x70`): the callee may not
        # run, so phase 3 must not credit its kills
        return False, "the CALL at row %d may not transfer (a predicate operand)" % call_row
    regs = writes[def_row]
    if not regs:
        return False, "the defining row writes no register"
    is_abs = ".ABS" in opcode_tok(texts[call_row])
    if is_abs:
        if _SYSCALL_RE.match(_body(texts[call_row])) is None:
            return False, "a CALL.ABS other than CALL.ABS.NOINC <register>"
        if call_row not in set(syscalls or ()):
            return False, ("a CALL.ABS no EIATTR_SYSCALL_OFFSETS list names: its "
                           "callee is unknown, so the system-call ABI is not proven")
        if _DEF_ABS_RE.match(_body(texts[def_row])) is None or not regs <= {"R20", "R21"}:
            return False, "a system call returns through an LEPC R20 only"
    else:
        md = _DEF_REL_RE.match(_body(texts[def_row]))
        if md is None or regs != {md.group(1)}:
            return False, "the defining row is no `MOV Rn, imm` / `IMAD.MOV.U32 Rn, RZ, RZ, imm`"
    # 1. one straight run: no control row or landing after the defining row,
    # no unnamed transfer, nothing touching the registers in between
    unnamed = set(unk.rows) - set(proven)
    if unnamed:
        return False, "a transfer lands where no row names (row %d)" % min(unnamed)
    landed = {int(addrs[t]) for ts in proven.values() for t in ts}
    for k, t in enumerate(texts):
        mt = PCREL_RE.match(t or "")
        if mt is not None and roots[k] in _LANDING_ROOTS:
            try:
                landed.add(int(mt.group("target"), 0))
            except ValueError:
                return False, "row %d names a target no address reads" % k
    for k in range(def_row + 1, call_row + 1):
        if int(addrs[k]) in landed:
            return False, "a branch lands between the defining row and the CALL (row %d)" % k
    # a register-starved call site spills the address to a stack slot (`STL [R1+off], Rn`), which the
    # callee loads back before its RET: the slot carries it too (as barrier_flow.ReturnProof reads it)
    slots, held = set(), {}
    for k in range(def_row + 1, call_row):
        held[k] = frozenset(regs | slots)
        if roots[k] in _CONTROL_ROOTS or roots[k].startswith(("BRX", "JMX")):
            return False, "a control row (%d) lies between the defining row and the CALL" % k
        acc = None if is_abs else local_access(texts[k])
        if acc is not None:
            kind, off, width, r = acc
            if kind == "ld" and any(slot_overlaps(x, off, width) for x in slots):
                return False, "row %d between them reads the stack slot the address is spilled to" % k
            if kind == "st":
                hit = {x for x in slots if slot_overlaps(x, off, width)}
                if hit and (_guard(texts[k], guard_of) or not _covers(off, width, hit)):
                    return False, "row %d between them stores over part of the stack slot the address is spilled to" % k
                slots -= hit
                if r in regs:
                    if _guard(texts[k], guard_of) or off is None or width != 4:
                        return False, "row %d between them stores the address other than as a plain spill" % k
                    slots.add(slot_name(off))
                    continue
        if slots and "R1" in writes[k]:
            return False, "row %d moves the stack pointer while a stack slot holds the address" % k
        if (reads[k] | writes[k]) & regs:
            return False, "row %d between them reads or writes %s" % (k, sorted(regs))
    held[call_row] = frozenset(regs | slots)
    must_held = dict(held)                  # no branch between them: what may hold it, holds it
    start = frozenset(regs | slots)
    row_of = {int(a): i for i, a in enumerate(addrs)}.get
    carriers = set(start)
    after = set(start)
    live_out = set(range(def_row + 1, call_row + 1))

    def succ(k):
        """The rows control reaches after row k; None when unknown."""
        if k in proven:  # a jump table: its cases, and its
            b = cfg.block_of[k]  # not-taken path when it has one
            if cfg.blocks[b][1] - 1 != k:
                return None          # a BRX that ends no block: unknown
            return sorted({cfg.blocks[v][0] for v, _kind in cfg.raw_succ[b]}
                          | set(proven[k]))
        if k in unk.rows:
            return None
        b = cfg.block_of[k]
        if k + 1 < n and cfg.block_of[k + 1] == b:
            return [k + 1]
        return [cfg.blocks[v][0] for v, _kind in cfg.raw_succ[b]]

    # 2. the callee: every path ends in a RET that runs and returns through the
    # address, base 0; a RET that may not run goes on. Only plain copies carry it.
    # A path also ends at a CALL the CFG ends, whose callee never returns,
    # and that callee's rows may not read the address.
    if not is_abs:
        f = call_target(texts[call_row], row_of)
        if f is None:
            return False, "the CALL's callee names no row"
        region, stack, rets, ends = set(), [f], [], []
        while stack:
            k = stack.pop()
            if k in region:
                continue
            region.add(k)
            if len(region) > WALK_CAP:
                return False, "the callee is too large to walk"
            t = texts[k] or ""
            if roots[k] == "CALL":
                if k + 1 < n and succ(k) == []:
                    ends.append(k)              # the CFG ends a CALL whose callee never returns
                    continue
                return False, "the callee calls again (row %d)" % k
            if roots[k].startswith("RET") and not never_runs(t):
                mr = _RET_RE.match(_body(t))
                if mr is None or int(mr.group(2), 0) != int(addrs[0]):
                    # the base must be the function's first pc, which the baked pc is relative to
                    return False, ("callee row %d is a RET this proof cannot read "
                                   "(RET.REL Rn <the function's first pc>)" % k)
                rets.append(k)
                if not may_skip(t):
                    continue                    # this path returns here
                nxt = [k + 1] if k + 1 < n else []
            elif roots[k].startswith("RET"):
                nxt = [k + 1] if k + 1 < n else []  # never runs: straight on
            else:
                nxt = succ(k)
            if nxt is None:
                return False, "the callee has a transfer the CFG cannot name (row %d)" % k
            if not nxt:
                if roots[k] == "BPT" and k + 1 < n:
                    continue                    # a trap that never returns (CFG.md "Traps")
                return False, "a callee path ends at row %d without returning" % k
            stack.extend(nxt)
        # where the address may be on entry to each callee row (may-dataflow,
        # meet: union). A reader of a possible holder reads it as data, unless
        # it is a RET or an unguarded plain copy (divide helpers use their
        # return register as scratch and copy the address in before the RET).
        may = {f: start}
        work = [f]
        while work:
            k = work.pop()
            st = may[k]
            t = texts[k] or ""
            mc = _COPY_RE.match(_body(t))
            if mc is not None and guard_of(t) == "" and (mc.group(2) or mc.group(4)) in st:
                out = (st - writes[k]) | {mc.group(1) or mc.group(3)}
            elif guard_of(t).replace(" ", "") in ("", "@PT"):
                out = st - definite_writes(t, writes[k])
            else:
                out = st                        # may not run (or not all): may still hold
            acc = local_access(t)
            if acc is not None:                 # a slot: only a plain store over all of it overwrites it
                kind, off, width, r = acc
                if kind == "st":
                    if not _guard(t, guard_of):
                        out = frozenset(x for x in out if not (x.startswith("L") and _covers(off, width, {x})))
                    if r in st and off is not None and width == 4:
                        out = out | {slot_name(off)}
                elif off is not None and width == 4 and slot_name(off) in st:
                    out = out | {r}
            if "R1" in writes[k] and any(x.startswith("L") for x in st):
                # the slot's offset names it from R1: a moved frame names it at another offset
                return False, "callee row %d moves the stack pointer while a stack slot may hold the address" % k
            if roots[k].startswith("RET") and not never_runs(t) and not may_skip(t):
                continue                        # returns here
            if roots[k].startswith("RET"):
                nxt = [k + 1] if k + 1 < n else []
            else:
                nxt = succ(k) or []
            for j in nxt:
                if j not in region:
                    continue
                new_st = out if j not in may else may[j] | out
                if j not in may or new_st != may[j]:
                    may[j] = new_st
                    work.append(j)
        for k in sorted(region):
            st = may.get(k, frozenset())
            acc = local_access(texts[k])
            if acc is not None:
                # a slot holder moves only by a plain 32-bit spill or reload of the whole slot
                kind, off, width, r = acc
                plain = not _guard(texts[k], guard_of) and off is not None and width == 4
                if kind == "ld" and any(x.startswith("L") and slot_overlaps(x, off, width) for x in st):
                    if not (plain and slot_name(off) in st and writes[k] == {r}):
                        return False, "callee row %d reads the stack slot that may hold the address as data" % k
                    continue
                if kind == "st" and r in st:
                    if not plain:
                        return False, "callee row %d stores the address other than as a plain spill" % k
                    continue
            if not reads[k] & st or roots[k].startswith("RET"):
                continue                        # a RET: checked below, or never runs
            mc = _COPY_RE.match(_body(texts[k]))
            src = mc and (mc.group(2) or mc.group(4))
            dst = mc and (mc.group(1) or mc.group(3))
            if mc is None or guard_of(texts[k] or "") != "" or src not in st \
                    or writes[k] != {dst}:
                return False, "callee row %d reads the address as data" % k
        # the rows past each CALL the CFG ends run with the address where the path into that CALL
        # left it (``past``: row -> where it may be): none may read it or touch the stack while a
        # slot may hold it, and none may return, so every path through them ends
        past = {}
        for c in ends:
            st, todo = may.get(c, frozenset()), [call_target(texts[c], row_of)]
            while todo:
                k = todo.pop()
                if k is None or not 0 <= k < n:
                    return False, "a callee past the CALL at row %d names no row" % c
                if k in past and st <= past[k]:
                    continue
                past[k] = past.get(k, frozenset()) | st
                if len(past) > WALK_CAP:
                    return False, "the callee is too large to walk"
                t = texts[k] or ""
                if roots[k].startswith("RET"):
                    return False, "callee row %d, past a CALL that never returns, is a RET" % k
                if reads[k] & st or (local_access(t) is not None
                                     and any(x.startswith("L") for x in st)):
                    return False, ("callee row %d, past a CALL that never returns, may read the "
                                   "address as data" % k)
                nxt = succ(k)
                if nxt is None:
                    return False, "the callee has a transfer the CFG cannot name (row %d)" % k
                if roots[k] == "CALL":
                    # a callee that never returns holds no CALL (ReturnProof.may_return counts one
                    # as a way back), so these rows belong to no such callee
                    return False, "the callee calls again (row %d)" % k
                todo.extend(nxt)
        # every register that may hold it in the callee: off limits there (live_rows)
        for st in may.values():
            carriers |= st
        held.update({k: may.get(k, frozenset()) for k in region})
        for k, st in past.items():
            held[k] = held.get(k, frozenset()) | st
        # the ones that may hold it after the return: phase 3 starts there
        for k in rets:
            after |= may.get(k, frozenset())
        if not rets:
            return False, "the callee never returns"
        live_out |= region | set(past)
        # each RET's register must hold the value on every path (must-dataflow,
        # meet: intersect); collecting carriers callee-wide let a taken branch
        # return through another bake's register
        must = {f: start}
        work = [f]
        while work:
            k = work.pop()
            st = must[k]
            mc = _COPY_RE.match(_body(texts[k]))
            if mc is not None and guard_of(texts[k] or "") == "" and \
                    (mc.group(2) or mc.group(4)) in st:
                out = st | {mc.group(1) or mc.group(3)}
            else:
                # any other write kills, guarded or not
                out = st - writes[k]
            acc = local_access(texts[k])
            if acc is not None:                 # any store that may touch a slot kills it
                kind, off, width, r = acc
                plain = not _guard(texts[k], guard_of) and off is not None and width == 4
                if kind == "st":
                    out = frozenset(x for x in out if not (x.startswith("L") and slot_overlaps(x, off, width)))
                    if plain and r in st:
                        out = out | {slot_name(off)}
                elif plain and slot_name(off) in st:
                    out = out | {r}
            if "R1" in writes[k] or roots[k] == "CALL":
                out = frozenset(x for x in out if not x.startswith("L"))
            if roots[k].startswith("RET") and not never_runs(texts[k] or "") \
                    and not may_skip(texts[k] or ""):
                continue                      # returns here
            if roots[k].startswith("RET"):
                nxt = [k + 1] if k + 1 < n else []
            else:
                nxt = succ(k) or []
            for j in nxt:
                if j not in region:
                    continue
                new_st = out if j not in must else must[j] & out
                if j not in must or new_st != must[j]:
                    must[j] = new_st
                    work.append(j)
        must_held.update({k: must.get(k, frozenset()) for k in region})
        # the walk past a CALL that never returns proves the address held on no path, so a row it
        # reaches holds it nowhere for sure, even one the callee's own paths reach too: what holds
        # on those paths alone let an inserted branch from that row reach the RET after the callee
        # past the CALL had overwritten the address
        for k in past:
            must_held[k] = frozenset()
        for k in rets:
            if _RET_RE.match(_body(texts[k])).group(1) not in must.get(k, frozenset()):
                return False, ("the callee's RET at row %d may return through a "
                               "register that does not hold the address on every "
                               "path" % k)
        # The dataflows follow the paths from the callee's entry only, but a path from outside the
        # callee, from the function's entry or from another callee's, may run into its rows other
        # than through a CALL of it, with the address anywhere (the
        # code after the return branched into the callee's spin loop, and an inserted branch from
        # there to the RET passed). The proof refuses when such a path reaches any row of the
        # callee, rather than empty that row's must set: KernelBox's check reads an empty set where
        # an inserted branch lands as nothing to lose, so it would pass more branches than before.
        # The walk ends at an unguarded trap, as the ReturnProof's entry check reads one, because
        # only a debugger goes on past it. It reads the graph and the trap rows, which _ProofReuse
        # compares whole, and no row by index (phase 1 has read the CALL rows it takes targets
        # from), so a program proved later still borrows this proof where only rows it never read
        # differ.
        traps, outside = ctx["traps"], set()
        todo = [0] + [g for g in (call_target(t, row_of) for r, t in zip(roots, texts)
                                  if r == "CALL") if g is not None and g != f]
        while todo:
            k = todo.pop()
            if k in outside:
                continue
            outside.add(k)
            if len(outside) > WALK_CAP:
                return False, "the function is too large to walk"
            if k in region:
                return False, "a path from outside the callee reaches its row %d" % k
            if k in traps:
                continue
            nxt = succ(k)
            if nxt is None:
                return False, "a transfer the CFG cannot name (row %d) may enter the callee" % k
            todo.extend(nxt)
    if nested:
        return True, frozenset() if is_abs else frozenset(region)    # a system routine has no rows here
    # 3. after the return: no read before a write, on every path. A guarded
    # write kills only on its lanes, so it shields rows under the same guard
    # until a row may write that predicate (`shield`: (register, guard)).
    # gemv_v2's slow path returns into such a write, then `@!P0 STG [R4.64]`.
    if call_row + 1 >= n:
        return False, "the CALL is the last row"
    back = None
    if restore is not None:
        # The edit writes the address back right after the CALL, so it can only write registers
        # that hold it on every lane that returns: the same ones at every RET, on every path.
        # They are all of ``after``, so the edited rows pass this proof with no ``restore``.
        if is_abs:
            return False, "an edit cannot write a system call's return pair back"
        back = frozenset(after)
        if any(d.get(k, frozenset()) != back for k in rets for d in (may, must)) \
                or any(x.startswith("L") for x in back):
            return False, ("the address is not in the same registers, and in registers only, at "
                           "every RET on every path, so no row after the CALL can write it back")
    unknown_rw = {}

    def _unknown_rw(k):
        """The classifier cannot vouch for row k's write set (fail closed)."""
        if k not in unknown_rw:
            try:
                unknown_rw[k] = bool(rw_classify(texts[k] or "", allow_guess=True).unknown)
            except Exception:                           # noqa: BLE001
                unknown_rw[k] = True
        return unknown_rw[k]

    local_calls, local_regions = {}, {}

    def _local_call(k):
        """``(True, callee entry row)`` when the CALL at row k reaches a local
        subroutine whose own bake passes phases 1-2, else ``(False, why)``
        (k30 calls three ptxas helpers with the first one's address in R20)."""
        if k not in local_calls:
            local_calls[k] = (False, "no row above it bakes the row after it")
            ret = int(addrs[k + 1]) - int(addrs[0]) if k + 1 < n else None
            for j in range(k - 1, -1, -1):
                if roots[j] in _CONTROL_ROOTS or roots[j].startswith(("BRX", "JMX")):
                    break
                md = _DEF_REL_RE.match(_body(texts[j]))
                if md is not None and int(md.group(2), 0) == ret:
                    ok, got = _prove(texts, addrs, j, k, None, syscalls,
                                     indirect_targets, ctx, True)
                    f = call_target(texts[k], row_of) if ok else None
                    local_regions[k] = got if ok else frozenset()
                    local_calls[k] = (True, f) if f is not None else \
                        (False, got if not ok else "the CALL's callee names no row")
                    break
        return local_calls[k]

    def _system_call(k):
        """Is the CALL through a register at row k a listed system call below its own ``LEPC R20``,
        with phase 1 holding between the two (so the routine returns through that LEPC)?"""
        for j in range(k - 1, -1, -1):
            if roots[j] in _CONTROL_ROOTS or roots[j].startswith(("BRX", "JMX")):
                break
            if _DEF_ABS_RE.match(_body(texts[j])) is not None:
                return _prove(texts, addrs, j, k, None, syscalls, indirect_targets, ctx,
                              True) == (True, frozenset())
        return False

    def _taken(k, g):
        """The landing row of a branch at k guarded by ``g`` whose takers all
        hold ``g``: a plain BRA, or a BRA.U under a uniform predicate. A
        predicate operand is no guard; such a branch kills nothing."""
        op = opcode_tok(texts[k])
        if op != "BRA" and not (op == "BRA.U" and _UNIFORM_GUARD_RE.match(g)):
            return None
        mt = PCREL_RE.match(texts[k] or "")
        try:
            t = row_of(int(mt.group("target"), 0)) if mt is not None else None
        except ValueError:
            return None
        return t if t is not None and t != k + 1 else None

    from verify_schedule import CROSS_LANE_READERS

    def _cross_lane(k):
        """Row k reads another lane's register: CROSS_LANE_READERS, a uniform
        write from a per-lane source, the warp-collective matrix rows and
        CREDUX (fail closed)."""
        r = roots[k]
        if r in CROSS_LANE_READERS or r.endswith("MMA") or \
                r in ("LDSM", "STSM", "MOVM", "CREDUX"):
            return True
        return any(x.startswith("U") for x in writes[k]) and \
            any(x[:1] in ("R", "P") for x in reads[k])

    def _cross(k, j, shield):
        """The shield on edge k -> j: a uniform-predicate shield never leaves
        its block; a per-lane one rides its own lanes' path."""
        if not shield or (j == k + 1 and cfg.block_of[j] == cfg.block_of[k]):
            return shield
        return frozenset((r, gg) for r, gg in shield if not _UNIFORM_GUARD_RE.match(gg))

    def _lane_private_tail(start, k, live):
        """An exited lane cannot read its own address. A peer might still fetch
        it with SHFL. Only stop at a straight tail ending in an unconditional
        EXIT, with no such read even after a write the exited lane missed."""
        if any(r.startswith("L") for r in live):
            return False
        if any(_unknown_rw(j) for j in range(start, k)):
            return False
        for j in range(k + 1, n):
            if roots[j] == "EXIT" and _body(texts[j]) == "EXIT":
                if not _guard(texts[j], guard_of):
                    return True
            elif (roots[j] in _CONTROL_ROOTS or roots[j].startswith(("BRX", "JMX", "RET"))
                  or _unknown_rw(j) or (reads[j] & live and _cross_lane(j))):
                return False
        return False

    # A taken BRA establishes its per-lane guard along the straight run from
    # its landing. Check for unclassified writes only at a matching EXIT.
    seen, stack, steps = set(), [(call_row + 1, frozenset(after), frozenset(), None, None)], 0
    while stack:
        state = stack.pop()
        if state in seen:
            continue
        seen.add(state)
        k, live, shield, ret_to, taken = state
        steps += 1
        if steps > WALK_CAP:
            return False, "the continuation is too large to walk"
        g = _guard(texts[k], guard_of)
        if taken:
            guard, start = taken
            if (g == guard and roots[k] == "EXIT" and _body(texts[k]) == "EXIT"
                    and _lane_private_tail(start, k, live)):
                continue
            if (roots[k] == "CALL" or roots[k].startswith("RET")
                    or guard.lstrip("@!") in writes[k]):
                taken = None
        # a cross-lane reader: no shield hides the address from it
        used = reads[k] & live
        if used and shield and g and not _cross_lane(k):
            used -= {r for r, gg in shield if g == gg}
        if used and (
                back is None or roots[k] in _CONTROL_ROOTS or roots[k].startswith(("BRX", "JMX", "RET"))):
            # written back, the address is the value the original row read; a transfer through it
            # would still go to the old pc
            return False, "row %d reads the address register after the return" % k
        t = texts[k] or ""
        live_slots = {x for x in live if x.startswith("L")}
        acc = local_access(t) if live_slots else None
        if acc is not None:
            kind, off, width, _r = acc
            hit = {x for x in live_slots if slot_overlaps(x, off, width)}
            if kind == "ld" and hit:
                return False, "row %d reads the stack slot the address was spilled to after the return" % k
            if kind == "st" and not g and off is not None:
                # a plain store that covers a slot ends the address there
                live = live - {x for x in hit if off <= int(x[1:], 16) and int(x[1:], 16) + 4 <= off + width}
        if live_slots and "R1" in writes[k]:
            return False, "row %d moves the stack pointer while a stack slot holds the address" % k
        nxt = None
        if roots[k] == "CALL" and ".ABS" in opcode_tok(t) and \
                guard_of(t) == "" and k in set(syscalls or ()) and \
                _SYSCALL_RE.match(_body(t)) is not None:
            # a system routine reads what its ABI names (regflow.syscall); its
            # R20:R21 are that call's own return pair
            if live & (_syscall_reads() - {"R20", "R21"}):
                return False, ("the system call at row %d may read the address "
                               "register (an ABI argument)" % k)
        elif roots[k] == "CALL" and ".ABS" not in opcode_tok(t) and ret_to is None:
            # a proven local subroutine: walk in and come back after the CALL
            ok, f = _local_call(k)
            if not ok:
                return False, ("a CALL / RET at row %d while the address is live "
                               "(its own return is not proven: %s)" % (k, f))
            nxt = [(f, k + 1)]
        elif roots[k].startswith("RET") and ret_to is not None:
            # its RET: back to the row after its CALL (one that may not run
            # goes on, one that never runs is straight on)
            nxt = [] if never_runs(t) else [(ret_to, None)]
            if never_runs(t) or may_skip(t):
                nxt.append((k + 1, ret_to))
        elif roots[k] in ("CALL", "RET") or roots[k].startswith("RET"):
            return False, "a CALL / RET at row %d while the address is live" % k
        replaced = definite_writes(t, writes[k])
        if not g:
            live = live - replaced
        else:
            shield = shield | {(r, g) for r in replaced & live}
        if shield and (roots[k] == "CALL" or roots[k].startswith("RET")
                       or _unknown_rw(k)):
            shield = frozenset()
        if shield and (roots[k] in _SCHED_POINTS or roots[k].startswith("RET")):
            # a diverged warp may switch paths here: no uniform shield or
            # BRA.U kill survives
            shield = frozenset((r, gg) for r, gg in shield
                               if not _UNIFORM_GUARD_RE.match(gg))
        elif shield:
            shield = frozenset((r, gg) for r, gg in shield
                               if r in live and gg.lstrip("@!") not in writes[k])
            # writes under P and !P of one predicate, no write of P between
            # and no partial write, cover every lane: a kill, per register
            # half (ptxas's FP32 divide: `@P1 MOV R20, RZ; @!P1 MOV R20, ...`)
            both = {r for r, gg in shield if gg.startswith("@!")
                    and (r, "@" + gg[2:]) in shield}
            if both:
                live = live - both
                shield = frozenset((r, gg) for r, gg in shield if r not in both)
        if not live:
            continue
        if nxt is None:
            nxt = succ(k)
            if nxt is None:
                return False, ("a transfer the CFG cannot name (row %d) while the "
                               "address is live" % k)
            nxt = [(j, ret_to) for j in nxt]
        target = _taken(k, g) if g and roots[k] == "BRA" else None
        # per path: only the taken edge's state gets the kill
        for j, rt in nxt:
            if j == target:
                # the lanes taking `@P BRA` hold P, so what they wrote under P
                # is written on every lane landing here
                done = {r for r, gg in shield if gg == g}
                fact = (g, j) if re.fullmatch(r"@!?P[0-6]", g) else None
                stack.append((j, live - done,
                              _cross(k, j, frozenset((r, gg) for r, gg in shield
                                                     if r not in done)), rt, fact))
            else:
                stack.append((j, live, _cross(k, j, shield), rt, taken if j == k + 1 else None))
    if back is not None:
        # Written back, the address is data from the row after the CALL on, and this proof follows
        # no data: a copy of it, or a value made from it, may sit in any register or in memory. So
        # no transfer of the function may go through data at all. Every RET lies in the callee of a
        # CALL that passes phases 1 and 2 with its own bake: the MUST dataflow then has that bake
        # in the RET's register on every path into it, and no path from outside enters the callee.
        # A CALL that does not pass them may enter no such callee, so the rows it reaches hold no
        # RET that runs. A CALL through a register is a listed system call that returns through
        # its own LEPC. A jump table lands where the compiler's table says (phase 1 refused any
        # other).
        baked, loose = set(region), []
        for k in range(n):
            t = texts[k] or ""
            if roots[k] != "CALL" or k == call_row or never_runs(t):
                continue
            if ".ABS" in opcode_tok(t):
                if not _system_call(k):
                    return False, ("the CALL at row %d goes through a register and is no listed "
                                   "system call below its own LEPC, so it could go or return "
                                   "through a value made from the address the edit writes back" % k)
            elif _local_call(k)[0]:
                baked |= local_regions[k]
            else:
                loose.append(k)
        for k in loose:
            entry = call_target(texts[k], row_of)
            if entry is None or entry in baked:
                return False, ("the CALL at row %d has no proven return of its own (%s) and may "
                               "enter a callee that returns, so its RET could go through a value "
                               "made from the address the edit writes back" % (k, _local_call(k)[1]))
        for k in range(n):
            if roots[k].startswith("RET") and k not in baked and not never_runs(texts[k] or ""):
                return False, ("the RET at row %d returns through no proven bake, so it could go "
                               "through a value made from the address the edit writes back" % k)
    if live_rows is not None:
        live_rows.update(live_out)
    if holders is not None:
        holders.update(held)
    if must_holders is not None:
        must_holders.update(must_held)
    if back is not None:
        restore["registers"] = tuple(sorted(back))
    return True, sorted(carriers)


#: a row whose landing a proof must name: a jump table or a RET
_INDIRECT_OR_RET = re.compile(r"^\s*(?:@!?U?P[0-7T]\s+)?(?:BRXU?|JMXU?|RET)\b")


def proven_transfers(texts, addrs, landings=None, function=None, ret_base=None,
                     proofs=None):
    """``{row: (landing rows)}`` of the transfers whose landings the scheduler
    proves (rsi_core.pristine_waiver.Program's ``resolved``): proven jump-table
    landings, and RETs ``unknown_transfers`` does not leave open, landing after
    each CALL whose callee reaches them, only when ``proven_return_address``
    holds for every such CALL. ``landings``: validated BRX targets for this
    call (None: the context's). ``function``: the symbol a labelled RET.REL base
    names. ``ret_base``: "absolute" or "displacement" numeric bases (None: only
    a base both readings agree on). ``proofs``: the memo of a caller that proves
    the same CALLs itself under the same scopes. Raises when the CFG cannot be
    read."""
    import contextlib
    if not any(_INDIRECT_OR_RET.match(t or "") for t in texts):
        return {}
    import stall_paths
    from sass_sched import cfg as _scfg
    scope = contextlib.nullcontext()
    if landings is not None:
        scope = _scfg.jump_table_landings(
            {int(addrs[k]): tuple(int(addrs[t]) for t in ts)
             for k, ts in landings.items()}, texts)
    with scope:
        metas = _scfg.metas_for(texts)
        roots = [m[3] for m in metas]
        a2i = {a: k for k, a in enumerate(addrs)}
        out = {k: tuple(v) for k, v in
               _scfg.proven_landings(texts, roots, a2i).items()}
        if "RET" in roots:
            unk = _scfg.unknown_transfers(texts, addrs, metas)
            je = stall_paths.jump_edges(metas, texts, addrs)
            _calls, rets = stall_paths.call_edges(metas, texts, addrs, je)
            sites = {}
            for r, site in rets:
                sites.setdefault(r, []).append(site)
            land = {k: v for k, v in out.items()}
            # a RET no CALL's callee reaches proves nothing
            wanted = [k for k, r in enumerate(roots)
                      if r == "RET" and k not in unk.rets and sites.get(k)]
            reuse = None
            if proofs is None:
                proofs = {"function": function, "ret_base": ret_base}
                if landings is None and wanted:
                    # another program proved in this scope (the input, for an edit's call graph)
                    # lends the proofs this one's changed rows cannot reach
                    reuse = _ProofReuse.start(texts, addrs, land, proofs)
            if reuse is not None:
                prove = reuse.proven
            else:
                def prove(call_row):
                    return _call_proven(texts, addrs, call_row, land, proofs)
            for k in wanted:
                if all(prove(site - 1) for site in sites[k]):
                    out[k] = tuple(sorted(sites[k]))
    return out


class _Recorded(list):
    """A list that notes the index of every item read through ``[]`` into ``rows`` (a set the
    caller swaps per proof). Iteration, ``len`` and ``tuple()`` note nothing: what a proof reads
    of every row is in the context's signature (``_ProofReuse``), not in a proof's rows."""
    __slots__ = ("rows",)

    def __init__(self, items, rows):
        super().__init__(items)
        self.rows = rows

    def __getitem__(self, i):
        if isinstance(i, slice):
            self.rows.update(range(*i.indices(len(self))))
        else:
            self.rows.add(i if i >= 0 else i + len(self))
        return super().__getitem__(i)


class _ProofReuse:
    """The CALL proofs of one program, lent to another proved later in the same share scope
    (one apply: plan.py opens one per kernel), and borrowed from an earlier one.

    The edit's call graph proves the same CALLs the input's just did, most over rows the edit
    did not touch. A proof of CALL c is a function of (1) the context every proof reads whole
    (the refined roots, reads and writes, the jump tables, build_cfg's graph, the unknown
    transfers, the unguarded traps, and the landed addresses as _prove collects them), (2) the
    scopes (the landings, the given traps, ``function``, ``ret_base``), and (3) the rows it
    reads by index, which ``_Recorded`` notes. A program with the same row count and addresses
    borrows c's answer when (1) and (2) are equal, the roots, reads and writes equal outside the
    rows C whose text differs, and no row of C is among c's rows. Anything else is proved again.
    Only the "proved" and "def" answers cross; each program keeps its own context.
    SASS_SCHED_SHARE_CHECK=1 proves every borrowed CALL again and raises on a difference."""

    #: the programs one scope keeps (an apply proves the input and the edit)
    KEPT = 2

    @classmethod
    def start(cls, texts, addrs, landings, memo):
        """The reuse for one ``proven_transfers`` call, or None outside a scope or when the
        context cannot be read (the caller then proves every CALL itself)."""
        import barrier_flow
        if barrier_flow.MEMO.get() is None:
            return None
        pool = barrier_flow.scoped_memo(lambda: ("retaddr_proof_reuse",))
        self = cls(texts, addrs, landings, memo)
        if not self._read_context():
            return None
        lender = next((p for p in reversed(pool.get("programs", ())) if self._same_frame(p)), None)
        self.changed = None
        if lender is not None:
            changed = {k for k in range(len(self.texts))
                       if self.texts[k] != lender.texts[k] or self.norm[k] != lender.norm[k]}
            if self._same_context(lender, changed):
                self.lender, self.changed = lender, changed
        programs = pool.setdefault("programs", [])
        # a program lends from here on and borrows no more, so the pool and the newest program's
        # lender hold programs, at most KEPT + 1 (a lender's lender would otherwise live on)
        for p in programs:
            p.lender = None
        programs.append(self)
        del programs[:-cls.KEPT]
        self._record()
        return self

    def __init__(self, texts, addrs, landings, memo):
        self.texts, self.addrs = list(texts), tuple(int(a) for a in addrs)
        self.landings, self.memo = dict(landings), memo
        self.lender = None
        self.answers = {}       # CALL row -> (proved, defining row or None)
        self.read = {}          # CALL row -> the rows its proof read by index
        self.rows = set()       # the rows the proof in progress has read

    def _read_context(self):
        """Build this program's proof context as ``_call_proven`` would, and its signature."""
        import contextlib
        from sass_sched import cfg as _scfg
        memo = self.memo
        _normalize(self.texts, self.addrs, memo)
        if "given" not in memo:
            memo["given"] = _scfg.given_for(self.texts)
        self.norm, self.given = list(memo["norm"]), memo["given"]
        shared = memo.setdefault(_proof_key(self.landings, "shared", None), {})
        targets = self.landings or None
        made_for = _made_for(self.norm, self.addrs, targets)
        if shared.setdefault("for", made_for) != made_for:
            return False
        scope = (_scfg.given_traps(self.given, self.norm) if self.given is not None
                 else contextlib.nullcontext())
        with scope:
            if "cfg" not in shared and _build_context(self.norm, self.addrs, targets, shared) is not None:
                return False
        if shared["bad"] is not None:
            return False
        self.shared = shared
        landed = _landed(self.norm, shared["roots"], shared["proven"], self.addrs)
        if landed is None:
            return False
        cfg, unk = shared["cfg"], shared["unk"]
        # the trap rows too: a proof's walk from outside its callee ends at one without reading
        # its row by index, and a trap that falls through has the same edges as any other row
        self.whole = (landed, tuple(sorted(shared["proven"].items())), cfg.blocks, cfg.block_of,
                      cfg.raw_succ, tuple(sorted(unk.rows)), shared["traps"])
        return True

    def _same_frame(self, other):
        return (len(other.texts) == len(self.texts) and other.addrs == self.addrs
                and other.landings == self.landings and other.given == self.given
                and other.memo.get("function") == self.memo.get("function")
                and other.memo.get("ret_base") == self.memo.get("ret_base"))

    def _same_context(self, other, changed):
        if other.whole != self.whole:
            return False
        mine, theirs = self.shared, other.shared
        return all(mine[name][k] == theirs[name][k]
                   for name in ("roots", "reads", "writes")
                   for k in range(len(self.texts)) if k not in changed)

    def _record(self):
        """From here on every row a proof reads by index lands in ``self.rows``."""
        self.raw = _Recorded(self.texts, self.rows)
        self.memo["norm"] = _Recorded(self.norm, self.rows)
        for name in ("metas", "roots", "reads", "writes"):
            self.shared[name] = _Recorded(self.shared[name], self.rows)

    def proven(self, call_row):
        """``_call_proven`` of ``call_row``, borrowed when the lender's proof read no changed row."""
        key = _proof_key(self.landings, "proved", call_row)
        if key in self.memo:
            return self.memo[key]
        lent, read = self._borrow(call_row)
        if lent is not None:
            import os
            ok, d = lent
            if os.environ.get("SASS_SCHED_SHARE_CHECK") == "1":
                fresh = self._prove(call_row)
                if fresh != lent:
                    import barrier_flow
                    raise barrier_flow.KeptAnswerDiffers(
                        "a borrowed proof of the CALL at row %d differs from a fresh one: %r, not %r"
                        % (call_row, lent, fresh))
                return ok
            self.memo[key] = ok
            if d is not None:
                self.memo[_proof_key(self.landings, "def", call_row)] = d
            self.answers[call_row] = lent
            self.read[call_row] = read
            return ok
        return self._prove(call_row)[0]

    def _borrow(self, call_row):
        """The lender's answer for ``call_row`` and the rows its proof read, or (None, None). The
        lender is read once: a program started meanwhile clears ``self.lender``."""
        lender = self.lender
        if lender is None or call_row not in lender.answers:
            return None, None
        read = lender.read[call_row]
        if not self.changed.isdisjoint(read):
            return None, None
        return lender.answers[call_row], read

    def _prove(self, call_row):
        self.rows.clear()
        ok = _call_proven(self.raw, self.addrs, call_row, self.landings, self.memo)
        got = (ok, self.memo.get(_proof_key(self.landings, "def", call_row)))
        self.answers[call_row] = got
        self.read[call_row] = frozenset(self.rows)
        return got


def _landed(texts, roots, proven, addrs):
    """The addresses control may land on, as ``_prove`` collects them (every PC-relative target
    of a landing root, and every jump-table target); None where ``_prove`` would refuse."""
    from rsi_core.sass_text import PCREL_RE
    landed = {int(addrs[t]) for ts in proven.values() for t in ts}
    for k, t in enumerate(texts):
        mt = PCREL_RE.match(t or "")
        if mt is not None and roots[k] in _LANDING_ROOTS:
            try:
                landed.add(int(mt.group("target"), 0))
            except ValueError:
                return None
    return frozenset(landed)


def waiver_facts(texts, addrs, landings=None, function=None, ret_base=None,
                 noreturn_traps=None):
    """What rsi_core.pristine_waiver's ``Program`` takes from the scheduler
    for these rows, as a dict: ``resolved`` (``proven_transfers``, plus each
    BSYNC the pairing resolves with the rows it resumes at, as build_cfg pairs
    them), ``noreturn_traps`` (the traps build_cfg ends a path at, CFG.md
    "Traps") and ``return_defs`` (``{row: CALL row}`` of the bakes
    ``proven_return_address`` ties to a CALL). The other arguments are
    ``proven_transfers``'. ``noreturn_traps``: an edited program's traps, which
    its original proved (rsi_core.pristine_waiver.inherited_traps): the proof
    reads ptxas's layout, which inserted rows after a trap would hide, so every
    walk here ends them unproven (``cfg.given_traps``). Raises when the CFG
    cannot be read."""
    from sass_sched import cfg as _scfg
    if noreturn_traps is not None:
        with _scfg.given_traps(noreturn_traps, texts):
            return waiver_facts(texts, addrs, landings=landings, function=function,
                                ret_base=ret_base)
    memo = {"function": function, "ret_base": ret_base}
    # with landings given, proven_transfers walks inside their scope and the CALLs below do not
    resolved = dict(proven_transfers(texts, addrs, landings=landings, function=function,
                                     ret_base=ret_base, proofs=memo if landings is None else None))
    metas = _scfg.metas_for(texts)
    a2i, roots, tgt = _scfg._targets(texts, addrs, metas)
    # the jump tables the transfer proof resolved, which the pairing follows
    tables = {k: tuple(v) for k, v in resolved.items()
              if roots[k].startswith(("BRX", "JMX"))}
    traps = frozenset()
    if "BSYNC" in roots or "BPT" in roots:
        pairing, traps, _own = _scfg._resume(texts, roots, a2i, tgt,
                                             landings=tables or None)
        for k, (ts, unresolved) in pairing.items():
            if ts and not unresolved:
                resolved[k] = tuple(sorted(ts))
    defs = {}
    if "CALL" in roots:
        for k, r in enumerate(roots):
            if r == "CALL" and _call_proven(texts, addrs, k, tables, memo):
                defs[memo[_proof_key(tables, "def", k)]] = k
    return {"resolved": resolved, "noreturn_traps": frozenset(traps),
            "return_defs": defs}


def normalized_texts(texts, addrs, function=None, ret_base=None):
    """``texts`` with each RET.REL base read as the absolute base it names, as
    the return-address proofs read them: the first pc where proven, else one it
    can never take. ``function`` and ``ret_base`` are ``proven_transfers``'.
    The proofs walk these texts, so what the context files for them (landings,
    traps) is read too."""
    first = int(addrs[0]) if addrs else 0
    norm = list(texts)
    for k, t in enumerate(texts):
        m = _RET_DISP_RE.match(t or "")
        if m is None:
            continue
        if m.group(2).startswith("`"):
            # a symbol names this function's entry only if it is its name
            ok_base = function is not None and m.group(2)[2:-1] == function
        else:
            lit, pc = int(m.group(2), 0), int(addrs[k])
            ok_base = (lit == first if ret_base == "absolute" else
                       pc + lit == first if ret_base == "displacement" else
                       lit == first and pc + lit == first)
        norm[k] = ("%s0x%x" % (m.group(1), first) if ok_base
                   else "%s`(unproven)" % m.group(1))
    return norm


def _call_proven(texts, addrs, call_row, landings, memo):
    """The return-address proof of the CALL at ``call_row`` from the nearest
    accepted ``MOV Rn, imm`` bake at most 64 rows above it. A decoder
    displacement or labelled-symbol RET.REL base is read as the absolute base
    it names."""
    _normalize(texts, addrs, memo)
    key = _proof_key(landings, "proved", call_row)
    if key in memo:
        return memo[key]
    ok = False
    # the RET-normalized rows are the same function: they keep its given traps
    import contextlib
    from sass_sched import cfg as _scfg
    if "given" not in memo:
        # the traps in scope for these texts, one lookup per memo: its texts are one program's, and each
        # lookup hashes every row (102 CALLs of a 16k-row kernel hashed it 102 times)
        memo["given"] = _scfg.given_for(texts)
    given = memo["given"]
    scope = (_scfg.given_traps(given, memo["norm"]) if given is not None
             else contextlib.nullcontext())
    with scope:
        ok = _bake_proven(texts, addrs, call_row, landings, memo)
    memo[key] = ok
    return ok


def _normalize(texts, addrs, memo):
    """``memo["norm"]``: the rows with each RET.REL base read as the absolute base it names
    (normalized_texts), once per memo."""
    if "norm" not in memo:
        memo["norm"] = normalized_texts(texts, addrs, memo.get("function"), memo.get("ret_base"))


def _proof_key(landings, what, call_row):
    """A memo key: a proof holds under the landings it was made with."""
    return (tuple(sorted((landings or {}).items())), what, call_row)


def _bake_proven(texts, addrs, call_row, landings, memo):
    ok = False
    shared = memo.setdefault(_proof_key(landings, "shared", None), {})
    if 0 <= call_row and call_row + 1 < len(addrs):
        ret_pc = int(addrs[call_row + 1]) - int(addrs[0])
        for d in range(call_row - 1, max(-1, call_row - 65), -1):
            m = _DEF_REL_RE.match(_body(texts[d] or ""))
            if m is None or int(m.group(2), 0) != ret_pc:
                continue
            if proven_return_address(memo["norm"], addrs, d, call_row,
                                     indirect_targets=landings or None, shared=shared)[0]:
                ok = True
                memo[_proof_key(landings, "def", call_row)] = d
                break
    return ok


#: ``[@guard] RET.REL[.NODEC] Rn <base>``, base a literal or a label symbol
_RET_DISP_RE = re.compile(r"^(\s*(?:@!?U?P[0-7T]\s+)?RET\.REL(?:\.NODEC)?\s+R\d+\s+)"
                          r"(-?0x[0-9a-fA-F]+|-?\d+|`\([^)]*\))\s*;?\s*$")
