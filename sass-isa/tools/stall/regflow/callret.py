#!/usr/bin/env python3
"""regflow.callret: same-section leaf-callee footprints.

Relaxes the ``spans_call_ret`` refusal for a rename web disjoint from the
footprint of every in-section leaf callee of ``CALL.REL.NOINC`` (the only
call form with a resolvable callee, DESIGN_CALLRET.md). ``-plr`` does not
model callee effects, so the oracle gate cannot certify this; it rests on
the analytic footprint and GPU parity. The footprint unions the callee's
reads and writes, the call site's reads, R1 and every RET's link reads.
Any other call form, barrier root, unresolvable target, or a callee that is
non-leaf, poisoned, RET-free or unbounded reverts the whole function to the
refusal.
"""
from barrier_flow import call_target
from regflow.program import CALL_OVERLAY, is_indirect_root, R1_UNIT

_WALK_BOUND = 4000


def _is_call_rel_noinc(inst):
    # .ABS and register-indirect callees are opaque
    t = inst.text
    return inst.root == "CALL" and ".REL" in t and ".NOINC" in t


def _walk_callee(insts, entry, cfg):
    """The body indices of the leaf callee entered at ``entry``, or None when it
    is non-leaf, poisoned, never RETs, dead-ends or exceeds the bound. Only an
    unconditional RET ends a path: a conditional one's fall-through is body
    too, or its reads and writes would drop from the footprint."""
    body = set()
    seen = set()
    saw_ret = False
    stack = [(cfg.block_of[entry], entry)]
    while stack:
        b, start_i = stack.pop()
        if (b, start_i) in seen:
            continue
        seen.add((b, start_i))
        if len(body) > _WALK_BOUND:
            return None
        _s, e = cfg.blocks[b]
        for j in range(start_i, e):
            inst = insts[j]
            body.add(j)
            root = inst.root
            if root == "RET":
                # collect its link reads; its CFG successors decide whether the path goes on
                saw_ret = True
                continue
            if (root in CALL_OVERLAY or is_indirect_root(root)
                    or inst.barrier or inst.poison):
                # nested calls, indirect transfers and poison ops cannot be bounded
                return None
        succ = cfg.succ.get(b, ())
        if not succ:
            # a BPT row with no successor above the last row is a trap build_cfg proved never
            # returns (CFG.md "Traps"); on the last row the rows end, not the path
            if insts[e - 1].root != "RET" and not (insts[e - 1].root == "BPT"
                                                   and e < len(insts)):
                # neither RETs nor continues: an ill-defined region
                return None
            continue  # an unconditional RET, or a trap that never returns
        for (v, _kind) in succ:
            stack.append((v, cfg.blocks[v][0]))
    if not saw_ret:
        return None
    return body


def footprint(program, cfg, syscalls=()):
    """-> (qualifies, F_mask). Qualifies only with at least one
    ``CALL.REL.NOINC`` and every barrier a resolvable leaf call or a RET;
    else (False, 0). Declared ``syscalls`` rows are regflow.syscall's and
    neither qualify nor refuse here."""
    insts = program.insts
    syscalls = frozenset(syscalls)
    addr2i = {}
    for i, a in enumerate(int(x) for x in program.addrs):
        if a in addr2i:
            return False, 0  # ambiguous offsets
        addr2i[a] = i
    call_sites = []
    ret_sites = []
    bodies = []
    for i, inst in enumerate(insts):
        if not inst.barrier or i in syscalls:
            continue
        root = inst.root
        if root == "CALL":
            if not _is_call_rel_noinc(inst):
                return False, 0  # CALL.ABS / indirect
            # the callee row, by the scheduler's own rule: a register operand
            # (`CALL.REL.NOINC R8 0x50` adds the literal to R8) names no row
            ti = call_target(inst.text, addr2i.get)
            if ti is None:
                return False, 0  # register-relative, or the target is off-section
            body = _walk_callee(insts, ti, cfg)
            if body is None:
                return False, 0  # non-leaf / poison / no RET
            call_sites.append(i)
            bodies.append(body)
        elif root == "RET":
            ret_sites.append(i)
        else:
            # RETU / LONGJMP / CALLU / CALLA / unparseable barrier
            return False, 0
    if not call_sites:
        return False, 0  # nothing to relax
    f = 1 << R1_UNIT  # ABI stack pointer
    for body in bodies:
        for j in body:
            f |= insts[j].reads | insts[j].writes
    for ci in call_sites:
        f |= insts[ci].reads  # the CALL's guard predicate
    for ri in ret_sites:
        f |= insts[ri].reads  # return-address link registers
    return True, f
