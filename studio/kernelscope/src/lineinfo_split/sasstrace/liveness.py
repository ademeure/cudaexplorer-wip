"""Which registers are live into row 0, so the prologue's scratch can avoid them."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from ..ktime import liveness as liveness_mod
from . import slots as _slots


def _function_liveness(facts, arch: str,
                       syscalls: Optional[Dict[int, int]] = None):
    """regflow's liveness as ktime builds it, with the system calls' ABI summary and the jump tables'
    case edges."""
    return liveness_mod.FunctionLiveness(
        facts.texts, facts.addrs, arch=arch, regcount=int(facts.regcount),
        function=facts.function, his=facts.his, abi_calls=tuple(syscalls or ()),
        ics=getattr(facts, "ics", None), labels=getattr(facts, "labels", None),
        indirect_targets=getattr(facts, "brx_targets", None) or None)


def _live_in_at_entry(facts, arch: str,
                      syscalls: Optional[Dict[int, int]] = None, lv=None) -> List[str]:
    """Units live into row 0, which the prologue may not clobber: regflow's liveness less predicated
    pairs it cannot see and, at a system call, less what the routine cannot read."""
    if lv is None:
        lv = _function_liveness(facts, arch, syscalls)
    bits = int(lv.liveness.live_in[0])
    if bits:
        gen = {c: _syscall_reads(lv._prog_mod, facts.texts[c]) for c in (syscalls or {})}
        # Borrow URs only on regflow's definite writes. A matching guard alone
        # cannot prove that e.g. UTCATOMSWS replaced its destination.
        pm = lv._prog_mod
        ur_mask = ((1 << pm.CLASS_SIZE["UR"]) - 1) << pm.CLASS_BASE["UR"]
        bits &= _paired_guard_live_in(lv, gen) | ur_mask
    return list(lv._prog_mod.names_of(bits)) if bits else []


def _syscall_reads(pm, text: str) -> int:
    """What a system call may read as regflow bits: R4..R15, R1, R20:R21 and its address pair.
    regflow's CALL reads everything, which would leave the prologue no scratch; an outside routine reads
    the rest only to save and restore it."""
    m = re.search(r"\bR(\d+)\s*;?\s*$", text.strip())
    tgt = int(m.group(1)) if m else None
    regs = {1, *_slots.SYSCALL_ARG_R, *_slots.SYSCALL_RETURN_PAIR}
    if tgt is not None:
        regs |= {tgt, tgt + 1}
    out = 0
    for r in regs:
        u = pm.unit_of(f"R{r}")
        if u is not None:
            out |= 1 << u
    return out


def _prologue_scratch(live: Sequence[str], regcount: int, pclass: str = "UP"
                      ) -> Optional[Tuple[int, int, int]]:
    """``(quad, reg, up)`` the prologue may use, none live into row 0: the lowest free 4-aligned quad
    inside ``regcount``, a free register, and the lowest free predicate of ``pclass`` (P where a branch
    reads no uniform one). None when nothing fits."""
    live = set(live)
    for q in range(0, regcount - 3, 4):
        if any(f"R{q + k}" in live for k in range(4)):
            continue
        a = next((r for r in [q + 4] + list(range(regcount))
                  if r < regcount and not q <= r < q + 4 and f"R{r}" not in live), None)
        up = next((u for u in range(7) if f"{pclass}{u}" not in live), None)
        if a is None or up is None:
            return None
        return q, a, up
    return None


# a plain guarded branch: no .DIV, no predicate operand
_GUARDED_BRA = re.compile(r"^@(!?)(U?P)([0-6])\s+BRA(?:\.U)?\s+(0x[0-9a-fA-F]+)\s*$")


def _paired_guard_live_in(lv, gen_at: Optional[Dict[int, int]] = None) -> int:
    """Live-in bits at row 0 with one refinement regflow lacks: a def under @G kills a later use under
    the same @G when nothing writes G in between, and a guarded ``@G BRA``'s edges carry G the same way.

    ptxas emits that pairing for predicated tails (cal_bulk_ov on sm_103a: ``@!P0 SHF.L.U32 R3`` then
    ``@!P0 STS.64 [...], R2`` reads R3 only where it wrote it). A row that may write predicates it does
    not name turns guarded facts plain; an unresolved function or one with a call summary keeps regflow's
    answer. ``gen_at`` replaces the reads of the rows it names."""
    live, prog, pm = lv.liveness, lv.program, lv._prog_mod
    if live.unresolved or live._callret_gen is not None:
        return int(live.live_in[0])
    gen_at = dict(gen_at or {})
    base, size = pm.CLASS_BASE, pm.CLASS_SIZE
    pmask = ((((1 << size["P"]) - 1) << base["P"]) | (((1 << size["UP"]) - 1) << base["UP"]))
    guard_re = pm.sass_rw.GUARD_RE
    insts = prog.insts
    rows = []
    for x in insts:
        m = guard_re.match(x.text)
        if m is None or (m.group(3) == "T" and not m.group(1)):
            g = None                                   # runs unconditionally
        elif m.group(3) == "T":
            g = ("never",)                             # @!PT: pairs with itself only
        else:
            g = (pm.unit_of(m.group(2) + m.group(3)), bool(m.group(1)))
        gbit = (1 << g[0]) if g is not None and g[0] != "never" else 0
        blind = bool(x.barrier or x.poison or x.opaque or x.unknown or x.root in pm.BANK_MOVE_ROOTS)
        rows.append((g, gbit, pmask if blind else (x.writes & pmask), not blind))

    def step(i, f):
        x = insts[i]
        xgen = gen_at.get(i, x.gen)
        g, gbit, breaks, pairs = rows[i]
        if g is None:
            if x.kill:
                f = {k: v & ~x.kill for k, v in f.items()}
        elif pairs and g in f:
            f = dict(f)
            f[g] &= ~x.writes                          # the same guard's uses only
        if breaks:
            for k in [k for k in f if k is not None and k[0] != "never"
                      and (1 << k[0]) & breaks]:
                f = dict(f)
                f[None] = f.get(None, 0) | f.pop(k)
        f = dict(f)
        if g is None:
            f[None] = f.get(None, 0) | xgen
        else:
            f[None] = f.get(None, 0) | (xgen & gbit)   # the guard is read always
            if xgen & ~gbit:
                f[g] = f.get(g, 0) | (xgen & ~gbit)
        return f

    blocks, succ = live.cfg.blocks, live.cfg.succ
    addrs = prog.addrs
    edge_guard = {}
    for b, (s, e) in enumerate(blocks):
        m = _GUARDED_BRA.match(insts[e - 1].text)
        if m is None:
            continue
        unit, neg, target = (pm.unit_of(m.group(2) + m.group(3)), bool(m.group(1)), int(m.group(4), 16))
        fall = addrs[e] if e < len(addrs) else None
        if unit is None or target == fall:
            continue
        for v, _kind in succ[b]:
            at = addrs[blocks[v][0]]
            if at == target:
                edge_guard[(b, v)] = (unit, neg)
            elif at == fall:
                edge_guard[(b, v)] = (unit, not neg)
    block_in = [dict() for _ in blocks]
    changed = True
    while changed:
        changed = False
        for b in range(len(blocks) - 1, -1, -1):
            f: dict = {}
            for v, _kind in succ[b]:
                c = edge_guard.get((b, v))
                for k, bits in block_in[v].items():
                    if c is not None:
                        if k is None:
                            k = c              # reached only where c held
                        elif k[0] == c[0] and k[1] != c[1]:
                            continue           # needed only where c did not
                    f[k] = f.get(k, 0) | bits
            s, e = blocks[b]
            for i in range(e - 1, s - 1, -1):
                f = step(i, f)
            f = {k: v for k, v in f.items() if v}
            if f != block_in[b]:
                block_in[b], changed = f, True
    entry = next(b for b, (s, _e) in enumerate(blocks) if s == 0)
    out = 0
    for bits in block_in[entry].values():
        out |= bits
    return out
