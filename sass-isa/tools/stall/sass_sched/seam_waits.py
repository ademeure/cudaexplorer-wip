"""Conservative placement of compiler-inherited region entry waits.

This is a local proof over a *fixed* schedule, not barrier regeneration.
Only caller-designated inherited bits may move. Unknown incoming state,
opaque operations, branches, stores, ordering fences and counter reuse stop
the proof. Explicit waits, SETs, stalls and instruction order stay intact.

An inherited bit sinks to the first region row that reads or writes a
register one of its pending events covers. The scan may follow a guarded
EXIT's fall-through into a block nothing else enters, because a lane the EXIT
ends consumes nothing (INLINE_SASS_CONTRACT.md §7.2, "What an EXIT
requires"), except a pending uniform-register write, which ptxas always
drains at an EXIT (D135), so such a bit stops on the EXIT.
"""
from collections import Counter
import re

import sass_rw
from analyze_deps import classify_cached, decode_ctrl
from verify_barriers import verify_barriers
from .cfg import build_cfg
from .words import WAIT_KEEP_MASK, WATDB_SHIFT

# deliberately small: no async, texture, atomic or token producers
_LOADS = frozenset({"LDG", "LDL", "LDS", "LDC", "ULDC"})
# Producers whose write barrier retires exactly the registers sass_rw names
# and no memory effect, so a pending write event is modelled. Only LDG's
# operand collection is FIFO, and only an LDG's read barrier is modelled.
_WRITERS = frozenset({"LDG", "LDC", "LDCU", "S2R", "S2UR"})
_PURE = frozenset({"MOV", "UMOV", "IADD3", "UIADD3", "IMAD", "UIMAD",
                   "LOP3", "ULOP3", "SHF", "USHF", "FADD", "FADD2",
                   "FMUL", "FFMA", "HFMA2", "HMUL2", "HADD2", "F2FP",
                   "FHFMA", "SHFL", "NOP",
                   # register and predicate ALU rows: no memory, no control,
                   # and sass_rw reads every operand exactly, the guard too
                   "ISETP", "UISETP", "FSETP", "PLOP3", "UPLOP3", "SEL",
                   "USEL", "FSEL", "LEA", "ULEA", "IMNMX", "VIMNMX",
                   "FMNMX", "IABS"})
# the guarded EXIT nvcc writes; a predicate operand, PT or a modifier is not crossed
_SIDE_EXIT = re.compile(r"\s*@!?P[0-6]\s+EXIT\s*;?\s*")
_ORDERED = frozenset({"STRONG", "ACQUIRE", "RELEASE", "MMIO", "VOLATILE"})


def _deferred_cta_sync(text, arch):
    """A native deferred rendezvous does not consume pending LDG results, so
    the inherited wait still precedes the first use. Only on the measured
    arch and the unpredicated full-CTA immediate-ID form inline SASS accepts;
    no PTX bar.sync memory semantics are inferred."""
    if arch != "sm_103a":
        return False
    m = re.fullmatch(r"\s*BAR\.SYNC\.DEFER_BLOCKING\s+(0x[0-9a-fA-F]+|[0-9]+)\s*;?\s*", text)
    return bool(m and 0 <= int(m[1], 16 if m[1].startswith("0x") else 10) < 16)


def optimize(texts, his, seams, *, arch, addrs=None, entry_empty=False):
    """(high words, report) for seams ``(start, end_exclusive, added_mask)``.

    Words must be scheduled and branch targets absolute; ``added_mask`` holds
    no authored bits. A missing proof keeps the wait, and the scoreboard
    verifier vetoes any new blocking finding.
    """
    if len(texts) != len(his):
        raise ValueError("seam waits: texts/high-word lengths differ")
    n = len(texts)
    seams = list(seams)
    previous_end = 0
    for start, end, mask in seams:
        if not (previous_end <= start < end <= n and 0 <= mask <= 63):
            raise ValueError("seam waits: regions must be sorted, disjoint and in bounds")
        if mask & ~(his[start] >> WATDB_SHIFT):
            raise ValueError("seam waits: inherited bits are absent from the entry word")
        previous_end = end
    if not seams:
        return list(his), {"status": "unchanged", "changes": []}
    # the CFG reads roots only; fact() makes a guessed row an opaque stop
    cfg = build_cfg(texts, addrs or [16 * i for i in range(n)],
                    [classify_cached(t, allow_guess=True) for t in texts])
    if any(cfg.stats.get(k) for k in ("bra_unresolved", "term_indirect", "bssy_unresolved")):
        return list(his), {"status": "kept", "reason": "unresolved control flow", "changes": []}
    out = list(his)
    facts = {}

    def fact(i):
        if i not in facts:
            _guard, _opcode, root, mods, _ops = sass_rw.parse_inst(texts[i])
            rw = sass_rw.classify(texts[i], allow_guess=True)
            safe = (not rw.unknown and not rw.guessed
                    and not (_ORDERED & set(mods)))
            facts[i] = (root, rw.reads, rw.writes, safe)
        return facts[i]

    changes = []
    for start, end, added in seams:
        # unique predecessor chains only: joins, back edges and device function
        # entries are unknown; only a launchable kernel starts empty
        block = cfg.block_of[start]
        chain = [block]
        while len(cfg.pred[chain[0]]) == 1:
            pred, kind = cfg.pred[chain[0]][0]
            if pred in chain or kind not in {"ft", "brft", "br"}:
                break
            chain.insert(0, pred)
        empty = entry_empty and chain[0] == 0 and not cfg.pred[0]
        pending = [[] for _ in range(6)] if empty else [None] * 6
        read_covers = [-1] * 6
        _block_start, block_end = cfg.blocks[block]
        prefix = [i for b in chain for i in range(cfg.blocks[b][0],
                  start if b == block else cfg.blocks[b][1])]
        for i in prefix:
            _s, _y, w, r, wait = decode_ctrl(out[i])[:5]
            for b in range(6):
                if wait & (1 << b):
                    pending[b] = []  # watdb executes before same-word SETs
                    for events in pending:
                        for event in events or []:
                            if event[3] and event[2] <= read_covers[b]:
                                # LDG operand collection is FIFO (verify_barriers
                                # COVER_R_OK): a later unguarded LDG's waited event
                                # releases earlier address operands, never results
                                event[0].clear()
                    read_covers[b] = -1
            root, reads, writes, safe = fact(i)
            # unmodeled instructions may move counters without printed SETs
            if not safe or root in {"CALL", "RET", "USETMAXREG"}:
                pending = [None] * 6
                read_covers = [-1] * 6
            for b in {w, r} - {7}:
                if safe and root == "LDG" and not texts[i].lstrip().startswith("@"):
                    read_covers[b] = i
                if pending[b] is None:
                    continue
                if safe and b == w and root in _WRITERS:
                    # completion also releases the producer's source operands
                    pending[b].append((set(reads), set(writes), i, root == "LDG"))
                elif safe and b == r and root == "LDG":
                    # a read barrier releases only the address operands, so
                    # only a write to one of them consumes it
                    pending[b].append((set(reads), set(), i, True))
                else:
                    pending[b] = None
        for b in range(6):
            bit = 1 << b
            if not added & bit or pending[b] is None:
                continue
            if not pending[b]:
                target, why = None, "idle counter"
            else:
                reads = set().union(*(e[0] for e in pending[b]))
                writes = set().union(*(e[1] for e in pending[b]))
                target, why = start, "region boundary"
                span_end = block_end
                # never leave the replacement; leave a block only through a
                # side exit's fall-through into a block nothing else enters
                for i in range(start, end):
                    if i == span_end:
                        here, after = cfg.block_of[i - 1], cfg.block_of[i]
                        if (cfg.succ[here] != [(after, "ft")]
                                or cfg.pred[after] != [(here, "ft")]):
                            why = "join"
                            break
                        span_end = cfg.blocks[after][1]
                    target = i
                    root, rd, wr, safe = fact(i)
                    _s, _y, w, r, wait = decode_ctrl(out[i])[:5]
                    if i != start and wait & bit:
                        why = "existing wait"
                        break
                    if w == b or r == b:
                        why = "counter reuse"
                        break
                    if (safe and root == "EXIT" and _SIDE_EXIT.fullmatch(texts[i])
                            and cfg.succ[cfg.block_of[i]]):
                        if writes & set(rd):
                            # its guard (LDG.EF.U8 P0, ... writes a predicate)
                            why = "register dependency"
                            break
                        if any(x.startswith(("UR", "UP")) for x in writes):
                            why = "exit drain"
                            break
                        continue
                    if not safe or (root not in _LOADS | _PURE
                                    and not _deferred_cta_sync(texts[i], arch)):
                        why = "ordering boundary"
                        break
                    if writes & (set(rd) | set(wr)) or reads & set(wr):
                        why = "register dependency"
                        break
            if target == start:
                continue
            out[start] &= ~(bit << WATDB_SHIFT)
            if target is not None:
                out[target] |= bit << WATDB_SHIFT
            changes.append({"from": start, "to": target, "barrier": b, "reason": why})
    if not changes:
        return out, {"status": "unchanged", "changes": []}

    kw = dict(arch=arch, addrs=addrs, cfg=True, strict=True, strict_bb=True, info=False)
    before = Counter(verify_barriers(texts, his, **kw))
    after = Counter(verify_barriers(texts, out, **kw))
    if after - before:
        return list(his), {"status": "kept", "reason": "scoreboard verification veto",
                           "changes": [], "findings": [str(h) for h in after - before]}
    assert all((a & ~WAIT_KEEP_MASK) == (b & ~WAIT_KEEP_MASK) for a, b in zip(his, out))
    return out, {"status": "optimized", "changes": changes}
