"""Policy 'stale': prune wait bits that serve no pending event, and the wait contract."""

from __future__ import annotations

import collections

from analyze_deps import classify_cached
from .barrier_rules import _Fallback

try:
    from . import cfg as _cfg
except Exception:  # pragma: no cover -- no CFG: barriers.py plans v1 only
    _cfg = None


def _pending_before(n, cfg, blocks, block_of, wat, b, sets_b, full):
    """Per-row may-pending event mask on index ``b`` before the row's own wait;
    a CFG root other than block 0 starts with everything pending."""
    nb = len(blocks)
    root0 = block_of[0] if n else 0
    inb = [None] * nb
    for e in getattr(cfg, "entries", ()) or ():
        inb[e] = 0 if e == root0 else full
    if inb[root0] is None:
        inb[root0] = 0

    def run(blk, st, rec=None):
        s, e = blocks[blk]
        for k in range(s, e):
            if rec is not None:
                rec[k] = st
            if (wat[k] >> b) & 1:
                st = 0
            m = sets_b.get(k)
            if m:
                st |= m
        return st

    for _ in range(2 * nb + 8):
        changed = False
        for blk in cfg.rpo:
            if inb[blk] is None:
                continue
            out = run(blk, inb[blk])
            for v, _k in cfg.succ[blk]:
                old = inb[v]
                new = out if old is None else (old | out)
                if new != old:
                    inb[v] = new
                    changed = True
        if not changed:
            break
    else:
        raise _Fallback("stale-prune dataflow did not converge")
    rec = [0] * n
    for blk in range(nb):
        run(blk, inb[blk] if inb[blk] is not None else full, rec)
    return rec


# False restores the prototype's rule (only bits still set): the tests' control
_STALE_REEXAMINE = True


def _apply(wat, bit, keep):
    """Set ``bit`` on each candidate row ``keep`` holds True, clear it on the others."""
    for p, on in keep.items():
        wat[p] = wat[p] | bit if on else wat[p] & ~bit


def _prune_stale(n, cfg, blocks, block_of, events, wat, drain_set,
                 protect=frozenset(), rows=None, inw=None, guard=None,
                 ghosts=()):
    """Policy 'stale' on every index: drop planned-site wait bits whose events
    are all retired, restoring for good any bit whose event is pending at its
    site. ``protect`` bits are never pruned; with ``rows`` only those rows'
    bits are candidates and no ``guard`` row may see an event pending it did
    not before; ``inw`` input waits retire events; ``ghosts`` (pinned SETs
    without a planned event) arm the index for the guard only. Pruned sites
    stay candidates: taking only bits still set stranded chain_fp4_t8r3's
    LDC.64 R8 without a wait (D60)."""
    for b in range(6):
        loc = [e for e in events if e[1] == b]
        if not loc:
            continue
        gh = [p for p, x in ghosts if x == b]
        full = (1 << (len(loc) + len(gh))) - 1
        sets_b = {}
        site_mask = collections.defaultdict(int)
        for k, (pos, _b, sa) in enumerate(loc):
            sets_b[pos] = sets_b.get(pos, 0) | (1 << k)
            for p in sa:
                site_mask[p] |= 1 << k
        for k, pos in enumerate(gh, len(loc)):
            sets_b[pos] = sets_b.get(pos, 0) | (1 << k)
        # every planned site outside drains and protected patches, pruned ones too
        cand = sorted(p for p in site_mask
                      if p not in drain_set and (p, b) not in protect
                      and (rows is None or p in rows)
                      and (inw is None or not (inw[p] >> b) & 1)
                      and (_STALE_REEXAMINE or (wat[p] >> b) & 1))
        cand_set = set(cand)
        start = {p: bool((wat[p] >> b) & 1) for p in cand}
        bit = 1 << b
        held = set()  # candidates the guard keeps (``rows`` only)
        for _guard in range(len(cand) + 1):
            keep = {**start, **dict.fromkeys(held, True)}
            restored = set(held)
            for _round in range(64):
                _apply(wat, bit, keep)
                # the waits that ship: the plan's and the caller's
                eff = wat if inw is None else [w | x for w, x in zip(wat, inw)]
                pend = _pending_before(n, cfg, blocks, block_of, eff, b,
                                       sets_b, full)
                changed = False
                # (1) the contract: an event pending at one of its sites is waited there
                for p, sm in site_mask.items():
                    if p in cand_set and not keep[p] and pend[p] & sm:
                        keep[p] = True
                        restored.add(p)
                        changed = True
                if changed:
                    continue
                # (2) in-block: a bit whose events are all retired only drains newer ones
                for blk in range(len(blocks)):
                    s, e = blocks[blk]
                    st = pend[s]
                    for k in range(s, e):
                        if k in cand_set and k not in restored:
                            # monotone: only (1) brings a pruned bit back
                            if keep[k]:
                                if st & site_mask.get(k, 0):
                                    st = 0
                                else:
                                    keep[k] = False
                                    changed = True
                        elif (eff[k] >> b) & 1:
                            st = 0
                        m = sets_b.get(k)
                        if m:
                            st |= m
                if not changed:
                    break
            else:
                raise _Fallback("stale-prune fixpoint did not converge")
            if rows is None or keep == start:
                break
            # caller's rows only: an event the prune leaves pending must be
            # retired before a guarded row sees it on any path, followed path by
            # path (a union misses a join's other arm); else keep the pruned bits
            # before that row in its block, or all of them, and prune again.  wat,
            # eff and pend are the last round's: it changed nothing.
            leak = _pending_before(
                n, cfg, blocks, block_of, eff, b,
                {p: pend[p] for p in cand
                 if start[p] and not keep[p] and pend[p]}, 0)

            def guarded(r):
                if r in drain_set:
                    return True
                return (r not in rows) if guard is None else (r in guard)
            grown = [r for r in range(n) if guarded(r)
                     and not (eff[r] >> b) & 1 and leak[r]]
            if not grown:
                break
            add = {p for p in cand if start[p] and not keep[p]
                   and any(block_of[p] == block_of[g] and p < g
                           for g in grown)}
            if not add - held:
                add = {p for p in cand if start[p]}
            held |= add
        else:
            raise _Fallback("stale-prune guard did not converge")


def wait_contract_violations(plan, texts, addrs=None, metas=None):
    """(pos, index, site) for every planned event possibly pending at a planned
    site without a wait on its index; empty on a correct plan and on v1."""
    if not plan.events:
        return []
    n = len(texts)
    if addrs is None:
        addrs = [16 * i for i in range(n)]
    if metas is None:
        metas = [classify_cached(t) for t in texts]
    cfg = _cfg.build_cfg(texts, addrs, metas)
    out = []
    for b in range(6):
        loc = [e for e in plan.events if e[1] == b]
        if not loc:
            continue
        sets_b = {}
        for k, (pos, _b, _sa) in enumerate(loc):
            sets_b[pos] = sets_b.get(pos, 0) | (1 << k)
        pend = _pending_before(n, cfg, cfg.blocks, cfg.block_of, plan.watdb,
                               b, sets_b, (1 << len(loc)) - 1)
        for k, (pos, _b, sa) in enumerate(loc):
            for p in sa:
                if (pend[p] >> k) & 1 and not (plan.watdb[p] >> b) & 1:
                    out.append((pos, b, p))
    return out
