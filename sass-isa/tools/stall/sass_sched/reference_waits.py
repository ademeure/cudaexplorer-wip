"""Restore compiler waits only for unchanged, local source-hold windows."""
from collections import Counter

from analyze_deps import decode_ctrl
from verify_barriers import blocking, verify_barriers
from .cfg import build_cfg, metas_for
from .words import STALL_MASK, STALL_SHIFT, WAIT_KEEP_MASK, WATDB_SHIFT

_STALL = STALL_MASK << STALL_SHIFT


def _window_note(note):
    """A note the reference may vouch for: ``floor-met``, or ``held`` (the reader holds
    its sources, so no floor applies)."""
    toks = (note or "").split(",")
    return "floor-met" in toks or "held" in toks


def _held_summary(note):
    """The record of the overflow summary that folded a held read: it names only
    its newest folded row, and the held read may sit on any path into the overwriter, so
    no window of the reference's vouches for it."""
    toks = (note or "").split(",")
    return "unsb-overflow" in toks and "held" in toks


def restore(texts, before, filled, origins, reference, *, arch, addrs=None):
    """(high words, report): the fill's new waits, minus those whose unguarded,
    block-local S4 war-nosb window is floor-met or held and unchanged from
    ``reference`` (pre-edit texts, his, addrs) and no faster. A held window (a
    source-hold reader, never floor-met) has only the reference's
    own window as evidence. ``origins`` maps each row to its reference address
    (None: edited). Anything unknown keeps the fill."""
    if not (len(texts) == len(before) == len(filled) == len(origins)):
        raise ValueError("reference waits: current array lengths differ")
    rt, rh, ra = reference
    if not (len(rt) == len(rh) == len(ra)) or len(set(ra)) != len(ra):
        raise ValueError("reference waits: invalid reference arrays")
    added = {i: ((b & ~a) & WAIT_KEEP_MASK) for i, (a, b) in enumerate(zip(before, filled))
             if origins[i] is not None and (b & ~a) & WAIT_KEEP_MASK}
    unchanged = (list(filled), {"status": "unchanged", "removed": {}, "inherited": []})
    if not added:
        return unchanged
    ca = list(addrs) if addrs is not None else [16 * i for i in range(len(texts))]
    cc = build_cfg(texts, ca, metas_for(texts))
    rc = build_cfg(rt, ra, metas_for(rt))
    if any(c.stats.get(k) for c in (cc, rc)
           for k in ("bra_unresolved", "term_indirect", "bssy_unresolved")):
        return unchanged
    inverse = {}
    for i, address in enumerate(origins):
        if address is not None:
            inverse.setdefault(address, []).append(i)
    rowmap = {q: inverse[a][0] for q, a in enumerate(ra)
              if a in inverse and len(inverse[a]) == 1}
    clean = lambda s: s.split(";", 1)[0].strip()
    tx, rx = list(map(clean, texts)), list(map(clean, rt))
    kw = dict(arch=arch, cfg=True, strict=True, strict_bb=True, info=False)

    def local(h, cfg):
        return (h.rule == "S4" and h.kind == "war-nosb" and h.bar == -1
                and _window_note(h.note) and not _held_summary(h.note) and 0 <= h.j < h.i
                and cfg.block_of[h.j] == cfg.block_of[h.i])

    def same_window(h):
        j, i = rowmap.get(h.j), rowmap.get(h.i)
        if j is None or i is None or i - j != h.i - h.j or cc.block_of[j] != cc.block_of[i]:
            return False
        for q in range(h.j, h.i + 1):
            k = j + q - h.j
            if (rowmap.get(q) != k or tx[k] != rx[q] or tx[k].startswith("@")
                    or (before[k] ^ rh[q]) & ~(WAIT_KEEP_MASK | _STALL)
                    or (filled[k] ^ before[k]) & ~WAIT_KEEP_MASK
                    or decode_ctrl(before[k])[0] < decode_ctrl(rh[q])[0]
                    or (rh[q] & WAIT_KEEP_MASK) & ~before[k]):
                return False
        return True

    allowed, removed = {}, {}
    for h in blocking(verify_barriers(rt, rh, addrs=ra, **kw)):
        if not local(h, rc) or not same_window(h):
            continue
        i, j = rowmap[h.i], rowmap[h.j]
        allowed[(i, j, h.reg)] = h
        w, r = decode_ctrl(rh[h.j])[2:4]
        b = w if w != 7 else r
        bit = (1 << (52 + b)) if 0 <= b < 6 else 0
        if added.get(i, 0) & bit:
            removed[i] = removed.get(i, 0) | bit
    if not removed:
        return unchanged
    proposed = list(filled)
    for i, mask in removed.items():
        proposed[i] &= ~mask
    baseline = Counter(blocking(verify_barriers(texts, filled, addrs=ca, **kw)))
    after = Counter(blocking(verify_barriers(texts, proposed, addrs=ca, **kw)))
    inherited, refused = [], []
    for h in after - baseline:
        old = allowed.get((h.i, h.j, h.reg))
        if not (old and local(h, cc) and h.spacing >= old.spacing):
            refused.append(str(h))
        else:
            inherited.append({"producer": h.j, "consumer": h.i, "reg": h.reg,
                              "reference_producer": old.j, "reference_consumer": old.i})
    if refused:
        return list(filled), {"status": "kept", "removed": {},
                              "inherited": [], "findings": refused}
    return proposed, {"status": "restored", "removed": {i: m >> WATDB_SHIFT for i, m in removed.items()},
                      "inherited": inherited}
