"""ptxas's own strict-lint records, which an additive fill leaves to the caller's waiver.

generate_barriers' strict lint runs the plan through the strict verifier and adds a wait for every
S1 and S4 record it finds. Some of those records are ptxas's own idioms between rows the edit left
alone, such as an LDG's address read that the in-order load queue covers, which the strict verifier
does not credit. Repairing one waits on the load's write barrier, so the overwriter waits out the
whole load, and the repair wait can land under 2 cycles after the next pinned load re-sets that
index (S7), which nothing can pad without changing ptxas's rows. A fill in the additive tier
(fill_partial's ``additive``, which KernelBox runs first wherever its pristine waiver is armed,
reading ptxas's program from the reference words or else from the pre-edit words the waiver reads)
leaves such records alone instead: the lint adds no wait, the fill's final gate still reports them,
and the waiver judges each against ptxas's own program. When the waiver keeps one, KernelBox runs
minimal-pin again without the additive tier, so the lint repairs it as before.

A record counts as ptxas's own only when the strict verifier reports the same record (rule, kind,
register) on ptxas's own words, read on the lint's own timeline (stall 1, yield 0), and both of its
rows are still ptxas's rows: the same text exactly, the same SETs, and every wait ptxas had. A
record whose rows the edit touched stays under the lint.
"""
from __future__ import annotations

import collections

import sass_rw
import verify_barriers as _vb
from rsi_core import serve_mode

from . import wait_keep as _keep

_LINT_RULES = ("S1", "S4")
_MEMO = collections.OrderedDict()


def own_records(ptxas, arch):
    """ptxas's blocking S1 and S4 records on the lint's timeline, as a frozenset of
    ``(rule, kind, consumer row, producer row, register)`` in ptxas's own rows. ``ptxas`` is
    ``(texts, his, addrs, rows)`` as fill_partial takes it. Raises when the verifier cannot read
    the program (the caller then leaves nothing)."""
    ptexts, phis, paddrs = list(ptxas[0]), list(ptxas[1]), list(ptxas[2])
    # keyed on everything the verifier reads: the words, and the context's jump-table landings
    # and proven traps for these texts, the R/W tables the verifier classifies the rows with,
    # the timing law and NVIDIA's contract positions (hardware_timing.inputs_id), the pipe
    # catalog it reads pipes from (the active owner's, by content) and the silicon rules
    import analyze_deps
    import hardware_timing
    key = (tuple(ptexts), tuple(phis), tuple(paddrs), arch, sass_rw.rw_generation(),
           _keep._cfg_context(ptexts), hardware_timing.inputs_id(),
           getattr(analyze_deps._resource_state(), "_PIPES_SOURCE", None),
           hardware_timing._class_rules_gen())
    got = _MEMO.get(key)
    if got is not None:
        _MEMO.move_to_end(key)
        return got
    # a request that keeps nothing keeps its kernel in its batch's own memo only
    kept = serve_mode.memo(("ptxas_records", "own"), _MEMO)
    if kept is not None and kept is not _MEMO:
        got = kept.get(key)
        if got is not None:
            return got
    n = len(ptexts)
    flds = [_keep.fields(h) for h in phis]
    haz = _vb.blocking(_vb.verify_barriers(
        ptexts, None, stalls=[1] * n, ylds=[0] * n, wrtdb=[f[0] for f in flds],
        readb=[f[1] for f in flds], watdb=[f[2] for f in flds], arch=arch, info=False,
        addrs=paddrs, strict_bb=True, cfg=True, strict=True))
    got = frozenset((h.rule, h.kind, h.i, h.j, h.reg) for h in haz
                    if h.rule in _LINT_RULES and h.i >= 0 and h.j >= 0)
    if kept is None:
        return got
    kept[key] = got
    while len(kept) > 4:
        kept.popitem(last=False)
    return got


def leave_set(texts, his, set_pinned, ptxas, arch):
    """The records of a fill of ``texts``/``his`` that are ptxas's own, in fill rows, as
    generate_barriers' ``leave_records`` takes them; empty when there are none."""
    ptexts, phis, _paddrs, rows = ptxas
    own = own_records(ptxas, arch)
    if not own:
        return frozenset()
    pn = len(ptexts)
    copies = collections.defaultdict(list)  # ptxas row -> its fill rows, in order (ktime's copies)
    kept = {}  # fill row -> its copy number, for the rows that are still ptxas's own
    for i, o in enumerate(rows):
        if o is None or not 0 <= o < pn:
            continue
        copies[o].append(i)
        if texts[i] != ptexts[o] or not set_pinned(i):
            continue
        fw, fr, ft = _keep.fields(his[i])
        pw, pr, pt = _keep.fields(phis[o])
        if (fw, fr) != (pw, pr) or ft & pt != pt:
            continue
        kept[i] = len(copies[o]) - 1
    out = set()
    for rule, kind, c, p, reg in own:
        fcs = [i for i in copies.get(c, ()) if i in kept]
        fps = [i for i in copies.get(p, ()) if i in kept]
        same = len(copies.get(c, ())) == len(copies.get(p, ()))
        for fc in fcs:
            for fp in fps:
                # each copy of a record pairs with the rows of its own copy
                if not same or kept[fc] == kept[fp]:
                    out.add((rule, kind, fc, fp, reg))
    return frozenset(out)
