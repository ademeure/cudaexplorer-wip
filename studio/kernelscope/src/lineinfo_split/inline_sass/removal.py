"""Plan proof-selected deletes on the same junction rules the recipe executes."""
from __future__ import annotations

from dataclasses import replace
import itertools
import re
from rsi_core import ctrl
from rsi_core.sass_text import PCREL_RE, never_transfers


def layout(rows_fn, regions, *, kernel_entry=False):
    """Replay region seams before judging deletes, including waits inherited by compiler rows."""
    from .patch import _kbox
    from .matcher import _branch_target, _root, _split_row
    se = _kbox()
    replaced = {r for lo, hi in regions for r in range(lo, hi + 1)}
    targets = set(rows_fn.labels.values()) - replaced
    out = [(r, se.FoldRow(rows_fn.ics[r], text, r, origin=rows_fn.origin(r), target=r in targets))
           for r, text in enumerate(rows_fn.texts)]
    for (lo, hi), spec in sorted(regions.items(), reverse=True):
        bound = spec['rows'] if isinstance(spec, dict) else spec
        seam = spec.get('seam_waits', True) if isinstance(spec, dict) else True
        start = next(i for i, (r, row) in enumerate(out) if r == lo and not row.person)
        end = next(i for i, (r, row) in enumerate(out) if r == hi and not row.person)
        new = []
        for row in bound:
            text, c = str(row['sass']), row.get('control')
            # an sb_only row (an S- span) carries only its scoreboards: its stall is the scheduler's, as a SCHED
            # row's is, so it takes the placeholder the recipe gives it (stall 1, yield 1, edits_region), and the
            # SCHED mark with PIN_BAR, which keeps the fold off its barrier indices (junction.rederived_indices)
            sb_only = bool(row.get('sb_only'))
            sched = c is None or sb_only
            word = (int(str(row['word']), 16) if row.get('word') is not None else
                    ctrl.pack({'stall': 1 if sched else int(c['stall']),
                               'yield': int(sb_only) if sched else int(c.get('yield', 1)),
                               'wbar': int(c.get('wr_barrier', 7)) if c else 7,
                               'rbar': int(c.get('rd_barrier', 7)) if c else 7,
                               'wait': int(c.get('wait_mask', 0)) if c else 0,
                               'reuse': 1 if '.reuse' in text else 0}))
            new.append((hi, se.FoldRow(word, text, person=True,
                                      attrs=('RAW=lock' if row.get('word') is not None else
                                             'SCHED,PIN_BAR' if sb_only else 'SCHED' if sched else ''))))
        entry_join = any(
            not lo <= i <= hi and re.search(r'\bBSSY(?:\.|\s)', text)
            and _branch_target(text, rows_fn) == lo
            for i, text in enumerate(rows_fn.texts))
        # the kernel's own branches the matcher kept to the region's first row land there too
        entered = bool(spec.get('entry_branches')) if isinstance(spec, dict) else False
        if entry_join or entered:
            # Match replace_region's retained landing before the authored body: a BSSY's join or a kept
            # branch lands on a NOP, or on the region's own first-row YIELD when a branch enters there.
            guard, op, _ops = _split_row(rows_fn.texts[lo])
            head = rows_fn.texts[lo].strip() if entered and guard is None and _root(op) == 'YIELD' else 'NOP'
            new.insert(0, (lo, se.FoldRow(ctrl.legality_ctrl(), head,
                                         attrs='SCHED', origin=rows_fn.origin(lo), target=True)))
        waits = 0
        for _anchor, row in out[start:end + 1]:
            waits |= ctrl.get(row.word, 'wait') if row.word is not None else 0x3f
        if not seam:
            if new:
                # replace_region marks a dropped seam NOSEAM (sassedit rederived_indices reads it)
                anchor, first = new[0]
                new[0] = (anchor, replace(first, attrs=first.attrs + ',NOSEAM'))
            waits = 0
        if kernel_entry:
            # a surviving row's SET keeps a wait: the scan stops once every waited index has one
            setters = 0
            for _anchor, row in itertools.chain(new, itertools.islice(out, start),
                                                itertools.islice(out, end + 1, None)):
                if setters & waits == waits:
                    break
                setters |= row.sets
            waits &= setters
        receiver = se.wait_receiver([row for _anchor, row in new + out[end + 1:]])
        if waits and receiver is not None and not receiver.raw:
            changed = replace(receiver, word=ctrl.put(receiver.word, 'wait',
                                                      ctrl.get(receiver.word, 'wait') | waits))
            new = [(r, changed if row is receiver else row) for r, row in new]
            out[end + 1:] = [(r, changed if row is receiver else row) for r, row in out[end + 1:]]
        out[start:end + 1] = new
    extra_targets = set()
    for i, (_anchor, row) in enumerate(out):
        if row.person:
            branch = PCREL_RE.match(row.text)
            if branch is not None and not never_transfers(row.text):
                try:
                    extra_targets.add(i + int(branch.group('target'), 0) // 16)
                except ValueError as exc:
                    raise ValueError(f'unresolved bound branch target: {row.text}') from exc
    return [(anchor, replace(row, index=i, target=row.target or i in extra_targets))
            for i, (anchor, row) in enumerate(out)]


def plan_folds(rows_fn, regions, gone, windows=(), *, kernel_entry=False):
    """Return kept original rows, maximal runs, and one junction per folded run.

    The folds are structural: apply-project settles each junction's stall on the filled program
    (kerneltools sassedit/junction.py), so a junction here names only its rows and its predecessor.
    Kept rows are fed back to both deadness proofs by the caller. No rejected fold mutates its inputs.

    In a forced build a run whose predecessor is a row the author pinned (a full span or a bare {Sn}) is kept: the fold would give that
    row the run's stall and settle it to what the next row needs, changing a span force ships as written
    (item 4), while the kept run holds the compiler's own spacing at the seam.
    """
    from .patch import _kbox
    from . import force as _force
    se = _kbox()
    f = _force.current()
    forced = f is not None and bool(f.build or f.blocks)
    items = layout(rows_fn, regions, kernel_entry=kernel_entry)
    original = {row.index: r for r, row in items}
    selected = {row.index for r, row in items if r in gone}
    counted = se.counted_indices([row.text for _anchor, row in items])
    # where the fill cannot pad, a fold carries a stall past 15 itself (sassedit junction.bakes_addresses)
    carry = se.bakes_addresses([row.text for _anchor, row in items])
    # the recipe's delete moves on only the waits whose index the fill keeps
    carry_mask = 0x3F & ~se.rederived_indices([row for _anchor, row in items if row.index not in selected],
                                              kernel_entry=kernel_entry)
    setters = 0
    for _r, row in items:
        if row.index not in selected:
            setters |= row.sets
    groups = []
    for i, (_r, row) in enumerate(items):
        if row.index not in selected:
            continue
        if groups and groups[-1][-1] == i - 1:
            groups[-1].append(i)
        else:
            groups.append([i])
    keeps, runs, junctions = {}, [], []
    current = [row for _r, row in items]
    for group in reversed(groups):
        a, b = group[0], group[-1]
        run = current[a:b + 1]
        originals = [original[r.index] for r in run]
        live = None
        branch = False
        for w in windows:
            if any(w.lo < r < w.hi for r in originals):
                live = 0
                branch = any(w.lo < anchor <= max(originals) and row.target and i <= a
                             for i, (anchor, row) in enumerate(items))
                # Bound blocks inside the window are surviving setters too.
                for i, (anchor, row) in enumerate(items):
                    if w.lo < anchor < min(originals) and row.index not in selected:
                        live |= current[i].sets
                break
        pred = current[a - 1] if a else None
        if forced and pred is not None and pred.person and not set(pred.attrs.split(',')) - {'', 'NOSEAM'}:
            # a bound row with its own control: not SCHED (the fill's) nor RAW (a raw word, kept anyway). A
            # dropped seam's NOSEAM (layout above) leaves it pinned: a single-row bare {Sn} block gets one under
            # sb_scope="program", and a bare span keeps its stall as a full span does
            keeps.update({r: "a forced build ships the pinned row before it as written, so the run keeps "
                             "the compiler's spacing at the seam" for r in originals})
            continue
        folded = se.fold_run(pred, run,
                             current[b + 1] if b + 1 < len(current) else None,
                             before=[r for r in current[:a] if r.index not in selected],
                             following=[r for r in current[b + 1:] if r.index not in selected],
                             kernel_entry=kernel_entry, surviving_setters=setters,
                             counted=counted, window_live=live, window_branch=branch,
                             clear_sets=True, carry=carry, carry_mask=carry_mask)
        if folded.keep:
            keeps.update({r: folded.keep for r in originals})
            continue
        for i, row in folded.updates.items():
            current[i] = row
        runs.append(originals)
        junctions.append({'rows': originals,
                          'predecessor': original[current[a - 1].index] if a else None})
    return keeps, runs, junctions
