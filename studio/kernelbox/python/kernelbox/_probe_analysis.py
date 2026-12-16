"""Mask descriptors and axis-correspondence classifiers for probe.py's structural analysis,
which re-exports every name (tests reach ``probe._axis_descriptor`` and friends)."""
from __future__ import annotations


def _axis_scan_positions(shape):
    """(pos, tag) probes, each moving the input along exactly one axis from the origin, at
    {1, L//4, L//2, 3L//4, L-1}: enough points to tell identity, offset and local windows
    from held-constant covariance."""
    if not shape:
        return [((), "origin")]
    base = tuple(0 for _ in shape)
    positions = [(base, "origin")]
    for d, L in enumerate(shape):
        if L <= 1:
            continue
        scan_vals = {L - 1}
        if L >= 3:
            scan_vals.add(1)
        if L >= 4:
            scan_vals.add(L // 2)
        if L >= 6:
            scan_vals.add(L // 4)
            scan_vals.add(3 * L // 4)
        for v in sorted(scan_vals):
            p = list(base)
            p[d] = v
            positions.append((tuple(p), f"d{d}={v}"))
    return positions


def _slice_scan_positions(L):
    """Slice positions along a dim of length L: every one for L <= 64 (fixture-indexed select or
    narrow can be active anywhere), else a stride of L/20 plus the boundaries."""
    if L <= 0:
        return []
    if L <= 64:
        return list(range(L))
    step = max(1, L // 20)
    positions = set(range(0, L, step))
    positions.update([0, 1, L // 4, L // 2, 3 * L // 4, L - 2, L - 1])
    return sorted(p for p in positions if 0 <= p < L)


def _axis_descriptor(mask, axis):
    """The projection of a bool mask onto one axis: ("empty",), ("full",), ("singleton", p),
    ("range", lo, hi) or ("sparse", (p1, p2, ...))."""
    L = mask.shape[axis]
    if L == 0:
        return ("empty",)
    other = tuple(a for a in range(mask.ndim) if a != axis)
    collapsed = mask.any(dim=other) if other else mask
    positions = collapsed.nonzero(as_tuple=False).flatten().tolist()
    if not positions:
        return ("empty",)
    if len(positions) == L:
        return ("full",)
    if len(positions) == 1:
        return ("singleton", positions[0])
    if positions[-1] - positions[0] + 1 == len(positions):
        return ("range", positions[0], positions[-1])
    return ("sparse", tuple(positions))


def _mask_descriptor(mask):
    """Per-axis descriptors, None for an empty mask, [] for a non-empty 0-dim one."""
    if mask is None or mask.numel() == 0:
        return None
    if not bool(mask.any().item()):
        return None
    if mask.ndim == 0:
        return []
    return [_axis_descriptor(mask, a) for a in range(mask.ndim)]


_MIN_SAMPLES_FOR_PATTERN = 3


def _classify_positional(non_empty, p_vals):
    """The positional tail shared by both classifiers (range, singleton+range, sparse), one copy
    so their constant-center and locality tests stay identical. A local window shifts with the
    input; drift up to the window width is allowed (valid conv clips edge windows), and a center
    that never moves is covariant."""
    if all(d[0] == "range" for _, d in non_empty):
        widths = [d[2] - d[1] + 1 for _, d in non_empty]
        centers = [(d[1] + d[2]) / 2 for _, d in non_empty]
        deltas = [c - p for c, p in zip(centers, p_vals)]
        delta_range = max(deltas) - min(deltas)
        max_width = max(widths)
        center_range = max(centers) - min(centers)
        if center_range < 1e-6:
            return ("covariant", int(round(centers[0])))
        if delta_range <= max_width:
            return ("local", max_width)
        return ("mixed",)

    if all(d[0] in ("singleton", "range") for _, d in non_empty):
        widths = [1 if d[0] == "singleton" else d[2] - d[1] + 1
                  for _, d in non_empty]
        pos_values = [
            d[1] if d[0] == "singleton" else (d[1] + d[2]) / 2
            for _, d in non_empty
        ]
        deltas = [q - p for q, p in zip(pos_values, p_vals)]
        delta_range = max(deltas) - min(deltas)
        pos_range = max(pos_values) - min(pos_values)
        max_width = max(widths)
        if pos_range < 1e-6:
            return ("covariant", int(round(pos_values[0])))
        if delta_range <= max_width:
            return ("local", max_width)
        return ("mixed",)

    if any(d[0] == "sparse" for _, d in non_empty):
        return ("sparse",)

    return ("mixed",)


def _classify_axis_pair(records, in_axis):
    """Classify one (in_axis, out_axis) pair from axis-scan ``records`` of (input position,
    descriptor): None (not driven), ("preserved",), ("preserved_offset", k), ("local", w),
    ("covariant", q) (constant output while the input moves, maybe driven by another axis:
    resolved later), ("sparse",) or ("mixed",). Patterns need ``_MIN_SAMPLES_FOR_PATTERN``
    non-empty records, so one lucky hit on gather or embedding is not "preserved_offset"."""
    non_empty = [(p, d) for p, d in records if d is not None and d[0] != "empty"]
    if not non_empty:
        return None

    if all(d[0] == "full" for _, d in non_empty):
        return None

    if len(non_empty) < _MIN_SAMPLES_FOR_PATTERN:
        # Too little data for a pattern; sparse is still detectable.
        if any(d[0] == "sparse" for _, d in non_empty):
            return ("sparse",)
        return None

    if all(d[0] == "singleton" for _, d in non_empty):
        p_vals = [p[in_axis] for p, _ in non_empty]
        q_vals = [d[1] for _, d in non_empty]
        if p_vals == q_vals:
            return ("preserved",)
        offsets = set(q - p for p, q in zip(p_vals, q_vals))
        if len(offsets) == 1:
            off = next(iter(offsets))
            return ("preserved",) if off == 0 else ("preserved_offset", off)
        if len(set(q_vals)) == 1:
            return ("covariant", q_vals[0])
        # Cyclic shift q = (p + shift) mod L (roll, fftshift), tried
        # against a few candidate L values.
        candidate_Ls = sorted({
            max(p_vals) + 1, max(q_vals) + 1,
            max(p_vals + q_vals) + 1,
        })
        for L in candidate_Ls:
            if L < 2:
                continue
            shifts = {((q - p) % L) for p, q in zip(p_vals, q_vals)}
            if len(shifts) == 1:
                shift = next(iter(shifts))
                if shift != 0:
                    # The shift as a signed offset.
                    if shift > L // 2:
                        return ("preserved_offset", shift - L)
                    return ("preserved_offset", shift)
        # Varying singletons: a stride (pool, upsample) or a random lookup
        # (gather); element probes cannot tell.
        return ("sparse",)

    return _classify_positional(
        non_empty, [p[in_axis] for p, _ in non_empty])


def _merge_descriptors(a, b):
    """Union two per-axis descriptors from disjoint probe sets."""
    if a is None:
        return b
    if b is None:
        return a
    if len(a) != len(b):
        return a  # shape mismatch shouldn't happen
    merged = []
    for da, db in zip(a, b):
        if da[0] == "empty":
            merged.append(db)
        elif db[0] == "empty":
            merged.append(da)
        elif da[0] == "full" or db[0] == "full":
            merged.append(("full",))
        else:
            pa = _desc_positions(da)
            pb = _desc_positions(db)
            pos = sorted(set(pa) | set(pb))
            if not pos:
                merged.append(("empty",))
            elif len(pos) == 1:
                merged.append(("singleton", pos[0]))
            elif pos[-1] - pos[0] + 1 == len(pos):
                merged.append(("range", pos[0], pos[-1]))
            else:
                merged.append(("sparse", tuple(pos)))
    return merged


def _desc_positions(d):
    if d[0] == "empty" or d[0] == "full":
        return []
    if d[0] == "singleton":
        return [d[1]]
    if d[0] == "range":
        return list(range(d[1], d[2] + 1))
    if d[0] == "sparse":
        return list(d[1])
    return []


def _classify_slice_records(records, in_axis):
    """:func:`_classify_axis_pair`'s grammar over slice probes (an int position along
    ``in_axis``, the whole slice perturbed). Fixture-indexed axes leave most records empty; the
    few active positions reveal an offset or an indexed fixture."""
    non_empty = [(p, d) for p, d in records if d is not None and d[0] != "empty"]
    if not non_empty:
        return None

    if all(d[0] == "full" for _, d in non_empty):
        return None

    if len(non_empty) < _MIN_SAMPLES_FOR_PATTERN:
        if any(d[0] == "sparse" for _, d in non_empty):
            return ("sparse",)
        return None

    if all(d[0] == "singleton" for _, d in non_empty):
        p_vals = [p for p, _ in non_empty]
        q_vals = [d[1] for _, d in non_empty]
        if p_vals == q_vals:
            return ("preserved",)
        offsets = set(q - p for p, q in zip(p_vals, q_vals))
        if len(offsets) == 1:
            off = next(iter(offsets))
            if off == 0:
                return ("preserved",)
            return ("preserved_offset", off)
        if len(set(q_vals)) == 1:
            return ("indexed", q_vals[0])
        # Slice probes show strides as monotonic q under p; random-index ops (gather, scatter,
        # index_select) are neither monotonic nor dense.
        pairs = sorted(zip(p_vals, q_vals))
        ps, qs = zip(*pairs)
        q_increasing = all(qs[i] <= qs[i + 1] for i in range(len(qs) - 1))
        q_decreasing = all(qs[i] >= qs[i + 1] for i in range(len(qs) - 1))
        # Pool-like ops hit at nearly every position; gather-like ones at few.
        density_threshold = 0.5
        density = (len(non_empty) / max(1, len(records)))
        if (q_increasing or q_decreasing) and density >= density_threshold:
            p_span = ps[-1] - ps[0] if ps[-1] != ps[0] else 1
            q_span = abs(qs[-1] - qs[0]) if qs[-1] != qs[0] else 1
            ratio = max(1, round(p_span / q_span))
            return ("local", int(ratio))
        return ("sparse",)

    return _classify_positional(non_empty, [p for p, _ in non_empty])


# Higher is more informative (_stronger_tag).
_TAG_STRENGTH = {
    "preserved": 5,
    "preserved_offset": 5,
    "local": 4,
    "covariant": 3,
    "indexed": 3,
    "sparse": 2,
    "mixed": 1,
}


def _stronger_tag(a, b):
    """The more informative of two tags; None is weakest and ties go
    to ``a``, the element probe."""
    if a is None:
        return b
    if b is None:
        return a
    sa = _TAG_STRENGTH.get(a[0], 0)
    sb = _TAG_STRENGTH.get(b[0], 0)
    return a if sa >= sb else b
