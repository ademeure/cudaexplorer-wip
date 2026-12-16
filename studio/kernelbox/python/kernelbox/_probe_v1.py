"""The v1 dependency-map API: each probe yields one "how many outputs changed" count per (input,
dim), classified elementwise, full, local or none. Cheaper and flatter than probe.py's
structural v2, which re-exports every name here."""
from __future__ import annotations

import torch

# probe re-exports this module, so its names are looked up at call time to
# dodge the partial-init race.


def _element_positions(shape):
    """Up to 8 index tuples: the origin, the far corner, the center and center + 1 on the last
    dim, and one-hot far corners per dim. 0-dim tensors get [()]."""
    ndim = len(shape)
    if ndim == 0:
        return [()]
    if any(s == 0 for s in shape):
        return []

    positions = set()

    origin = tuple(0 for _ in shape)
    positions.add(origin)

    far = tuple(s - 1 for s in shape)
    positions.add(far)

    center = tuple(s // 2 for s in shape)
    positions.add(center)

    if shape[-1] > 1:
        center1 = center[:-1] + (min(center[-1] + 1, shape[-1] - 1),)
        positions.add(center1)

    for d in range(ndim):
        idx = tuple(shape[d] - 1 if d == i else 0 for i in range(ndim))
        positions.add(idx)

    return sorted(positions)[:8]


def probe_elements(baseline_inputs):
    """Yield ``(label, inputs)`` with one element at a corner or the center set to a sentinel,
    catching cross-dim interactions slices miss (conv2d's H and W). Labels are
    ``i{inp}_e{flat_idx}_{sentinel}``."""
    if not baseline_inputs:
        return
    if not isinstance(baseline_inputs, (list, tuple)):
        return

    from . import probe as _probe  # lazy: circular import
    for inp_idx, inp in enumerate(baseline_inputs):
        if not inp.is_floating_point():
            continue
        if inp.numel() == 0:
            continue
        for pos in _element_positions(inp.shape):
            for sentinel in _probe.SENTINELS:
                pos_str = 'x'.join(str(p) for p in pos) if pos else "scalar"
                label = f"i{inp_idx}_e{pos_str}_{_probe._sname(sentinel)}"
                modified = [t.clone() for t in baseline_inputs]
                modified[inp_idx][pos] = sentinel
                yield label, modified


def affected_mask(baseline_out, probe_out):
    """True where the probe changed the output: a NaN that stays is unchanged, one that
    appears or disappears is a change."""
    base_nan = baseline_out.isnan()
    probe_nan = probe_out.isnan()
    became_nan = probe_nan & ~base_nan
    lost_nan = base_nan & ~probe_nan
    both_finite = ~base_nan & ~probe_nan
    value_changed = both_finite & (baseline_out != probe_out)
    return became_nan | lost_nan | value_changed


def _parse_label(label):
    """Parse 'i0_d1_p5_nan' -> (inp_idx=0, dim=1, pos=5, sentinel='nan')."""
    parts = label.split("_")
    return int(parts[0][1:]), int(parts[1][1:]), int(parts[2][1:]), parts[3]


def map_dependencies(aten_fn, baseline_inputs, baseline_outputs=None):
    """Probe an aten op for input -> output dependencies: ``{(inp_idx, dim): {"pattern",
    "counts": {pos: n}}}`` with patterns elementwise, full, local or none."""
    from . import probe as _probe  # lazy: circular import
    if baseline_outputs is None:
        baseline_outputs = aten_fn(baseline_inputs)
    if not isinstance(baseline_outputs, (list, tuple)):
        baseline_outputs = [baseline_outputs]

    total_out_elems = sum(o.numel() for o in baseline_outputs
                          if isinstance(o, torch.Tensor))
    if total_out_elems == 0:
        return {}

    # (inp_idx, dim) -> {pos: max affected across sentinels}
    grouped = {}

    for label, modified in _probe.probe_inputs(baseline_inputs):
        inp_idx, dim, pos, sname = _parse_label(label)

        probe_outputs = aten_fn(modified)
        if not isinstance(probe_outputs, (list, tuple)):
            probe_outputs = [probe_outputs]

        n_affected = 0
        for base_out, probe_out in zip(baseline_outputs, probe_outputs):
            if not isinstance(base_out, torch.Tensor):
                continue
            mask = affected_mask(base_out.float(), probe_out.float())
            n_affected += mask.sum().item()

        key = (inp_idx, dim)
        if key not in grouped:
            grouped[key] = {}
        grouped[key][pos] = max(grouped[key].get(pos, 0), n_affected)

    result = {}
    for key, counts in grouped.items():
        inp_idx, dim = key
        L = baseline_inputs[inp_idx].shape[dim]
        result[key] = _classify_dim(counts, L, total_out_elems)

    return result


def _classify_dim(counts, dim_len, total_out_elems):
    """One dim's pattern from ``{pos: n_affected}``: none (unused), full (a reduction),
    elementwise (~total_out / dim_len each) or local (windowed, tiled, in between)."""
    info = {"counts": dict(counts)}
    values = list(counts.values())

    if not values or all(v == 0 for v in values):
        info["pattern"] = "none"
        return info

    if all(v >= total_out_elems for v in values):
        info["pattern"] = "full"
        return info

    expected_per = total_out_elems / dim_len if dim_len > 0 else 0
    if (expected_per > 0
            and all(abs(v - expected_per) / max(expected_per, 1) < 0.1
                    for v in values)):
        info["pattern"] = "elementwise"
        return info

    info["pattern"] = "local"
    return info


def format_depmap(depmap, input_shapes):
    """A dependency map as a compact string."""
    lines = []
    for (inp_idx, dim), info in sorted(depmap.items()):
        shape = input_shapes[inp_idx]
        tag = info["pattern"]
        counts = info.get("counts", {})
        extra = ""
        if tag == "full":
            extra = " (contraction/reduction)"
        elif tag == "local":
            vals = sorted(counts.values())
            extra = f" (affected: {vals[0]}-{vals[-1]})" if vals else ""
        lines.append(
            f"  input[{inp_idx}] dim {dim} (size {shape[dim]}): {tag}{extra}")
    return "\n".join(lines) if lines else "  (no float inputs)"
