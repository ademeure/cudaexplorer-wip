"""Dependency probing and adversarial edge cases for aten ops.

Sentinels (nan, inf, -inf, 0, 1) are injected at positions [0, 1, L//2, L//2+1, L-1] of each
dimension of each float input: the kernel and the aten reference must agree on corners
random fuzzing rarely reaches (one inf in a reduction, a zero in a denominator), and
watching which outputs change recovers the structural dependency map without gradients.
:func:`probe_inputs` fills whole slices; ``probe_elements`` pokes single elements for
cross-dim interactions (conv2d's H and W)."""
from __future__ import annotations

import math
import os
import sys
import torch

SENTINELS = [float("nan"), float("inf"), float("-inf"), 0.0, 1.0]

_SNAMES = {0.0: "zero", 1.0: "one"}


def _clone_inputs(baseline_inputs):
    return [t.clone() if isinstance(t, torch.Tensor) else t
            for t in baseline_inputs]


def _sname(v):
    if v != v:
        return "nan"
    if v == float("inf"):
        return "inf"
    if v == float("-inf"):
        return "ninf"
    return _SNAMES.get(v, str(v))


def probe_positions(L):
    """[0, 1, L//2, L//2+1, L-1], deduplicated and sorted."""
    if L <= 0:
        return []
    pos = sorted(set([0, min(1, L - 1), L // 2,
                      min(L // 2 + 1, L - 1), L - 1]))
    return pos


def probe_inputs(baseline_inputs, specs=None):
    """Yield ``(label, inputs)`` with one dim-slice of one float input set to a sentinel; labels
    are ``i{inp}_d{dim}_p{pos}_{sentinel}``."""
    if not baseline_inputs:
        return
    if not isinstance(baseline_inputs, (list, tuple)):
        return

    specs = list(specs or ())
    for inp_idx, inp in enumerate(baseline_inputs):
        if not inp.is_floating_point():
            continue
        allowed = [
            sentinel for sentinel in SENTINELS
            if _sentinel_allowed(sentinel, _legal_spec(specs, inp_idx))
            and _sentinel_allowed(sentinel, _stable_spec(specs, inp_idx))
        ]
        if not allowed:
            continue
        if inp.ndim == 0:
            # A 0-dim float tensor has no dim to index: replace its value, as probe_elements does.
            for sentinel in allowed:
                label = f"i{inp_idx}_scalar_{_sname(sentinel)}"
                modified = [t.clone() for t in baseline_inputs]
                modified[inp_idx].fill_(sentinel)
                yield label, modified
            continue
        for dim in range(inp.ndim):
            L = inp.shape[dim]
            for pos in probe_positions(L):
                for sentinel in allowed:
                    label = f"i{inp_idx}_d{dim}_p{pos}_{_sname(sentinel)}"
                    modified = [t.clone() for t in baseline_inputs]
                    modified[inp_idx].select(dim, pos).fill_(sentinel)
                    yield label, modified


def _legal_spec(specs, input_idx):
    if not specs or input_idx >= len(specs):
        return None
    return getattr(specs[input_idx], "legal", None)


def _stable_spec(specs, input_idx):
    if not specs or input_idx >= len(specs):
        return None
    return getattr(specs[input_idx], "stable", None)


def _sentinel_allowed(value, spec):
    if spec is None or getattr(spec, "kind", "any") == "any":
        return True
    value_f = float(value)
    if getattr(spec, "finite", None) and not math.isfinite(value_f):
        return False
    if getattr(spec, "no_nan", None) and math.isnan(value_f):
        return False
    vmin = getattr(spec, "min", None)
    if vmin is not None and math.isfinite(value_f) and value_f < float(vmin):
        return False
    vmax = getattr(spec, "max", None)
    if vmax is not None and math.isfinite(value_f) and value_f > float(vmax):
        return False
    amax = getattr(spec, "amax", None)
    if amax is not None and math.isfinite(value_f) and abs(value_f) > float(amax):
        return False
    amin = getattr(spec, "amin", None)
    if amin is not None and math.isfinite(value_f) and abs(value_f) < float(amin):
        return False
    return True


# The v1 dependency-map API lives in _probe_v1.py, re-exported for iterate.py and tests.
from ._probe_v1 import (  # noqa: F401  (re-export)
    _classify_dim,
    _element_positions,
    _parse_label,
    affected_mask,
    format_depmap,
    map_dependencies,
    probe_elements,
)


# Structural axis correspondence (v2). The v1 API counts affected outputs per (input, dim), which
# hides which outputs changed (mm's preserved axes read as elementwise). v2 keeps the affected
# masks of element probes at controlled positions and classifies each (input axis, output axis)
# pair as preserved, local(w), reduced, indexed or unused; contracted pairs (mm's K) match reduced
# axes of equal size across inputs.


# Re-exported for tests that reach probe._axis_descriptor and friends.
from ._probe_analysis import (  # noqa: F401  (re-export)
    _MIN_SAMPLES_FOR_PATTERN,
    _TAG_STRENGTH,
    _axis_descriptor,
    _axis_scan_positions,
    _classify_axis_pair,
    _classify_slice_records,
    _desc_positions,
    _mask_descriptor,
    _merge_descriptors,
    _slice_scan_positions,
    _stronger_tag,
)


# Exceptions the probe helpers swallowed, for before/after snapshots. Single-threaded only
# (scripts/run_depmap.py walks the registry sequentially); concurrent use needs a lock.
_PROBE_FAILURE_COUNT = 0


# KBOX_PROBE_DEBUG=1 logs swallowed failures; off by default, since ops like div break thousands of
# times on legitimate inf/0 sentinels.
_PROBE_DEBUG = os.environ.get("KBOX_PROBE_DEBUG", "") not in ("", "0")


def _log_probe_failure(where, exc):
    """Log a swallowed probe failure under ``[probe]`` when KBOX_PROBE_DEBUG is set."""
    if not _PROBE_DEBUG:
        return
    print(f"[probe] {where} swallowed {type(exc).__name__}: {exc}",
          file=sys.stderr, flush=True)


def probe_failure_count():
    return _PROBE_FAILURE_COUNT


def reset_probe_failure_count():
    global _PROBE_FAILURE_COUNT
    _PROBE_FAILURE_COUNT = 0


def _probe_at_position(aten_fn, baseline_inputs, baseline_outputs, inp_idx, pos):
    """Union of the affected masks of every sentinel at one (input, element) position, one mask
    per output (None for non-tensors). Failing sentinel runs are counted, not raised."""
    global _PROBE_FAILURE_COUNT
    union_masks = [None] * len(baseline_outputs)
    for sentinel in SENTINELS:
        modified = _clone_inputs(baseline_inputs)
        if pos == ():
            modified[inp_idx].fill_(sentinel)
        else:
            modified[inp_idx][pos] = sentinel
        # Broad on purpose: aten_fn is opaque and sentinels legitimately break preconditions
        # (division by 0, cholesky of a non-PD matrix).
        try:
            probe_out = aten_fn(modified)
        except Exception as exc:  # broad by design (see above)
            _PROBE_FAILURE_COUNT += 1
            _log_probe_failure("_probe_at_position/aten_fn", exc)
            continue
        if not isinstance(probe_out, (list, tuple)):
            probe_out = [probe_out]
        for o_idx, bo in enumerate(baseline_outputs):
            if o_idx >= len(probe_out):
                continue
            po = probe_out[o_idx]
            if not isinstance(bo, torch.Tensor) or not isinstance(po, torch.Tensor):
                continue
            # Our own affected_mask: only RuntimeError and TypeError are plausible.
            try:
                m = affected_mask(bo.float(), po.float())
            except (RuntimeError, TypeError) as exc:
                _PROBE_FAILURE_COUNT += 1
                _log_probe_failure(
                    "_probe_at_position/affected_mask", exc)
                continue
            if union_masks[o_idx] is None:
                union_masks[o_idx] = m
            else:
                union_masks[o_idx] = union_masks[o_idx] | m
    return union_masks


def _probe_slice(aten_fn, baseline_inputs, baseline_outputs, inp_idx, dim, pos):
    """The same with a whole (dim, pos) slice filled."""
    global _PROBE_FAILURE_COUNT
    union = [None] * len(baseline_outputs)
    for sentinel in SENTINELS:
        modified = _clone_inputs(baseline_inputs)
        modified[inp_idx].select(dim, pos).fill_(sentinel)
        try:
            probe_out = aten_fn(modified)
        except Exception as exc:  # broad by design (see above)
            _PROBE_FAILURE_COUNT += 1
            _log_probe_failure("_probe_slice/aten_fn", exc)
            continue
        if not isinstance(probe_out, (list, tuple)):
            probe_out = [probe_out]
        for o_idx, bo in enumerate(baseline_outputs):
            if o_idx >= len(probe_out):
                continue
            po = probe_out[o_idx]
            if not isinstance(bo, torch.Tensor) or not isinstance(po, torch.Tensor):
                continue
            try:
                m = affected_mask(bo.float(), po.float())
            except (RuntimeError, TypeError) as exc:
                _PROBE_FAILURE_COUNT += 1
                _log_probe_failure(
                    "_probe_slice/affected_mask", exc)
                continue
            union[o_idx] = m if union[o_idx] is None else (union[o_idx] | m)
    return union


def probe_op_structural(aten_fn, baseline_inputs, baseline_outputs=None):
    """Axis-scan element probes plus slice probes, keeping real output shapes and full
    masks. Slice probes (~10 positions per dim) catch fixture-indexed axes (select,
    narrow) that element probes miss."""
    if baseline_outputs is None:
        clone_inputs = _clone_inputs(baseline_inputs)
        baseline_outputs = aten_fn(clone_inputs)
    if not isinstance(baseline_outputs, (list, tuple)):
        baseline_outputs = [baseline_outputs]
    baseline_outputs = list(baseline_outputs)

    inputs_meta = []
    for i, t in enumerate(baseline_inputs):
        if isinstance(t, torch.Tensor):
            inputs_meta.append({
                "idx": i,
                "shape": tuple(t.shape),
                "dtype": str(t.dtype).replace("torch.", ""),
                "ndim": t.ndim,
                "is_float": t.is_floating_point(),
                "is_int": (not t.is_floating_point()) and t.dtype != torch.bool,
                "numel": t.numel(),
            })
        else:
            inputs_meta.append({
                "idx": i, "shape": None,
                "dtype": type(t).__name__, "ndim": 0,
                "is_float": False, "is_int": False, "numel": 0,
            })

    outputs_meta = []
    for i, o in enumerate(baseline_outputs):
        if isinstance(o, torch.Tensor):
            outputs_meta.append({
                "idx": i,
                "shape": tuple(o.shape),
                "dtype": str(o.dtype).replace("torch.", ""),
                "ndim": o.ndim,
                "numel": o.numel(),
            })
        else:
            outputs_meta.append({
                "idx": i, "shape": None,
                "dtype": type(o).__name__, "ndim": 0, "numel": 0,
            })

    element_probes = []
    slice_probes = []
    for im in inputs_meta:
        if not im["is_float"] or im["numel"] == 0:
            continue
        inp_idx = im["idx"]
        for pos, tag in _axis_scan_positions(im["shape"]):
            union_masks = _probe_at_position(
                aten_fn, baseline_inputs, baseline_outputs, inp_idx, pos)
            descriptors = [_mask_descriptor(m) for m in union_masks]
            counts = [int(m.sum().item()) if m is not None else 0
                      for m in union_masks]
            element_probes.append({
                "input_idx": inp_idx,
                "position": pos,
                "tag": tag,
                "mask_descriptors": descriptors,
                "affected_counts": counts,
            })
        for dim, L in enumerate(im["shape"]):
            for pos in _slice_scan_positions(L):
                union_masks = _probe_slice(
                    aten_fn, baseline_inputs, baseline_outputs,
                    inp_idx, dim, pos)
                descriptors = [_mask_descriptor(m) for m in union_masks]
                counts = [int(m.sum().item()) if m is not None else 0
                          for m in union_masks]
                slice_probes.append({
                    "input_idx": inp_idx,
                    "dim": dim,
                    "position": pos,
                    "mask_descriptors": descriptors,
                    "affected_counts": counts,
                })

    return {
        "inputs": inputs_meta,
        "outputs": outputs_meta,
        "element_probes": element_probes,
        "slice_probes": slice_probes,
    }



def analyze_axis_correspondences(probe_data):
    """Per-input-axis structural classification from :func:`probe_op_structural` data.

    Element tags per (in_axis, out_axis), gaps filled from slice probes, drivers (preserved
    or local) found per output axis, covariant tags resolved against them, and the strongest
    tag kept per input axis: preserved, local, indexed, reduced, sparse, unused, mixed,
    not_probed or inert. Returns ``per_input_axis``, ``contracted_pairs``,
    ``out_axis_sources`` and ``any_output_affected``."""
    inputs = probe_data["inputs"]
    outputs = probe_data["outputs"]
    element_probes = probe_data.get("element_probes", [])
    slice_probes = probe_data.get("slice_probes", [])

    any_output_affected = {im["idx"]: False for im in inputs}

    slice_by_axis = {}
    for sp in slice_probes:
        key = (sp["input_idx"], sp["dim"])
        slice_by_axis.setdefault(key, []).append(sp)
        if any(c > 0 for c in sp["affected_counts"]):
            any_output_affected[sp["input_idx"]] = True

    # Which positions along the axis affected anything: a fixture index is active at one only.
    slice_active_positions = {}
    for (in_idx, in_axis), sps in slice_by_axis.items():
        for sp in sps:
            total = sum(sp["affected_counts"])
            if total > 0:
                slice_active_positions.setdefault(
                    (in_idx, in_axis), []).append(sp["position"])

    # Pass 1: classify each pair from element and slice probes, the stronger tag winning.
    pair_raw = {}

    for im in inputs:
        if not im["is_float"] or im["numel"] == 0:
            continue
        in_idx = im["idx"]
        my_probes = [p for p in element_probes if p["input_idx"] == in_idx]
        if any(any(c > 0 for c in p["affected_counts"]) for p in my_probes):
            any_output_affected[in_idx] = True

        for in_axis in range(im["ndim"]):
            relevant = [p for p in my_probes
                        if p["tag"] == "origin"
                        or p["tag"].startswith(f"d{in_axis}=")]
            my_slices = slice_by_axis.get((in_idx, in_axis), [])

            for om in outputs:
                if om["ndim"] == 0:
                    continue
                out_idx = om["idx"]
                for out_axis in range(om["ndim"]):
                    el_records = []
                    for p in relevant:
                        descs = p.get("mask_descriptors") or []
                        if out_idx >= len(descs) or descs[out_idx] is None:
                            continue
                        el_records.append(
                            (p["position"], descs[out_idx][out_axis]))
                    el_tag = _classify_axis_pair(el_records, in_axis)

                    sl_records = []
                    for sp in my_slices:
                        descs = sp.get("mask_descriptors") or []
                        if out_idx >= len(descs) or descs[out_idx] is None:
                            continue
                        sl_records.append(
                            (sp["position"], descs[out_idx][out_axis]))
                    sl_tag = _classify_slice_records(sl_records, in_axis)

                    tag = _stronger_tag(el_tag, sl_tag)
                    if tag is not None:
                        pair_raw[(in_idx, in_axis, out_idx, out_axis)] = tag

    # Pass 2: drivers per output axis.
    drivers = {}
    for key, tag in pair_raw.items():
        in_idx, in_axis, out_idx, out_axis = key
        if tag[0] in ("preserved", "preserved_offset", "local"):
            drivers.setdefault((out_idx, out_axis), []).append((in_idx, in_axis))

    # Pass 3: resolve covariant tags.
    pair_final = {}
    reduced_into = {}
    for key, tag in pair_raw.items():
        in_idx, in_axis, out_idx, out_axis = key
        if tag[0] == "covariant":
            if (out_idx, out_axis) in drivers:
                reduced_into.setdefault((in_idx, in_axis), set()).add(
                    (out_idx, out_axis))
            else:
                pair_final[key] = ("indexed", tag[1])
        else:
            pair_final[key] = tag

    # Pass 4: per-input-axis summary.
    per_input_axis = {}
    for im in inputs:
        if im["shape"] is None:
            continue
        in_idx = im["idx"]
        if not im["is_float"] or im["numel"] == 0:
            for in_axis in range(im["ndim"]):
                per_input_axis[(in_idx, in_axis)] = {
                    "size": im["shape"][in_axis],
                    "kind": "not_probed",
                    "targets": [],
                    "reduced_into": [],
                    "active_positions": None,
                }
            continue

        for in_axis in range(im["ndim"]):
            axis_size = im["shape"][in_axis]
            targets = []
            for (ii, ia, oi, oa), tag in pair_final.items():
                if ii != in_idx or ia != in_axis:
                    continue
                if tag[0] == "preserved":
                    targets.append({"out_idx": oi, "out_axis": oa,
                                    "kind": "preserved"})
                elif tag[0] == "preserved_offset":
                    targets.append({"out_idx": oi, "out_axis": oa,
                                    "kind": "preserved", "offset": tag[1]})
                elif tag[0] == "local":
                    targets.append({"out_idx": oi, "out_axis": oa,
                                    "kind": "local", "window": tag[1]})
                elif tag[0] == "indexed":
                    targets.append({"out_idx": oi, "out_axis": oa,
                                    "kind": "indexed", "at": tag[1]})
                elif tag[0] == "sparse":
                    targets.append({"out_idx": oi, "out_axis": oa,
                                    "kind": "sparse"})
                elif tag[0] == "mixed":
                    targets.append({"out_idx": oi, "out_axis": oa,
                                    "kind": "mixed"})

            red_set = sorted(reduced_into.get((in_idx, in_axis), set()))

            active_positions = slice_active_positions.get(
                (in_idx, in_axis))
            sampled_positions = {
                sp["position"]
                for sp in slice_by_axis.get((in_idx, in_axis), [])
            }

            # This axis's own probes, not the input's: another axis's activity
            # is no reason to say reduced.
            this_axis_active = False
            for sp in slice_by_axis.get((in_idx, in_axis), []):
                if sum(sp["affected_counts"]) > 0:
                    this_axis_active = True
                    break
            if not this_axis_active:
                for p in element_probes:
                    if (p["input_idx"] == in_idx
                            and (p["tag"] == "origin"
                                 or p["tag"].startswith(f"d{in_axis}="))
                            and any(c > 0 for c in p["affected_counts"])):
                        this_axis_active = True
                        break

            # Scalar outputs have no axes: any affecting float axis is reduced.
            all_outputs_scalar = all(om["ndim"] == 0 for om in outputs)

            kinds = {t["kind"] for t in targets}
            if "preserved" in kinds:
                kind = "preserved"
            elif "local" in kinds:
                kind = "local"
            elif "indexed" in kinds:
                kind = "indexed"
            elif "sparse" in kinds:
                kind = "sparse"
            elif red_set:
                kind = "reduced"
            elif axis_size == 1:
                # A size-1 axis cannot be scanned; a key op showing inert
                # has a fixture forcing size 1.
                kind = "inert"
            elif all_outputs_scalar and this_axis_active:
                kind = "reduced"
            elif (active_positions and sampled_positions
                  and len(set(active_positions)) < len(sampled_positions)):
                kind = "indexed"
            elif this_axis_active:
                kind = "reduced"
            else:
                kind = "unused"

            per_input_axis[(in_idx, in_axis)] = {
                "size": axis_size,
                "kind": kind,
                "targets": targets,
                "reduced_into": red_set,
                "active_positions": active_positions,
            }

    # Contracted pairs: reduced axes of equal size on different inputs (mm's K).
    reduced = [(k, v) for k, v in per_input_axis.items() if v["kind"] == "reduced"]
    used = set()
    contracted_pairs = []
    for i, (a_key, a_val) in enumerate(reduced):
        if a_key in used:
            continue
        for b_key, b_val in reduced[i + 1:]:
            if b_key in used or b_key[0] == a_key[0]:
                continue
            if b_val["size"] == a_val["size"]:
                contracted_pairs.append((a_key, b_key))
                used.add(a_key)
                used.add(b_key)
                break

    out_axis_sources = {}
    for key, v in per_input_axis.items():
        in_idx, in_axis = key
        for t in v["targets"]:
            if t.get("out_axis") is None:
                continue
            if t["kind"] not in ("preserved", "local"):
                continue
            out_axis_sources.setdefault(
                (t["out_idx"], t["out_axis"]), []
            ).append((in_idx, in_axis, t["kind"], t))

    return {
        "per_input_axis": per_input_axis,
        "contracted_pairs": contracted_pairs,
        "out_axis_sources": out_axis_sources,
        "any_output_affected": any_output_affected,
    }
