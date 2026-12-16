"""Per-case tolerances and NaN-aware output validation: NaN positions and infinity signs must
match, finite elements meet atol/rtol."""
from __future__ import annotations

import torch

from ._numscope_hook import _align_pair
from ._verify import _common_float, _exact_diff


def resolve_case_tol(expected_result, seed, atol, fuzz_atol,
                      rtol=None, fuzz_rtol=None):
    """(test_expected, atol, rtol) from expected()'s return."""
    case_atol = fuzz_atol if seed == 0 else atol
    normal_rtol = atol if rtol is None else rtol
    adversarial_rtol = normal_rtol if fuzz_rtol is None else fuzz_rtol
    case_rtol = adversarial_rtol if seed == 0 else normal_rtol
    if (isinstance(expected_result, tuple)
            and len(expected_result) == 2
            and isinstance(expected_result[1], dict)):
        test_expected, tol_dict = expected_result
        case_atol = tol_dict.get("atol", case_atol)
        case_rtol = tol_dict.get("rtol", case_rtol)
    else:
        test_expected = expected_result
    return test_expected, case_atol, case_rtol


def _tol_for_output(value, idx: int, exp_f: torch.Tensor) -> torch.Tensor:
    if callable(value):
        value = value()
    if isinstance(value, (list, tuple)):
        if not value:
            value = 0.0
        else:
            value = value[idx] if idx < len(value) else value[-1]
    if isinstance(value, torch.Tensor):
        tol = value.detach().to(device=exp_f.device)
        if tol.shape != exp_f.shape:
            if tol.numel() == 1:
                tol = tol.reshape(()).expand_as(exp_f)
            elif tol.numel() >= exp_f.numel():
                tol = tol.flatten()[:exp_f.numel()].reshape(exp_f.shape)
            else:
                raise ValueError(
                    f"tolerance tensor for output[{idx}] is too small "
                    f"({tol.numel()} elements, expected {exp_f.numel()})")
        return tol
    return torch.full_like(exp_f, float(value))


def _base_tol(value):
    return getattr(value, "base", 0.0) if callable(value) else value


def verify_nan_aware(outputs, expected, atol=1e-5, rtol=1e-5):
    """Verify outputs vs expected with NaN-matching (NaN==NaN is correct)."""
    if isinstance(outputs, torch.Tensor):
        outputs = [outputs]
    if not isinstance(outputs, (list, tuple)):
        outputs = list(outputs)
    if isinstance(expected, torch.Tensor):
        expected = [expected]

    if len(outputs) != len(expected):
        return False, (f"output count mismatch: got {len(outputs)}, "
                       f"expected {len(expected)}")
    if callable(atol) or callable(rtol):
        ok, msg = verify_nan_aware(
            outputs, expected, atol=_base_tol(atol), rtol=_base_tol(rtol))
        if ok:
            return ok, msg
        return verify_nan_aware(
            outputs, expected,
            atol=atol() if callable(atol) else atol,
            rtol=rtol() if callable(rtol) else rtol)

    all_ok = True
    msgs = []
    for i, (out, exp) in enumerate(zip(outputs, expected)):
        if exp is None:
            msgs.append(f"output[{i}]: SKIP (expected None)")
            continue
        if out is None:
            all_ok = False
            msgs.append(f"output[{i}]: FAIL (actual None)")
            continue
        if out.is_complex() or exp.is_complex():
            all_ok = False
            msgs.append(f"output[{i}]: FAIL (complex values are not compared)")
            continue
        # Outputs are flat buffers of input numel: a flat output takes the reference's shape on
        # equal numel, other layouts compare in flat order, and a larger buffer is sliced (a
        # reduction's prefix); the message says which. Smaller is a real bug.
        prefix = ""
        if out.shape != exp.shape:
            if out.numel() == exp.numel():
                out, exp = _align_pair(out, exp)
                if out.shape != exp.shape:
                    prefix = (f"; output shape {list(out.shape)} compared in flat order with "
                              f"expected shape {list(exp.shape)}")
                    out = out.reshape(exp.shape)
            elif out.numel() > exp.numel():
                prefix = (f"; compared the first {exp.numel()} of {out.numel()} "
                          "output elements")
                out = out.flatten()[:exp.numel()].reshape(exp.shape)
            else:
                all_ok = False
                msgs.append(
                    f"output[{i}]: buffer too small "
                    f"({out.numel()} elements, "
                    f"expected {exp.numel()})")
                continue
        if exp.numel() == 0:
            msgs.append(f"output[{i}]: not compared (0 elements)")
            continue
        # No value is rounded before the subtraction: floats compare in the wider dtype and
        # integers past 2**53 by their exact difference.
        pair = _common_float(out, exp)
        exact = pair is None
        out_f, exp_f = pair if pair is not None else (
            out.to(torch.float64), exp.to(torch.float64))
        # inf - inf is NaN: compare finite elements numerically, the rest by position and sign.
        nan_out = out_f.isnan()
        nan_exp = exp_f.isnan()
        nan_ok = torch.equal(nan_out, nan_exp)
        inf_out = out_f.isinf()
        inf_exp = exp_f.isinf()
        matching_inf = inf_out & inf_exp & (out_f.sign() == exp_f.sign())
        inf_ok = torch.equal(inf_out | inf_exp, matching_inf)
        mask = ~(nan_out | nan_exp | inf_out | inf_exp)
        if mask.any():
            try:
                atol_i = _tol_for_output(atol, i, exp_f)
                rtol_i = _tol_for_output(rtol, i, exp_f)
                tol_i = atol_i + rtol_i * exp_f.abs()
                if exact:
                    full_diff, full_within = _exact_diff(
                        out, exp, atol_i.cpu().numpy(), rtol_i.cpu().numpy())
                else:
                    full_diff = (out_f - exp_f).abs()
                    full_within = full_diff <= tol_i
                diff, within, tol_masked = full_diff[mask], full_within[mask], tol_i[mask]
                max_err = diff.max().item()
                val_ok = bool(within.all().item())
                # The worst failing element, by its flat index in the output.
                failing = torch.where(within, torch.full_like(diff, -1.0), diff)
                worst_masked = int(failing.argmax().item())
                worst = int(mask.flatten().nonzero()[worst_masked].item())
                worst_err = float(diff[worst_masked].item())
                max_tol = float(tol_masked[worst_masked].detach().cpu().item())
            except Exception as exc:
                all_ok = False
                msgs.append(
                    f"output[{i}]: FAIL (invalid tolerance: "
                    f"{type(exc).__name__}: {exc})")
                continue
        else:
            max_err = 0.0
            max_tol = float(_tol_for_output(atol, i, exp_f).flatten()[0].item())
            val_ok = True
        ok = nan_ok and inf_ok and val_ok
        tag = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
            if not nan_ok:
                detail = "NaN position mismatch"
            elif not inf_ok:
                detail = "Inf mismatch"
            else:
                # The worst index, as kbox_batch._verify reports it.
                detail = (f"err={worst_err:.2e} @{worst} vs "
                          f"tol={max_tol:.2e}")
            msgs.append(f"output[{i}]: {tag} ({detail}{prefix})")
        else:
            msgs.append(f"output[{i}]: {tag} (max_err={max_err:.2e}{prefix})")
    return all_ok, "; ".join(msgs)
