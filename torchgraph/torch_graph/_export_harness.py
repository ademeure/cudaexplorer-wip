"""The verifying test harness written at the bottom of an exported program."""

from __future__ import annotations

from io import StringIO

import torch

from torch_graph._capture_types import AtenCapture
from torch_graph._tensor_compare import emit_compare_helper as _emit_compare_helper

_RULE = "# " + "=" * 70 + "\n"


def _section(buf, title, *notes):
    """A ruled banner; notes sit under the title and get their own closing rule."""
    buf.write(_RULE + f"# {title}\n" + _RULE)
    if notes:
        buf.write("".join(f"# {note}\n" for note in notes) + _RULE)
    buf.write("\n")


def _emit_fragment_harness(buf, capture, weights_path):
    n_frag = len(capture.forward_graphs)
    _section(buf, "TEST HARNESS - Verify each fragment independently")

    buf.write('if __name__ == "__main__":\n')
    buf.write('    import sys, os\n')
    buf.write(f'    print(f"Running exported aten program on {{_device}} ({n_frag} fragments)...")\n')
    buf.write("    print()\n\n")

    _emit_data_load(buf, repr(weights_path))
    buf.write('    _meta = _data.get("_meta", {})\n')
    buf.write('    _bf16 = _meta.get("storage_dtype") == "bfloat16"\n')
    buf.write('    _strict_dt = _meta.get("storage_dtype") is None\n')
    buf.write('    _atol = float(os.environ.get("ATOL", 5.0 if _bf16 else 1e-5))\n')
    buf.write('    _rtol = float(os.environ.get("RTOL", 0.1 if _bf16 else 1e-4))\n')
    buf.write("    print()\n\n")
    _emit_compare_helper(buf)
    buf.write("    _any_fail = False\n")
    fw_fn_names = [f"forward_{i}" for i in range(n_frag)]
    buf.write(f"    _fw_fns = [{', '.join(fw_fn_names)}]\n\n")

    buf.write("    _frag_results = {}\n")
    buf.write(f"    for _fi in range({n_frag}):\n")
    buf.write('        _frag_ref_out = _data.get(f"_frag_{_fi}_fw_output")\n')
    buf.write("        if _frag_ref_out is None:\n")
    buf.write('            print(f"Fragment {_fi}: no reference data, skipping")\n')
    buf.write("            _any_fail = True\n")
    buf.write("            continue\n")

    buf.write('        _frag_inputs = _data.get(f"_frag_{_fi}_fw_inputs")\n')
    buf.write("        if _frag_inputs is None:\n")
    buf.write('            print(f"Fragment {_fi}: no input data, skipping")\n')
    buf.write("            _any_fail = True\n")
    buf.write("            continue\n")

    buf.write('        _fw_iref = _data.get(f"_frag_{_fi}_fw_intermediates") or {}\n')
    buf.write('        _iremap = _meta.get(f"frag_{_fi}_var_name_remap", {})\n')
    buf.write("        _tg_v = StreamVerifier(_fw_iref, _iremap, _atol, _rtol,\n")
    buf.write("                               _strict_dt) if _fw_iref else None\n")
    buf.write("        if _tg_v is not None:\n")
    buf.write('            globals()["_tg_record"] = _tg_v\n')
    buf.write("        _frag_result = _fw_fns[_fi](*_frag_inputs)\n")
    buf.write('        globals()["_tg_record"] = None\n')
    buf.write("        if _tg_v is not None:\n")
    buf.write("            _tg_v({'output': _frag_result}, None)\n")
    if capture.backward_graphs:
        # only the backward pass needs forward results kept alive
        buf.write("        _frag_results[_fi] = _frag_result\n")
    buf.write("        _fw_tensors = [t for t in (_frag_result if isinstance(_frag_result, tuple) else (_frag_result,)) if isinstance(t, torch.Tensor)]\n")
    buf.write("        _fw_ref_tensors = [t for t in _frag_ref_out if isinstance(t, torch.Tensor)]\n")
    buf.write("        _ok_fw, _total_fw, _fw_fail = 0, 0, []\n")
    buf.write("        if len(_fw_ref_tensors) != len(_fw_tensors):\n")
    buf.write('            print(f"  FAIL: output arity {len(_fw_tensors)} != reference {len(_fw_ref_tensors)}")\n')
    buf.write("            _any_fail = True\n")
    buf.write("        for _i, (_ref, _act) in enumerate(zip(_fw_ref_tensors, _fw_tensors)):\n")
    buf.write("            _total_fw += 1\n")
    buf.write("            _okc, _mdiff = compare_tensors(_ref, _act, _atol, _rtol, _strict_dt)\n")
    buf.write("            if _okc:\n")
    buf.write("                _ok_fw += 1\n")
    buf.write("            else:\n")
    buf.write("                _fw_fail.append((_i, _ref.shape, _mdiff))\n")
    buf.write('        print(f"Forward fragment {_fi}: {_ok_fw}/{_total_fw} outputs match")\n')
    buf.write("        for _i, _s, _d in _fw_fail[:5]:\n")
    buf.write('            print(f"  FAIL: output[{_i}] shape={list(_s)} max_diff={_d:.2e}")\n')
    buf.write("        if _fw_fail or _ok_fw != _total_fw:\n")
    buf.write("            _any_fail = True\n")
    buf.write("        if _tg_v is not None:\n")
    buf.write("            _iok, _itot, _imiss = _tg_v.ok, _tg_v.total, _tg_v.missing\n")
    buf.write("            _ifail = [(_n, _d) for _n, _s, _d in _tg_v.failures]\n")
    buf.write('            print(f"  intermediates: {_iok}/{_itot} match, {_imiss} missing")\n')
    buf.write("            for _nm, _d in _ifail[:5]:\n")
    buf.write('                print(f"    FAIL: {_nm} max_diff={_d:.2e}")\n')
    buf.write("            if _ifail or _imiss or _itot == 0:\n")
    buf.write("                _any_fail = True\n")
    buf.write("        _tg_v = None\n")
    buf.write("    print()\n")

    n_bw = len(capture.backward_graphs)
    if n_bw > 0:
        bw_fn_names = [f"backward_{i}" for i in range(n_bw)]
        buf.write(f"\n    _bw_fns = [{', '.join(bw_fn_names)}]\n\n")
        buf.write(f"    for _fi in range({n_bw}):\n")
        buf.write('        _bw_inputs = _data.get(f"_frag_{_fi}_bw_inputs")\n')
        buf.write('        _bw_ref_out = _data.get(f"_frag_{_fi}_bw_output")\n')
        buf.write("        if _bw_inputs is None:\n")
        buf.write("            _any_fail = True\n")
        buf.write("            continue\n")
        # Backward fragments need not follow forward order; bw_{i}_fw_idx
        # names the right forward fragment.
        buf.write("        # Replace saved tensors with fresh forward results (Philox RNG fix)\n")
        buf.write("        _fw_idx = _meta.get(f'bw_{_fi}_fw_idx')\n")
        buf.write("        _num_fw_out = _meta.get(f'bw_{_fi}_num_user_outputs', 0)\n")
        buf.write("        _fw_res = _frag_results.get(_fw_idx) if _fw_idx is not None else None\n")
        buf.write("        if _num_fw_out > 0 and _fw_res is not None:\n")
        buf.write("            _fw_all = _fw_res if isinstance(_fw_res, tuple) else (_fw_res,)\n")
        buf.write("            _num_saved = len(_fw_all) - _num_fw_out\n")
        buf.write("            _num_tangents = len(_bw_inputs) - _num_saved\n")
        buf.write("            if _num_saved > 0 and _num_tangents > 0:\n")
        buf.write("                _bw_inputs = list(_fw_all[_num_fw_out:]) + list(_bw_inputs[-_num_tangents:])\n")
        buf.write("        _bw_result = _bw_fns[_fi](*_bw_inputs)\n")
        buf.write("        _bw_tensors = [t for t in (_bw_result if isinstance(_bw_result, tuple) else (_bw_result,)) if isinstance(t, torch.Tensor)]\n")
        buf.write('        print(f"Backward fragment {_fi}: {len(_bw_tensors)} gradient outputs")\n')

        buf.write("        if _bw_ref_out is not None:\n")
        buf.write("            _bw_ref_tensors = [t for t in _bw_ref_out if isinstance(t, torch.Tensor)]\n")
        buf.write("            _ok_bw, _total_bw, _bw_fail = 0, 0, []\n")
        buf.write("            if len(_bw_ref_tensors) != len(_bw_tensors):\n")
        buf.write('                print(f"  FAIL: backward arity {len(_bw_tensors)} != reference {len(_bw_ref_tensors)}")\n')
        buf.write("                _any_fail = True\n")
        buf.write("            for _i, (_ref, _act) in enumerate(zip(_bw_ref_tensors, _bw_tensors)):\n")
        buf.write("                _total_bw += 1\n")
        buf.write("                _okc, _mdiff = compare_tensors(_ref, _act, _atol, _rtol, _strict_dt)\n")
        buf.write("                if _okc:\n")
        buf.write("                    _ok_bw += 1\n")
        buf.write("                else:\n")
        buf.write("                    _bw_fail.append((_i, _ref.shape, _mdiff))\n")
        buf.write('            print(f"  Backward outputs: {_ok_bw}/{_total_bw} match")\n')
        buf.write("            for _i, _s, _d in _bw_fail[:5]:\n")
        buf.write('                print(f"    FAIL: grad[{_i}] shape={list(_s)} max_diff={_d:.2e}")\n')
        buf.write("            if _bw_fail or _ok_bw != _total_bw:\n")
        buf.write("                _any_fail = True\n")

    buf.write("    print()\n")
    buf.write("    if _any_fail:\n")
    buf.write(f'        print("VERIFICATION FAILED ({n_frag} fragments)")\n')
    buf.write("        raise SystemExit(1)\n")
    buf.write(f'    print("All {n_frag} fragments verified.")\n')


def _emit_data_load(buf: StringIO, src: str) -> None:
    """mmap keeps the reference set file-backed. MAP_PRIVATE is forced: under a process-wide
    MAP_SHARED default the harness's in-place writes would rewrite the .pt."""
    buf.write("    try:\n")
    buf.write("        import mmap as _tg_mmap\n")
    buf.write("        _tg_mo = getattr(torch.serialization, 'set_default_mmap_options', None)\n")
    buf.write("        if _tg_mo is not None:\n")
    buf.write("            with _tg_mo(_tg_mmap.MAP_PRIVATE):\n")
    buf.write(f"                _data = torch.load({src}, weights_only=True, map_location=_device, mmap=True)\n")
    buf.write("        else:\n")
    buf.write(f"            _data = torch.load({src}, weights_only=True, map_location=_device, mmap=True)\n")
    buf.write("    except Exception:\n")
    buf.write(f"        _data = torch.load({src}, weights_only=True, map_location=_device)\n")


def _emit_real_tensor_harness(buf: StringIO, capture: AtenCapture, pt_path: str, has_symbolic_shapes: bool = False, data_path_var: str | None = None) -> None:
    if has_symbolic_shapes:
        buf.write('    # Note: Shapes are symbolic - batch/sequence dimensions may vary.\n\n')
    fg = capture.forward_graphs[0] if capture.forward_graphs else None
    bg = capture.backward_graphs[0] if capture.backward_graphs else None

    _emit_data_load(buf, data_path_var if data_path_var else repr(pt_path))

    buf.write('    _meta = _data.get("_meta", {})\n')
    buf.write('    _bf16 = _meta.get("storage_dtype") == "bfloat16"\n')
    buf.write('    _strict_dt = _meta.get("storage_dtype") is None\n')
    buf.write('    _atol = _dev_args.atol or float(os.environ.get("ATOL", 5.0 if _bf16 else 1e-5))\n')
    buf.write('    _rtol = _dev_args.rtol or float(os.environ.get("RTOL", 0.1 if _bf16 else 1e-4))\n')
    buf.write('    if _bf16:\n')
    buf.write('        print("Note: tensors stored in bfloat16 — using relaxed tolerances (bf16 weights accumulate error through layers)")\n')
    buf.write('    _cap_mb = _meta.get("max_intermediates_mb")\n')
    buf.write('    if _cap_mb is not None:\n')
    buf.write('        print(f"Note: intermediates capped at {_cap_mb} MiB — only saved subset is verified")\n')
    buf.write("    print()\n\n")
    _emit_compare_helper(buf)
    buf.write("    _any_fail = False\n")

    if fg:
        phs = [n for n in fg.graph_module.graph.nodes if n.op == "placeholder"]
        names = [p.name for p in phs]

        buf.write("    # ── Forward: verify the exported Python forward() function ──\n")
        buf.write("    # _tg_record snapshots forward()'s locals during the call so the\n")
        buf.write("    # recorded intermediates can be verified against the exported\n")
        buf.write("    # code's own variables (capture-time node names).\n")
        buf.write('    _fw_ref = _data.get("_forward_intermediates", {})\n')
        buf.write('    _tg_v = StreamVerifier(_fw_ref, _meta.get("var_name_remap", {}),\n')
        buf.write("                           _atol, _rtol, _strict_dt) if _fw_ref else None\n")
        buf.write("    if _tg_v is not None:\n")
        buf.write('        globals()["_tg_record"] = _tg_v\n')
        buf.write(f"    fw_result = forward({', '.join(names)})\n")
        buf.write('    globals()["_tg_record"] = None\n')
        # the recorder stores the FX output node's first tensor under
        # 'output'; the generated code returns directly with no such local
        buf.write("    if _tg_v is not None:\n")
        buf.write("        _tg_v({'output': fw_result}, None)\n")
        buf.write("    _fw_tensors = [t for t in (fw_result if isinstance(fw_result, tuple) else (fw_result,)) if isinstance(t, torch.Tensor)]\n")
        buf.write('    _fw_ref_out = _data.get("_forward_output")\n')
        buf.write("    if _fw_ref_out is not None:\n")
        buf.write("        _fw_ref_tensors = [t for t in _fw_ref_out if isinstance(t, torch.Tensor)]\n")
        buf.write("        _ok_fw, _total_fw, _fw_fail = 0, 0, []\n")
        buf.write("        if len(_fw_ref_tensors) != len(_fw_tensors):\n")
        buf.write('            print(f"  FAIL: output arity {len(_fw_tensors)} != reference {len(_fw_ref_tensors)}")\n')
        buf.write("            _any_fail = True\n")
        buf.write("        for i, (_ref, _act) in enumerate(zip(_fw_ref_tensors, _fw_tensors)):\n")
        buf.write("            _total_fw += 1\n")
        buf.write("            _okc, _mdiff = compare_tensors(_ref, _act, _atol, _rtol, _strict_dt)\n")
        buf.write("            if _okc:\n")
        buf.write("                _ok_fw += 1\n")
        buf.write("            else:\n")
        buf.write("                _fw_fail.append((i, _ref.shape, _mdiff))\n")
        buf.write('        print(f"Forward outputs:  {_ok_fw}/{_total_fw} match original model (exported Python code)")\n')
        buf.write("        for _i, _s, _d in _fw_fail[:10]:\n")
        buf.write('            print(f"  FAIL: output[{_i}] shape={list(_s)} max_diff={_d:.2e}")\n')
        buf.write("        if _fw_fail or _ok_fw != _total_fw:\n")
        buf.write("            _any_fail = True\n")
        buf.write("    else:\n")
        buf.write('        print(f"Forward: {len(_fw_tensors)} output tensors (no reference to verify against)")\n')

        buf.write("\n    # ── Verify recorded intermediates against forward()'s locals ──\n")
        buf.write("    # (capture-time node names ARE the generated variable names, modulo\n")
        buf.write("    # meta['var_name_remap'] — this verifies the exported code itself;\n")
        buf.write("    # re-executing the GM pickle is unsound: its save/load re-trace\n")
        buf.write("    # renames nodes and constant-folds, so name lookups silently skip\n")
        buf.write("    # or collide.)\n")
        buf.write("    if _tg_v is not None:\n")
        buf.write("        _ok, _total, _miss = _tg_v.ok, _tg_v.total, _tg_v.missing\n")
        buf.write("        _failures = _tg_v.failures\n")
        buf.write('        _fw_saved = _meta.get("fw_intermediates_saved")\n')
        buf.write('        _fw_total_cap = _meta.get("fw_intermediates_total")\n')
        buf.write("        _cap_note = f' (saved {_fw_saved}/{_fw_total_cap})' if _fw_saved is not None else ''\n")
        buf.write('        print(f"Forward intermediates: {_ok}/{_total} match, {_miss} missing (forward() locals){_cap_note}")\n')
        buf.write("        for _n, _s, _d in _failures[:10]:\n")
        buf.write('            print(f"  FAIL: {_n} shape={list(_s)} max_diff={_d:.2e}")\n')
        buf.write("        if _failures or _miss or _total == 0:\n")
        buf.write("            _any_fail = True\n")
        buf.write("    _tg_v = None\n")
        buf.write("    print()\n\n")

    if bg:
        buf.write("    # ── Backward: run with real inputs from original model ──\n")
        buf.write('    _bw_inputs = _data.get("_backward_inputs")\n')
        buf.write('    _bw_ref_output = _data.get("_backward_output")\n')
        buf.write("    if _bw_inputs is not None:\n")
        # Serialized Philox seed/offset from
        # _scaled_dot_product_efficient_attention dangle in a new process.
        buf.write("        # Use fresh saved tensors from forward() to avoid stale CUDA Philox RNG state\n")
        buf.write("        _num_fw_out = _meta.get('num_user_outputs', 0)\n")
        buf.write("        if _num_fw_out > 0:\n")
        buf.write("            _fw_all = fw_result if isinstance(fw_result, tuple) else (fw_result,)\n")
        buf.write("            _num_saved = len(_fw_all) - _num_fw_out\n")
        buf.write("            _num_tangents = len(_bw_inputs) - _num_saved\n")
        buf.write("            if _num_saved > 0 and _num_tangents > 0:\n")
        buf.write("                _bw_inputs = list(_fw_all[_num_fw_out:]) + list(_bw_inputs[-_num_tangents:])\n")
        buf.write("        bw_result = backward(*_bw_inputs)\n")
        buf.write("        _bw_tensors = [t for t in (bw_result if isinstance(bw_result, tuple) else (bw_result,)) if isinstance(t, torch.Tensor)]\n")
        buf.write('        print(f"Backward: {len(_bw_tensors)} gradient outputs")\n')
        buf.write("        for i, t in enumerate(_bw_tensors):\n")
        buf.write('            print(f"  grad[{i}] shape={t.shape}, mean={t.float().mean():.6f}")\n')
        buf.write("        print()\n\n")

        buf.write("        # ── Verify backward outputs against original model ──\n")
        buf.write("        if _bw_ref_output is not None:\n")
        buf.write("            _bw_ref_tensors = [t for t in _bw_ref_output if isinstance(t, torch.Tensor)]\n")
        buf.write("            _ok_bw, _total_bw, _bw_fail = 0, 0, []\n")
        buf.write("            if len(_bw_ref_tensors) != len(_bw_tensors):\n")
        buf.write('                print(f"  FAIL: backward arity {len(_bw_tensors)} != reference {len(_bw_ref_tensors)}")\n')
        buf.write("                _any_fail = True\n")
        buf.write("            for i, (_ref, _act) in enumerate(zip(_bw_ref_tensors, _bw_tensors)):\n")
        buf.write("                _total_bw += 1\n")
        buf.write("                _okc, _mdiff = compare_tensors(_ref, _act, _atol, _rtol, _strict_dt)\n")
        buf.write("                if _okc:\n")
        buf.write("                    _ok_bw += 1\n")
        buf.write("                else:\n")
        buf.write("                    _bw_fail.append((i, _ref.shape, _mdiff))\n")
        buf.write('            print(f"Backward outputs: {_ok_bw}/{_total_bw} match original model")\n')
        buf.write("            for _i, _s, _d in _bw_fail:\n")
        buf.write('                print(f"  FAIL: grad[{_i}] shape={list(_s)} max_diff={_d:.2e}")\n')
        buf.write("            if _bw_fail or _ok_bw != _total_bw:\n")
        buf.write("                _any_fail = True\n")
        buf.write("    else:\n")
        buf.write('        print("No backward inputs saved (re-export with record_real_tensors=True)")\n')
        buf.write("        _any_fail = True\n")

    buf.write('    _opt_inputs = _data.get("_optimizer_inputs")\n')
    buf.write('    _opt_ref_out = _data.get("_optimizer_output")\n')
    buf.write("    if _opt_inputs is not None and _opt_ref_out is not None:\n")
    buf.write("        try:\n")
    buf.write("            _opt_result = optimizer_step(*_opt_inputs)\n")
    buf.write("            _opt_tensors = [t for t in (_opt_result if isinstance(_opt_result, tuple) else (_opt_result,)) if isinstance(t, torch.Tensor)]\n")
    buf.write("            _opt_ref_tensors = [t for t in _opt_ref_out if isinstance(t, torch.Tensor)]\n")
    buf.write("            _ok_oa, _total_oa, _oa_fail = 0, 0, []\n")
    if capture.optimizer_capture is not None:
        buf.write("            if not _opt_ref_tensors or len(_opt_ref_tensors) != len(_opt_tensors):\n")
        buf.write('                print(f"  FAIL: optimizer output arity {len(_opt_tensors)} != nonempty reference {len(_opt_ref_tensors)}")\n')
        buf.write("                _any_fail = True\n")
    buf.write("            for i, (_ref, _act) in enumerate(zip(_opt_ref_tensors, _opt_tensors)):\n")
    buf.write("                _total_oa += 1\n")
    buf.write("                _okc, _mdiff = compare_tensors(_ref, _act, _atol, _rtol, _strict_dt)\n")
    buf.write("                if _okc:\n")
    buf.write("                    _ok_oa += 1\n")
    buf.write("                else:\n")
    buf.write("                    _oa_fail.append((i, _ref.shape, _mdiff))\n")
    buf.write('            print(f"Optimizer aten:  {_ok_oa}/{_total_oa} outputs match (extracted aten ops)")\n')
    buf.write("            for _i, _s, _d in _oa_fail[:10]:\n")
    buf.write('                print(f"  FAIL: output[{_i}] shape={list(_s)} max_diff={_d:.2e}")\n')
    buf.write("            if _oa_fail:\n")
    buf.write("                _any_fail = True\n")
    buf.write("        except Exception as _e:\n")
    buf.write('            print(f"Optimizer aten:  FAILED to run ({_e})")\n')
    buf.write("            _any_fail = True\n")
    buf.write("    print()\n")
    buf.write('    _dtype_note = " (stored as bfloat16)" if _bf16 else ""\n')
    buf.write("    if _any_fail:\n")
    buf.write('        print("VERIFICATION FAILED")\n')
    buf.write("        raise SystemExit(1)\n")
    buf.write('    print(f"All tensors loaded from .pt file{_dtype_note} — zero synthetic data.")\n')


def _emit_basic_harness(buf: StringIO, capture: AtenCapture, has_symbolic_shapes: bool = False) -> None:
    if has_symbolic_shapes:
        buf.write('    # Note: Shapes are symbolic - batch/sequence dimensions may vary.\n\n')
    buf.write('    print()\n')

    if capture.forward_graphs:
        fg = capture.forward_graphs[0]
        phs = [n for n in fg.graph_module.graph.nodes if n.op == "placeholder"]
        names = [p.name for p in phs]
        buf.write(f"    fw_result = forward({', '.join(names)})\n")
        buf.write("    _fw = [t for t in (fw_result if isinstance(fw_result, tuple) else (fw_result,)) if isinstance(t, torch.Tensor)]\n")
        buf.write('    print(f"Forward: {len(_fw)} output tensors")\n')
        buf.write("    for i, t in enumerate(_fw):\n")
        buf.write('        print(f"  [{i}] shape={t.shape}, mean={t.float().mean():.6f}")\n')
        buf.write("    print()\n\n")

    if capture.backward_graphs:
        bg = capture.backward_graphs[0]
        buf.write(f"    bw_example_inputs = {_example_inputs_constructor(bg.example_inputs)}\n")
        buf.write("    bw_result = backward(*bw_example_inputs)\n")
        buf.write("    _bw = [t for t in (bw_result if isinstance(bw_result, tuple) else (bw_result,)) if isinstance(t, torch.Tensor)]\n")
        buf.write('    print(f"Backward: {len(_bw)} gradient outputs")\n')
        buf.write("    for i, t in enumerate(_bw):\n")
        buf.write('        print(f"  grad[{i}] shape={t.shape}, mean={t.float().mean():.6f}")\n')

    buf.write('\n    print()\n')
    buf.write('    print("SUCCESS: Exported aten program runs correctly.")\n')
    buf.write('    print("Re-export with record_real_tensors=True for full verification.")\n')


def _example_inputs_constructor(inputs: list, device_var: str = "_device") -> str:
    dev = f", device={device_var}"
    parts = []
    for inp in inputs:
        if not isinstance(inp, torch.Tensor):
            try:
                parts.append(str(int(inp)))
            except Exception:
                parts.append("2")
            continue
        shape = list(inp.shape)
        dtype = str(inp.dtype).replace("torch.", "")
        is_float = inp.dtype.is_floating_point
        try:
            if inp.numel() <= 100:
                parts.append(f"torch.tensor({inp.tolist()}, dtype=torch.{dtype}{dev})")
            elif is_float:
                parts.append(f"torch.randn({shape}, dtype=torch.{dtype}{dev})")
            else:
                parts.append(f"torch.zeros({shape}, dtype=torch.{dtype}{dev})")
        except Exception:
            ctor = "torch.randn" if is_float else "torch.zeros"
            parts.append(f"{ctor}({shape}, dtype=torch.{dtype}{dev})")
    return "[" + ",\n        ".join(parts) + "]"
