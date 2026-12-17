import pytest
import torch

from torch_graph._workarounds import _bitwise_or_kernel, _logical_lshift, _logical_rshift


def test_import_torch_graph_does_not_apply_workarounds_or_custom_op_hooks():
    import subprocess
    import sys

    code = (
        "import sys, importlib.machinery\n"
        "orig = importlib.machinery.ExtensionFileLoader.create_module\n"
        "import torch_graph\n"
        "assert 'torch' not in sys.modules, 'import torch_graph eagerly imported torch'\n"
        "assert importlib.machinery.ExtensionFileLoader.create_module is orig\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_bitwise_or_workaround_bool_int_promotion_and_int8_overflow():
    lhs_bool = torch.tensor([True, False], dtype=torch.bool)
    res_bool = _bitwise_or_kernel(lhs_bool, 2)
    assert res_bool.dtype == torch.int64
    assert torch.equal(res_bool, torch.tensor([3, 2], dtype=torch.int64))

    lhs_i8 = torch.tensor([1], dtype=torch.int8)
    res_i8 = _bitwise_or_kernel(lhs_i8, 256)
    assert res_i8.dtype == torch.int8
    assert torch.equal(res_i8, torch.tensor([1], dtype=torch.int8))

    # Signed/unsigned scalar > int64 max for uint64
    lhs_u64 = torch.tensor([1], dtype=torch.uint64)
    res_u64 = _bitwise_or_kernel(lhs_u64, 2**63)
    assert res_u64.dtype == torch.uint64
    assert res_u64.item() == (2**63 | 1)


def test_logical_rshift_and_mixed_width_shifts():
    x = torch.tensor([0x80000000, 0xF0000001, 0], dtype=torch.uint32)
    shifted = _logical_rshift(x, 1)
    assert shifted.dtype == torch.uint32
    assert shifted.tolist() == [0x40000000, 0x78000000, 0]

    shift_t = torch.tensor([0, 4, 1], dtype=torch.uint32)
    shifted_t = _logical_rshift(x, shift_t)
    assert shifted_t.dtype == torch.uint32
    assert shifted_t.tolist() == [0x80000000, 0x0F000000, 0]

    # Mixed width: PyTorch refuses uint16+uint32 promotion (old code corrupted length via .view)
    u16 = torch.tensor([1, 2], dtype=torch.uint16)
    u32 = torch.tensor([2, 3], dtype=torch.uint32)
    with pytest.raises(RuntimeError):
        _logical_lshift(u16, u32)

    # Signed mixed-width promotion must preserve promoted shape and dtype
    i16 = torch.tensor([1, 2], dtype=torch.int16)
    i32 = torch.tensor([2, 3], dtype=torch.int32)
    res_l = _logical_lshift(i16, i32)
    assert res_l.shape == (2,)
    assert res_l.dtype == torch.int32
    assert res_l.tolist() == [4, 16]


def test_bitwise_or_workaround_preserves_bool_semantics():
    lhs = torch.tensor([True, False, True, False], dtype=torch.bool)
    rhs = torch.tensor([False, False, True, True], dtype=torch.bool)

    result = _bitwise_or_kernel(lhs, rhs)
    expected = torch.bitwise_or(lhs, rhs)

    assert result.dtype == torch.bool
    assert torch.equal(result, expected)


def test_bitwise_or_workaround_preserves_bool_scalar_semantics():
    lhs = torch.tensor([True, False, False], dtype=torch.bool)

    result = _bitwise_or_kernel(lhs, True)
    expected = torch.bitwise_or(lhs, torch.tensor(True, dtype=torch.bool))

    assert result.dtype == torch.bool
    assert torch.equal(result, expected)


def test_bitwise_or_workaround_preserves_scalar_tensor_semantics():
    rhs = torch.tensor([0, 1, 4], dtype=torch.int64)

    result = _bitwise_or_kernel(3, rhs)
    expected = torch.bitwise_or(torch.tensor(3, dtype=torch.int64), rhs)

    assert result.dtype == torch.int64
    assert torch.equal(result, expected)


def test_bitwise_or_workaround_matches_unsigned_integer_or():
    lhs = torch.tensor([0, 1, 255, 2**15, 2**63], dtype=torch.uint64)
    rhs = torch.tensor([1, 2, 3, 2**15 - 1, 7], dtype=torch.uint64)

    result = _bitwise_or_kernel(lhs, rhs)
    expected = torch.bitwise_or(lhs, rhs)

    assert result.dtype == torch.uint64
    assert torch.equal(result, expected)


def test_cuda_ref_kernels_alias_exposes_getattr_and_dir_for_concurrent_importers():
    """An in-progress alias module object exposes __getattr__ and __dir__ to concurrent importers."""
    import importlib.util
    import sys
    from pathlib import Path
    import torch_graph.cuda_ref_kernels.remote_item as remote_item

    init_file = Path(__file__).resolve().parents[2] / "torchgraph" / "torch_graph" / "cuda_ref_kernels" / "__init__.py"
    name = "_probe_cuda_ref_kernels_alias"
    spec = importlib.util.spec_from_file_location(name, str(init_file))
    mod = importlib.util.module_from_spec(spec)
    saved = sys.modules.get(name)
    try:
        spec.loader.exec_module(mod)
        # mod itself mimics what a concurrent importer holds in CPython before exec_module finishes swapping sys.modules
        assert mod.remote_item is remote_item
        assert "remote_item" in dir(mod)
        assert "remote_item" in mod.__all__
    finally:
        sys.modules.pop(name, None)
        if saved is not None:
            sys.modules[name] = saved


def test_apply_all_force_runs_after_modern_noop(monkeypatch):
    import torch_graph._workarounds as w

    calls = []
    monkeypatch.setattr(w, "_applied", False)
    monkeypatch.setattr(w, "_patch_uint_bitwise_ops", lambda: calls.append("patched"))
    monkeypatch.setattr(torch, "__version__", "2.12.1+cpu")

    w.apply_all()
    assert calls == []
    assert w._applied is False

    w.apply_all(force=True)
    assert calls == ["patched"]
    assert w._applied is True


def test_logical_rshift_handles_oversized_and_negative_shifts():
    x = torch.tensor([0xFFFF, 0x8001, 0x00FF, 0x0001], dtype=torch.uint16)
    assert _logical_rshift(x, 16).tolist() == [0, 0, 0, 0]
    assert _logical_rshift(x, 200).tolist() == [0, 0, 0, 0]
    assert _logical_rshift(x, -1).tolist() == [0, 0, 0, 0]

    shifts = torch.tensor([0, 1, 16, 40000], dtype=torch.uint16)
    assert _logical_rshift(x, shifts).tolist() == [0xFFFF, 0x4000, 0, 0]


def test_apply_all_handles_prerelease_torch_versions(monkeypatch):
    import torch_graph._workarounds as w

    calls = []
    monkeypatch.setattr(w, "_patch_uint_bitwise_ops", lambda: calls.append("patched"))

    monkeypatch.setattr(w, "_applied", False)
    monkeypatch.setattr(torch, "__version__", "2.12.0a0+git1234")
    w.apply_all()
    assert calls == []

    monkeypatch.setattr(w, "_applied", False)
    monkeypatch.setattr(torch, "__version__", "2.10.0.dev20250101+cpu")
    w.apply_all()
    assert calls == ["patched"]
