"""fp16-safe dump downcast and skip-views recording env knobs."""
import torch
import torch.fx as fx

from torch_graph._utils import RecordingInterpreter
from torch_graph.op_dump import _torch_to_numpy, _get_h5_compression


def test_fp16_safe_downcasts_in_range(monkeypatch):
    monkeypatch.setenv("TORCH_GRAPH_DUMP_FP16_SAFE", "1")
    t = torch.tensor([0.5, -3.0, 100.0], dtype=torch.bfloat16)
    arr, stored_as = _torch_to_numpy(t)
    assert stored_as == "float16_from_bfloat16"
    assert arr.dtype.name == "float16"
    assert arr.tolist() == t.float().tolist()  # lossless inside range


def test_fp16_safe_keeps_f32_on_overflow(monkeypatch):
    monkeypatch.setenv("TORCH_GRAPH_DUMP_FP16_SAFE", "1")
    t = torch.tensor([1.0, 1e6], dtype=torch.bfloat16)
    arr, stored_as = _torch_to_numpy(t)
    assert stored_as == "float32_from_bfloat16"
    assert arr.dtype.name == "float32"


def test_fp16_safe_keeps_f32_on_subnormal(monkeypatch):
    monkeypatch.setenv("TORCH_GRAPH_DUMP_FP16_SAFE", "1")
    t = torch.tensor([1.0, 1e-6], dtype=torch.bfloat16)
    _, stored_as = _torch_to_numpy(t)
    assert stored_as == "float32_from_bfloat16"


def test_aggressive_downcasts_f32_lossy(monkeypatch):
    monkeypatch.setenv("TORCH_GRAPH_DUMP_FP16_SAFE", "aggressive")
    t = torch.tensor([0.5, 123.456], dtype=torch.float32)
    arr, stored_as = _torch_to_numpy(t)
    assert stored_as == "float16_lossy_from_float32"
    assert arr.dtype.name == "float16"
    t_over = torch.tensor([1e6], dtype=torch.float32)
    _, sa = _torch_to_numpy(t_over)
    assert sa is None  # overflow keeps native f32


def test_aggressive_bf16_lossless_stays_marked_lossless(monkeypatch):
    monkeypatch.setenv("TORCH_GRAPH_DUMP_FP16_SAFE", "aggressive")
    t = torch.tensor([0.5, -3.0], dtype=torch.bfloat16)
    _, stored_as = _torch_to_numpy(t)
    assert stored_as == "float16_from_bfloat16"
    t_sub = torch.tensor([1.0, 1e-6], dtype=torch.bfloat16)
    _, sa = _torch_to_numpy(t_sub)
    assert sa == "float16_lossy_from_bfloat16"


def test_lossy_f32_not_compression_eligible():
    import numpy as np
    arr = np.zeros(4096, dtype=np.float16)
    assert _get_h5_compression(arr, stored_as="float16_lossy_from_float32") is None
    assert _get_h5_compression(arr, stored_as="float16_lossy_from_bfloat16") is not None


def test_f32round_zeroes_mantissa_stays_f32(monkeypatch):
    monkeypatch.setenv("TORCH_GRAPH_DUMP_FP16_SAFE", "f32round")
    t = torch.tensor([1.2345678, 1e6, 1e-6], dtype=torch.float32)
    arr, stored_as = _torch_to_numpy(t)
    assert stored_as == "float32_rounded_bf16"
    assert arr.dtype.name == "float32"
    assert arr.tolist() == t.to(torch.bfloat16).float().tolist()
    # bf16 input keeps the standard upcast path
    tb = torch.tensor([0.5], dtype=torch.bfloat16)
    _, sa = _torch_to_numpy(tb)
    assert sa == "float32_from_bfloat16"
    import numpy as np
    assert _get_h5_compression(np.zeros(4096, dtype=np.float32),
                               stored_as="float32_rounded_bf16") is not None


def test_fp16_safe_off_by_default(monkeypatch):
    monkeypatch.delenv("TORCH_GRAPH_DUMP_FP16_SAFE", raising=False)
    t = torch.tensor([0.5], dtype=torch.bfloat16)
    _, stored_as = _torch_to_numpy(t)
    assert stored_as == "float32_from_bfloat16"


def test_converted_f16_is_compression_eligible():
    import numpy as np
    arr = np.zeros(4096, dtype=np.float16)
    comp = _get_h5_compression(arr, stored_as="float16_from_bfloat16")
    assert comp is not None
    native = _get_h5_compression(arr.astype(np.float32), stored_as=None)
    assert native is None


def test_skip_views_env(monkeypatch):
    # _is_view_op matches aten target names, so build a real aten graph
    from torch.fx.experimental.proxy_tensor import make_fx

    def f(x):
        return (x + 1).view(2, 2) * 2

    gm = make_fx(f)(torch.ones(4))
    monkeypatch.setenv("TORCH_GRAPH_RECORD_SKIP_VIEWS", "1")
    interp = RecordingInterpreter(gm)
    interp.run(torch.ones(4))
    assert not any("view" in k for k in interp.recorded)
    monkeypatch.delenv("TORCH_GRAPH_RECORD_SKIP_VIEWS")
    interp2 = RecordingInterpreter(gm)
    interp2.run(torch.ones(4))
    assert any("view" in k for k in interp2.recorded)
