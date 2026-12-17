"""Capture resources restore actual bindings even when entry or cleanup fails."""
import gc
import importlib.util
import inspect
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextvars import copy_context
from threading import Event
from types import SimpleNamespace
from weakref import ref

import pytest
import torch
import torch_graph.auto as auto
from torch_graph.auto import _ModelInterceptor
from torch_graph._aot_mutation import _collect_aot_mutated_input_indices


@pytest.fixture
def interceptors():
    original = torch.nn.Module.__call__
    with ExitStack() as cleanup:
        def install(**kwargs):
            interceptor = _ModelInterceptor(**kwargs)
            cleanup.callback(interceptor.uninstall)
            interceptor.install()
            return interceptor
        yield install
    assert torch.nn.Module.__call__ is original


def test_interceptor_reinstall_and_nested_fault_restore(interceptors):
    outer = interceptors(min_params=0)
    outer.install()
    binding = torch.nn.Module.__call__
    inner = interceptors(min_params=0)
    module, value = torch.nn.Linear(2, 2), torch.tensor([[1., 2.]])
    expected = torch.nn.functional.linear(value, module.weight, module.bias)
    with pytest.raises(ValueError, match="capture fault"):
        torch.testing.assert_close(module(value), expected)
        raise ValueError("capture fault")
    inner.uninstall()
    assert torch.nn.Module.__call__ is binding
    torch.testing.assert_close(module(value), expected)
    assert len(outer.captured) == len(inner.captured) == 1
    torch.testing.assert_close(inner.captured[0][1][0], value)


def test_interceptor_refuses_out_of_order_release(interceptors):
    outer = interceptors()
    interceptors()
    with pytest.raises(RuntimeError, match="nesting order"):
        outer.uninstall()


def test_keyword_inputs_snapshot_before_forward_mutation(interceptors):
    class Mutating(torch.nn.Module):
        def forward(self, *, value):
            value.add_(7)
            return value
    interceptor = interceptors(min_params=0)
    assert Mutating()(value=torch.tensor([2.])).item() == 9
    assert interceptor.captured[0][2]["value"].item() == 2


@pytest.fixture
def metadata_factory(monkeypatch):
    import torch._functorch._aot_autograd.collect_metadata_analysis as cma
    import torch._functorch.aot_autograd as aota
    def factory():
        return lambda indices: SimpleNamespace(input_info=[object(), object()],
                                               mutated_inp_runtime_indices=indices)
    owners = [owner for owner in (cma, aota)
              if hasattr(owner, "run_functionalized_fw_and_collect_metadata")]
    for owner in owners:
        monkeypatch.setattr(owner, "run_functionalized_fw_and_collect_metadata", factory)
    yield cma
    assert all(owner.run_functionalized_fw_and_collect_metadata is factory for owner in owners)


def test_metadata_nested_capture_preserves_ancestor_records(metadata_factory):
    cma = metadata_factory
    with _collect_aot_mutated_input_indices() as outer:
        cma.run_functionalized_fw_and_collect_metadata()([0])
        binding = cma.run_functionalized_fw_and_collect_metadata
        with pytest.raises(ValueError, match="metadata fault"):
            with _collect_aot_mutated_input_indices() as inner:
                cma.run_functionalized_fw_and_collect_metadata()([1])
                raise ValueError("metadata fault")
        assert cma.run_functionalized_fw_and_collect_metadata is binding
        cma.run_functionalized_fw_and_collect_metadata()([])
    assert outer == [(2, [0]), (2, [1]), (2, [])] and inner == [(2, [1])]


def test_overlapping_thread_captures_are_serialized(metadata_factory):
    attempting, entered = Event(), Event()
    def other_capture():
        attempting.set()
        with _collect_aot_mutated_input_indices() as records:
            entered.set()
            metadata_factory.run_functionalized_fw_and_collect_metadata()([1])
        return records
    with ThreadPoolExecutor(max_workers=1) as pool:
        with _collect_aot_mutated_input_indices() as records:
            future = pool.submit(other_capture)
            assert attempting.wait(3) and not entered.wait(.1)
            metadata_factory.run_functionalized_fw_and_collect_metadata()([0])
        assert future.result(timeout=3) == [(2, [1])]
    assert records == [(2, [0])]


@pytest.fixture
def script_state(tmp_path):
    path_object, values, cwd = sys.path, sys.path.copy(), os.getcwd()
    binding, chdir = torch.nn.Module.__call__, os.chdir
    def restored(identity=False):
        assert torch.nn.Module.__call__ is binding and os.getcwd() == cwd
        assert sys.path == values
        if identity:
            assert sys.path is path_object
    try:
        yield tmp_path / "script.py", cwd, chdir, restored
    finally:
        chdir(cwd)
        path_object[:] = values
        sys.path = path_object


def test_script_fault_restores_binding_path_and_directory(script_state, monkeypatch):
    script, _, chdir, restored = script_state
    script.write_text("raise RuntimeError('script fault')\n")
    assert auto.extract_from_script(str(script), output_dir=None) == []
    restored(identity=True)
    def fail_entry(directory):
        if directory == str(script.parent):
            raise OSError("cwd entry fault")
        chdir(directory)
    monkeypatch.setattr(auto.os, "chdir", fail_entry)
    with pytest.raises(OSError, match="cwd entry fault"):
        auto.extract_from_script(str(script), output_dir=None)
    restored()


def test_emitted_program_executes_forward_and_backward(tmp_path):
    model = torch.nn.Linear(2, 2)
    weight = torch.tensor([[2., 3.], [4., 5.]])
    bias, value = torch.tensor([1., 2.]), torch.tensor([[1., 2.]])
    with torch.no_grad():
        model.weight.copy_(weight)
        model.bias.copy_(bias)
    auto.extract_model(model, value, output_dir=str(tmp_path), name="linear", record_real_tensors=True)
    spec = importlib.util.spec_from_file_location("lifetime_artifact", tmp_path / "linear_aten.py")
    artifact = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(artifact)
    inputs = [getattr(artifact, name) for name in inspect.signature(artifact.forward).parameters]
    assert len(inputs) == 3
    for tensor, expected in zip(inputs, (weight, bias, value)):
        torch.testing.assert_close(tensor, expected)
    output, *saved = artifact.forward(*inputs)
    torch.testing.assert_close(output, torch.tensor([[9., 16.]]))
    gradients = artifact.backward(*saved, torch.ones_like(output))
    assert len(gradients) == 3
    for gradient, expected in zip(gradients, (torch.tensor([[1., 2.], [1., 2.]]),
                                            torch.tensor([1., 1.]), torch.tensor([[6., 8.]]))):
        torch.testing.assert_close(gradient, expected)


def test_interceptor_releases_uncaptured_instances(interceptors):
    interceptor = interceptors(min_params=100)
    module = torch.nn.Linear(2, 2)
    weak_module = ref(module)
    module(torch.ones(1, 2))
    assert len(interceptor._numel_by_module) == 1
    del module
    gc.collect()
    assert weak_module() is None and not interceptor._numel_by_module


def test_script_cleanup_fault_still_restores_other_resources(script_state, monkeypatch):
    script, cwd, chdir, restored = script_state
    script.write_text("value = 1\n")
    def fail_restore(directory):
        if directory == cwd:
            raise OSError("cwd restore fault")
        chdir(directory)
    monkeypatch.setattr(auto.os, "chdir", fail_restore)
    with pytest.raises(OSError, match="cwd restore fault"):
        auto.extract_from_script(str(script), output_dir=None)
    chdir(cwd)
    restored()


def test_script_replaced_path_is_restored(script_state):
    script, _, _, restored = script_state
    script.write_text("import sys\nsys.path = ['temporary script path']\n")
    assert auto.extract_from_script(str(script), output_dir=None) == []
    restored()


def test_script_threads_can_capture_while_the_script_runs(script_state, tmp_path):
    # The script runs without the capture lock: a worker that captures (a
    # managed torch.compile does) must not wait on the thread that joins it.
    script, *_, restored = script_state
    result = tmp_path / "alive.txt"
    script.write_text(
        "import threading\n"
        "from torch_graph._utils import _CaptureScope\n"
        "def capture():\n"
        "    with _CaptureScope():\n"
        "        pass\n"
        "worker = threading.Thread(target=capture, daemon=True)\n"
        "worker.start()\n"
        "worker.join(3)\n"
        f"open({str(result)!r}, 'w').write(str(worker.is_alive()))\n")
    assert auto.extract_from_script(str(script), output_dir=None) == []
    assert result.read_text() == "False"
    restored()


def test_copied_context_does_not_reuse_a_released_capture(metadata_factory):
    with _collect_aot_mutated_input_indices() as outer:
        copied = copy_context()
        metadata_factory.run_functionalized_fw_and_collect_metadata()([0])
    def capture_after_release():
        with _collect_aot_mutated_input_indices() as records:
            metadata_factory.run_functionalized_fw_and_collect_metadata()([1])
        return records
    assert copied.run(capture_after_release) == [(2, [1])] and outer == [(2, [0])]


from torch_graph.tensor_dump import dump_and_compare, dump_model_tensors


class _DumpModel(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.weight = torch.nn.Parameter(torch.tensor([[2., 3.], [4., 5.]]))
        self.bias = torch.nn.Parameter(torch.tensor([1., 2.]))
        self.register_buffer("count", torch.tensor(0.))

    def forward(self, value, *, scale=1.):
        result = value @ self.weight.T + self.bias
        if self.mode == "break":
            torch._dynamo.graph_break()
            result = result + 2
        if self.mode == "mutation":
            self.count.add_(1)
            result = result + self.count
        if self.mode == "escaped":
            return result.sum(), result > 0
        return result * scale


def contains(tensors, expected):
    return any(t.shape == expected.shape and torch.equal(t, expected)
               for t in tensors.values())


@pytest.mark.parametrize("mode", ["linear", "dynamic", "kwargs", "break", "mutation", "escaped"])
def test_real_dump_forward_and_backward(tmp_path, mode):
    options = {"dynamic": mode == "dynamic", "scale": 2. if mode == "kwargs" else 1.}
    expected = torch.tensor([[9., 16.]])
    if mode == "break":
        expected += 2
    if mode == "mutation":
        expected += 1
    if mode == "kwargs":
        expected *= 2
    reports = dump_and_compare(_DumpModel(mode), torch.tensor([[1., 2.]]),
                               output_dir=str(tmp_path), save_tensors=True,
                               verbose=False, run_backward=True, **options)
    assert reports and all(report.all_match for report in reports)
    forwards = {}
    for report in reports:
        reference = torch.load(tmp_path / f"{report.kind}_reference.pt", weights_only=True)
        actual = torch.load(tmp_path / f"{report.kind}_actual.pt", weights_only=True)
        assert reference.keys() == actual.keys()
        assert all(torch.equal(value, actual[name]) for name, value in reference.items())
        if report.kind.startswith("forward"):
            forwards.update(reference)
    assert contains(forwards, expected)
    path = tmp_path / "dump.pt"
    model = _DumpModel(mode)
    dump_model_tensors(model, torch.tensor([[1., 2.]]), output_path=str(path),
                       run_backward=True, **options)
    artifact = torch.load(path, weights_only=True)
    assert any(contains(values, expected) for kind, values in artifact.items()
               if kind.startswith("forward"))
    multiplier = 2. if mode == "kwargs" else 1.
    gradient = torch.tensor([[1., 2.], [1., 2.]]) * multiplier
    assert torch.equal(model.weight.grad, gradient)
    assert any(contains(values, gradient) for kind, values in artifact.items()
               if kind.startswith("backward"))
    assert any(contains(values, torch.tensor([[6., 8.]]) * multiplier)
               for kind, values in artifact.items() if kind.startswith("backward"))


@pytest.mark.parametrize("fail_backward", [False, True])
def test_transient_dump_retires_input_snapshots(tmp_path, monkeypatch, fail_backward):
    import torch_graph.export as exporter
    original = exporter.capture_aten_graphs
    captures, refs = [], []

    def observe(*args, **kwargs):
        output, capture = original(*args, **kwargs)
        captures.append(capture)
        refs.extend(ref(value) for inputs in capture.per_frag_fw_inputs
                    + capture.per_frag_bw_inputs for value in inputs
                    if isinstance(value, torch.Tensor))
        return output, capture

    if fail_backward:
        original_record = exporter._record_aten_graph
        def fail(capture, graph, inputs, kind):
            if kind == "backward":
                assert capture.forward_real_inputs
                captures.append(capture)
                refs.extend(ref(value) for value in capture.forward_real_inputs
                            if isinstance(value, torch.Tensor))
                raise RuntimeError("backward compilation fault")
            return original_record(capture, graph, inputs, kind)
        monkeypatch.setattr(exporter, "_record_aten_graph", fail)
        with pytest.raises(Exception, match="backward compilation fault"):
            dump_model_tensors(_DumpModel("linear"), torch.tensor([[1., 2.]]),
                               output_path=str(tmp_path / "dump.pt"), run_backward=True)
    else:
        monkeypatch.setattr(exporter, "capture_aten_graphs", observe)
        dump_model_tensors(_DumpModel("linear"), torch.tensor([[1., 2.]]),
                           output_path=str(tmp_path / "dump.pt"), run_backward=True)
    assert captures and refs
    assert all(capture.forward_real_inputs is None and capture.backward_real_inputs is None
               and capture.per_frag_fw_inputs == [] and capture.per_frag_bw_inputs == []
               for capture in captures)
    gc.collect()
    assert all(ref() is None for ref in refs)
