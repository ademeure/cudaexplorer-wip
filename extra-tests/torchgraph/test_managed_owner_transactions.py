import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from torch import nn
import torch_graph.auto_install as ai
from torch_graph import export
from torch_graph.install import install, uninstall, capture_and_install, _resolve_mutated_buffers


@pytest.fixture
def owner(tmp_path, capture_state):
    ai._config = ai.AutoInstallConfig(cache_dir=str(tmp_path), dynamic=False,
                                     verbose=False, capture_optimizer=False)
    ai.patch()
    return tmp_path


class RejectBinding(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([2., 3.]))
        self.reject = None

    def forward(self, x):
        return x * self.weight

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == getattr(self, 'reject', None):
            raise RuntimeError('interrupted activation after assignment')


def program(path, offset=1):
    source = '''"""Parameter mapping:
    weight → self.weight  [2]
"""
def forward(weight, user_input_0):
    return user_input_0 * weight + OFFSET, user_input_0, weight

def backward(user_input_0, weight, tangent):
    return user_input_0 * tangent, weight * tangent
'''.replace('OFFSET', str(offset))
    path.write_text(source)
    path.with_suffix('.meta').write_text(json.dumps({'num_mutations': 0, 'num_real_outputs': 1}))
    return path


def binding_tables(model):
    names = ('forward', '_original_forward', '_aten_installed', '_aten_module', '_aten_param_paths')
    return [{name: value for name, value in table.items() if name in names}
            for table in (vars(model), model._modules, model._parameters, model._buffers)]


def assert_same_bindings(model, previous):
    after = binding_tables(model)
    for old, new in zip(previous, after):
        assert set(old) == set(new)
        for name in old:
            assert old[name] is new[name], name


@pytest.mark.parametrize(('reinstall', 'failure'),
    [(False, name) for name in ('_original_forward', '_aten_installed', '_aten_param_paths', '_aten_module', 'forward')]
    + [(True, name) for name in ('_aten_installed', '_aten_param_paths', '_aten_module', 'forward')])
def test_activation_failure_restores_binding_artifact(owner, reinstall, failure):
    model = RejectBinding()
    x = torch.tensor([1., 2.])
    first = ai._load_aten_module(program(owner / 'first.py'))
    if reinstall:
        install(model, first, param_paths=['weight'], validate=False)
    before, expected = binding_tables(model), model(x).detach().clone()
    new = ai._load_aten_module(program(owner / 'second.py', 10))
    model.reject = failure
    with pytest.raises(RuntimeError, match='interrupted activation'):
        install(model, new, param_paths=['weight'], validate=False)
    assert_same_bindings(model, before)
    torch.testing.assert_close(model(x), expected)
    model.reject = None
    install(model, new, param_paths=['weight'], validate=False)
    torch.testing.assert_close(model(x), x * model.weight + 10)
    uninstall(model)
    torch.testing.assert_close(model(x), x * model.weight)


def test_file_staging_and_activation_are_one_transaction(owner):
    model = RejectBinding()
    path = program(owner / 'edited.py')
    ai.install_from_file(model, path)
    name = f'_torch_graph_aten_{path.stem}'
    old_module, old_entry = sys.modules[name], ai._installed[id(model)]
    before = binding_tables(model)
    program(path, 10)
    staged_source = path.read_bytes()
    model.reject = '_aten_module'
    with pytest.raises(RuntimeError, match='interrupted activation'):
        ai.install_from_file(model, path)
    assert_same_bindings(model, before)
    assert sys.modules[name] is old_module
    assert ai._installed[id(model)] is old_entry
    assert path.read_bytes() == staged_source
    torch.testing.assert_close(model(torch.tensor([1., 2.])), torch.tensor([3., 7.]))
    model.reject = None
    ai.install_from_file(model, path)
    torch.testing.assert_close(model(torch.tensor([1., 2.])), torch.tensor([12., 16.]))


@pytest.mark.parametrize('prior', [False, True])
def test_failed_module_exec_preserves_registry_and_user_bytes(owner, prior):
    path = program(owner / 'execution.py')
    name = f'_torch_graph_aten_{path.stem}'
    old = ai._load_aten_module(path) if prior else None
    if not prior:
        sys.modules.pop(name, None)
    path.write_text(path.read_text() + '\nraise RuntimeError("staged user failure")\n')
    expected = path.read_bytes()
    with pytest.raises(RuntimeError, match='staged user failure'):
        ai._load_aten_module(path)
    assert sys.modules.get(name) is old
    assert (name in sys.modules) is prior
    assert path.read_bytes() == expected


def test_uninstall_failure_restores_installed_artifact(owner):
    model = RejectBinding()
    ai.install_from_file(model, program(owner / 'uninstall.py'))
    before = binding_tables(model)
    model.reject = '_aten_installed'
    with pytest.raises(RuntimeError, match='interrupted activation'):
        uninstall(model)
    assert_same_bindings(model, before)
    torch.testing.assert_close(model(torch.tensor([1., 2.])), torch.tensor([3., 7.]))


def test_invalid_user_edit_refuses_recapture(owner):
    model = nn.Linear(2, 2)
    x = torch.tensor([[1., 2.]])
    torch.compile(model)(x)
    paths = list(owner.glob('*.py'))
    assert len(paths) == 1
    path = paths[0]
    source, meta = b'def forward(', path.with_suffix('.meta').read_bytes()
    path.write_bytes(source)
    with pytest.raises(RuntimeError, match='refusing to recapture'):
        torch.compile(model)(x)
    assert path.read_bytes() == source
    assert path.with_suffix('.meta').read_bytes() == meta


@pytest.mark.parametrize('factory', ['precreated', 'new_factory'])
def test_other_thread_makes_both_managed_artifacts(owner, monkeypatch, factory):
    def first(x):
        return x * 2

    def second(x):
        return x + 3

    a = torch.compile(first, backend='aot_eager')
    b = torch.compile(second, backend='aot_eager') if factory == 'precreated' else None
    entered, release, started = threading.Event(), threading.Event(), threading.Event()
    capture = export.capture_aten_graphs

    def paused(fn, *args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(10), 'private first capture did not release'
        return capture(fn, *args, **kwargs)

    monkeypatch.setattr(export, 'capture_aten_graphs', paused)
    x = torch.tensor([1., 2.])

    def other():
        started.set()
        compiled = b or torch.compile(second, backend='aot_eager')
        return compiled(x)

    with ThreadPoolExecutor(max_workers=2) as pool:
        future_a = pool.submit(a, x)
        assert entered.wait(10)
        future_b = pool.submit(other)
        assert started.wait(10)
        # Give the other entry a chance to encounter the active owner.
        # Its artifact population, checked below, is the success criterion.
        threading.Event().wait(0.05)
        release.set()
        torch.testing.assert_close(future_a.result(timeout=20), torch.tensor([2., 4.]))
        torch.testing.assert_close(future_b.result(timeout=20), torch.tensor([4., 5.]))
    paths = sorted(owner.glob('*.py'))
    assert len(paths) == 2, [path.name for path in paths]
    # Consume both actual persisted programs, not only proxy output/flags.
    emitted_outputs = []
    for path in paths:
        module = ai._load_aten_module(path)
        result = module.forward(x)
        emitted_outputs.append(tuple((result[0] if isinstance(result, tuple) else result).tolist()))
    assert set(emitted_outputs) == {(2., 4.), (4., 5.)}
    assert ai._capture_depth == 0
    assert torch.compile is ai._patched_compile


def test_export_bundle_and_file_activation_share_owner(owner, monkeypatch):
    model = RejectBinding()
    x = torch.tensor([1., 2.])
    path = program(owner / 'bundle.py', 1)
    ai.install_from_file(model, path)
    reference = RejectBinding()
    with ai._real_torch_compile_ctx():
        _, capture = export.capture_aten_graphs(reference, x, run_backward=True)
    entered, release, consumer_started = threading.Event(), threading.Event(), threading.Event()
    write = Path.write_text

    def paused(target, content, *args, **kwargs):
        if target == path:
            entered.set()
            assert release.wait(10)
        return write(target, content, *args, **kwargs)

    monkeypatch.setattr(Path, 'write_text', paused)

    def consume():
        consumer_started.set()
        ai.install_from_file(model, path)
        return model(x)

    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(export.export_aten_program, capture, str(path),
                             include_test_harness=False, skip_pt=True, skip_weight_stubs=True)
        assert entered.wait(10)
        reader = pool.submit(consume)
        assert consumer_started.wait(10)
        threading.Event().wait(0.05)
        release.set()
        writer.result(timeout=20)
        torch.testing.assert_close(reader.result(timeout=20), reference(x))
    metadata = json.loads(path.with_suffix('.meta').read_text())
    assert metadata['num_mutations'] == 0
    assert metadata['num_real_outputs'] == 1
    assert ai._load_aten_module(path) is not None


def _capture(cache):
    model = nn.Linear(3, 2)
    x = torch.tensor([[1., 2., 3.]], requires_grad=True)
    expected = model(x).detach().clone()
    torch.compile(model)(x)
    files = list(cache.glob('*.py'))
    assert len(files) == 1
    return model, x, expected, files[0]


@pytest.mark.parametrize('sidecar', ['missing', 'corrupt'])
def test_recapture_preserves_user_artifacts_and_installs(owner, sidecar):
    model, x, expected, path = _capture(owner)
    sentinel = b'# user work that must survive\n'
    path.write_bytes(sentinel)
    meta = path.with_suffix('.meta')
    if sidecar == 'missing':
        meta.unlink()
    else:
        meta.write_bytes(b'{broken user metadata')
    occupied = path.with_name(path.name + '.orphaned')
    occupied.write_bytes(b'older user work')
    actual = torch.compile(model)(x)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(x.grad, model.weight.detach().sum(0).unsqueeze(0))
    assert occupied.read_bytes() == b'older user work'
    assert path.with_name(path.name + '.orphaned.1').read_bytes() == sentinel
    if sidecar == 'corrupt':
        assert meta.with_name(meta.name + '.orphaned').read_bytes() == b'{broken user metadata'
    # Read/execute the new persisted source, rather than trusting capture state.
    loaded = ai._load_aten_module(path)
    assert callable(loaded.forward)
    torch.testing.assert_close(torch.compile(model)(x), expected)


@pytest.mark.parametrize('failed_suffix', ['.py', '.meta'])
def test_quarantine_failure_refuses_recapture_on_retries(owner, monkeypatch, failed_suffix):
    model, x, _, path = _capture(owner)
    source = b'# protected user source\n'
    metadata = b'{protected corrupt metadata'
    path.write_bytes(source)
    meta = path.with_suffix('.meta')
    meta.write_bytes(metadata)
    rename = Path.rename

    def fail(selected, target):
        if selected == path.with_suffix(failed_suffix):
            raise PermissionError('private injected quarantine failure')
        return rename(selected, target)

    monkeypatch.setattr(Path, 'rename', fail)
    for _ in range(2):
        with pytest.raises(RuntimeError, match='refusing to recapture'):
            torch.compile(model)(x)
        assert path.read_bytes() == source
        saved_meta = meta if meta.exists() else meta.with_name(meta.name + '.orphaned')
        assert saved_meta.read_bytes() == metadata
    monkeypatch.setattr(Path, 'rename', rename)
    actual = torch.compile(model)(x)
    torch.testing.assert_close(actual, model(x))
    assert path.with_name(path.name + '.orphaned').read_bytes() == source




class NoopWrite(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([2., 3., 4.]))
        self.register_buffer('readonly', torch.tensor(7.))
        self.register_buffer('written', torch.tensor(1.))

    def forward(self, x):
        with torch.no_grad():
            self.written.add_(x.sum() * 0)
        return (x * self.weight + self.readonly + self.written).sum()


@pytest.mark.parametrize('api', ['managed', 'one_shot', 'functionalized'])
def test_noop_install_preserves_readonly_buffer_and_gradients(owner, api):
    model = NoopWrite()
    x = torch.tensor([1., 2., 3.], requires_grad=True)
    if api == 'managed':
        forward = torch.compile(model)
    elif api == 'one_shot':
        capture_and_install(model, (x,))
        model.zero_grad(set_to_none=True)
        x.grad = None
        forward = model
    else:
        model.forward = lambda x: (x * model.weight + model.readonly + model.written).sum()
        source = owner / 'functionalized.py'
        source.write_text('''def forward(weight, readonly, written, user_input_0):
    output = (user_input_0 * weight + readonly + written).sum()
    return written, output, weight, user_input_0

def backward(weight, user_input_0, tangent):
    return user_input_0 * tangent, None, None, weight * tangent
''')
        module = ai._load_aten_module(source)
        paths = ['weight', 'readonly', 'written']
        with pytest.raises(RuntimeError, match='exact identity'):
            _resolve_mutated_buffers(model, paths + [None], [], 1, ['written'])
        writers = _resolve_mutated_buffers(model, paths + [None], [(4, [2])], 1, [])
        install(model, module, param_paths=paths, num_mutations=1,
                mutated_buffers=writers, validate=False)
        forward = model
    output = forward(x)
    torch.testing.assert_close(output, torch.tensor(44.))
    output.backward()
    torch.testing.assert_close(x.grad, torch.tensor([2., 3., 4.]))
    torch.testing.assert_close(model.weight.grad, torch.tensor([1., 2., 3.]))
    assert model.readonly.item() == 7.
    assert model.written.item() == 1.
