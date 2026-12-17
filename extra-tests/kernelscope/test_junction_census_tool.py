"""scripts/junction_census.py and its pytest plugin: resume identity, receipts, call records, the golden."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'studio' / 'kernelscope' / 'scripts'


@pytest.fixture
def census(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import junction_census
    return junction_census


@pytest.fixture
def plugin(census):
    import junction_census_plugin
    return junction_census_plugin


FIXED = {'nvcc_version': 'fixed', 'bundle_pins_sha256': 'fixed', 'schema_sha256': {'sm_120a': 'fixed'}}


def _git(root, *args):
    return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *args], cwd=root,
                          capture_output=True, check=True, timeout=30).stdout


def _repo(tmp_path):
    root = tmp_path / 'repo'
    (root / 'studio/kernelscope/demos/inline_sass').mkdir(parents=True)
    (root / 'skeleton.cubin').write_bytes(bytes(64))
    _git(root, 'init', '-q')
    _git(root, 'add', 'skeleton.cubin')
    _git(root, 'commit', '-qm', 'base')
    return root


def _item(plugin, source, arch='sm_120a'):
    nodeid = f'tests/test_inline_sass_marker_elision.py::{plugin.TEST}[{source.stem}-{arch}]'
    return SimpleNamespace(name=f'{plugin.TEST}[{source.stem}-{arch}]', nodeid=nodeid,
                           callspec=SimpleNamespace(params={'source': source, 'arch': arch}))


def _config(tree):
    return SimpleNamespace(_junction_tree=tree, _junction_provenance={},
                           hook=SimpleNamespace(pytest_deselected=lambda **kw: None))


def test_tree_identity_sees_untracked_corpus_files_and_binary_bytes(plugin, tmp_path):
    root = _repo(tmp_path)
    source = root / 'studio/kernelscope/demos/inline_sass/new_input.cu'
    source.write_text('__global__ void k() { __sass__() { NOP } }')
    first = plugin._tree(root)
    source.write_text('__global__ void k() { __sass__() { NOP; NOP } }')
    assert plugin._tree(root) != first
    cubin = root / 'skeleton.cubin'
    cubin.write_bytes(bytes(63) + b'\x01')
    one = plugin._tree(root)
    cubin.write_bytes(bytes(63) + b'\x02')
    assert plugin._tree(root) != one


def test_resume_reruns_an_edited_input_and_keeps_a_matching_one(plugin, census, tmp_path, monkeypatch):
    monkeypatch.setenv('KSCOPE_JUNCTION_CENSUS', str(tmp_path / 'receipts'))
    monkeypatch.setattr(census, 'provenance', lambda arch: FIXED)
    source = tmp_path / 'input.cu'
    source.write_text('one')
    config = _config({'head': 'h'})
    item = _item(plugin, source)
    plugin._write_receipt(plugin._receipt_path(item.nodeid), plugin._identity(config, item))
    items = [item]
    plugin.pytest_collection_modifyitems(config, items)
    assert items == [] and config._junction_all_done
    source.write_text('two')
    items = [item]
    plugin.pytest_collection_modifyitems(_config({'head': 'h'}), items)
    assert items == [item]


def test_a_partial_receipt_reruns_its_input(plugin, census, tmp_path, monkeypatch):
    monkeypatch.setenv('KSCOPE_JUNCTION_CENSUS', str(tmp_path))
    monkeypatch.setattr(census, 'provenance', lambda arch: FIXED)
    source = tmp_path / 'input.cu'
    source.write_text('one')
    item = _item(plugin, source)
    plugin._receipt_path(item.nodeid).write_text('{"source": "input.cu",')
    items = [item]
    config = _config({'head': 'h'})
    plugin.pytest_collection_modifyitems(config, items)
    assert items == [item] and not config._junction_all_done


def test_receipt_write_leaves_only_the_whole_receipt(plugin, tmp_path):
    path = tmp_path / 'r' / 'one.json'
    plugin._write_receipt(path, {'a': 1})
    assert json.loads(path.read_text()) == {'a': 1}
    assert [p.name for p in path.parent.iterdir()] == ['one.json']


def _fake_junction(*, raises=None, missing=None):
    """A stand-in for sass_sched.junction: required_stall calls one phase and two verifier rounds, and
    recorded_walks answers the settle's gate."""
    def phase(*args):
        return 1
    names = {'fast': ('constraints',), 'guard_law': ('guard_spacing_records',),
             'tryalloc_drain': ('alloc_drain_records',), 'law_windows': ('law_opaque_records', 'law_graph')}
    junction = SimpleNamespace(**{m: SimpleNamespace(**{n: phase for n in ns if n != missing})
                                  for m, ns in names.items()})

    def required_stall(engine, texts, his, row, addrs):
        junction.fast.constraints()
        engine._verify_impl()
        engine._verify_impl()
        if raises:
            raise raises
        return 7
    junction.required_stall = required_stall
    junction.recorded_walks = lambda engine, texts, his, addrs: frozenset({0})
    return junction, phase


class _Engine:
    def _verify_impl(self):
        return None


def test_every_model_call_is_recorded_including_a_refused_one(plugin, monkeypatch):
    monkeypatch.setattr(plugin, '_SEEN_ARCHES', set())
    junction, _ = _fake_junction(raises=ValueError('junction_model: unresolved'))
    engine = _Engine()
    with plugin._Calls('sm_120a', junction=junction) as calls:
        with pytest.raises(ValueError):
            junction.required_stall(engine, ['A', 'B'], [0, 0], 0, None)
    ok_junction, _ = _fake_junction()
    with plugin._Calls('sm_120a', junction=ok_junction) as more:
        assert ok_junction.required_stall(engine, ['A'], [0], 0, None) == 7
        assert ok_junction.recorded_walks(engine, ['A'], [0], None) == {0}
    refused, = calls.calls
    assert refused['outcome'] == 'ValueError' and refused['need'] is None
    assert refused['first_in_process'] and refused['rounds'] == 2
    assert refused['phases']['seed']['calls'] == 1 and refused['cpu_ms'] >= 0
    later, walked = more.calls
    assert later['outcome'] == 'ok' and later['need'] == 7 and not later['first_in_process']
    assert walked['kind'] == 'walks' and walked['outcome'] == 'ok' and walked['cpu_ms'] >= 0
    assert '_verify_impl' not in vars(engine)


def test_a_failed_patch_restores_the_phases_it_patched(plugin, monkeypatch):
    monkeypatch.setattr(plugin, '_SEEN_ARCHES', set())
    junction, phase = _fake_junction(missing='law_graph')
    engine = _Engine()
    with plugin._Calls('sm_120a', junction=junction) as calls:
        with pytest.raises(AttributeError):
            junction.required_stall(engine, ['A'], [0], 0, None)
    assert junction.fast.constraints is phase and junction.law_windows.law_opaque_records is phase
    assert '_verify_impl' not in vars(engine)
    assert calls.calls[0]['outcome'] == 'AttributeError'


class _SlowEngine:
    def __init__(self, stop):
        self.stop = stop

    def _verify_impl(self):
        self.stop.wait(0.2)  # waits on this thread while another thread burns CPU


def test_model_cpu_time_is_the_calling_threads(plugin, monkeypatch):
    import threading
    monkeypatch.setattr(plugin, '_SEEN_ARCHES', set())
    stop = threading.Event()

    def spin():
        while not stop.is_set():
            pass
    junction, _ = _fake_junction()
    burner = threading.Thread(target=spin)
    burner.start()
    try:
        with plugin._Calls('sm_120a', junction=junction) as calls:
            junction.required_stall(_SlowEngine(stop), ['A'], [0], 0, None)
    finally:
        stop.set()
        burner.join()
    call, = calls.calls
    assert call['wall_ms'] >= 300 and call['cpu_ms'] < 100, call


def _receipt(**kw):
    receipt = {'tree': {'head': 'h'}, 'source': 'input.cu', 'arch': 'sm_120a', 'ok': True, 'code': 'ok',
               'provenance': FIXED, 'functions': [], 'model_calls': []}
    receipt.update(kw)
    return receipt


def test_golden_refuses_built_inputs_without_byte_hashes(census, tmp_path):
    directory = tmp_path / 'receipts'
    directory.mkdir()
    (directory / 'one.json').write_text(json.dumps(_receipt()))
    golden = tmp_path / 'golden.json'
    assert census.main(['golden', str(directory), '--write', str(golden)]) == 2
    assert not golden.exists()
    (directory / 'one.json').write_text(json.dumps(_receipt(text_sha256={'k': 'a'})))
    assert census.main(['golden', str(directory), '--write', str(golden)]) == 0
    (directory / 'one.json').write_text(json.dumps(_receipt()))
    assert census.main(['golden', str(directory), '--check', str(golden)]) == 2


def test_golden_check_finds_one_changed_function(census, tmp_path):
    directory = tmp_path / 'receipts'
    directory.mkdir()
    before, after = hashlib.sha256(bytes(16)).hexdigest(), hashlib.sha256(bytes(15) + b'\x01').hexdigest()
    (directory / 'one.json').write_text(json.dumps(_receipt(text_sha256={'k': before})))
    golden = tmp_path / 'golden.json'
    assert census.main(['golden', str(directory), '--write', str(golden)]) == 0
    assert census.main(['golden', str(directory), '--check', str(golden)]) == 0
    (directory / 'one.json').write_text(json.dumps(_receipt(text_sha256={'k': after})))
    assert census.main(['golden', str(directory), '--check', str(golden)]) == 1


def test_golden_check_without_a_golden_is_one_line(census, tmp_path, capsys):
    directory = tmp_path / 'receipts'
    directory.mkdir()
    (directory / 'one.json').write_text(json.dumps(_receipt(text_sha256={'k': 'a'})))
    assert census.main(['golden', str(directory), '--check', str(tmp_path / 'none.json')]) == 2
    err = capsys.readouterr().err
    assert err.count('\n') == 1 and 'none.json' in err


def test_build_counts_only_keep_reasons_and_reads_recorded_provenance(census, tmp_path):
    directory = tmp_path / 'receipts'
    directory.mkdir()
    fn = {'name': 'k', 'removed': 1, 'folds': [], 'stall_total': 3, 'keeps': [
        'function k: dead-producer sweep skipped (regflow off)',
        'function k: kept the dead row at row 4: control_predecessor',
        'function k: kept the dead row at row 9: control_predecessor']}
    calls = [{'cpu_ms': 1.0, 'rounds': 1, 'first_in_process': True, 'phases': {}, 'outcome': 'ValueError'}]
    (directory / 'one.json').write_text(json.dumps(_receipt(functions=[fn], model_calls=calls)))
    out = tmp_path / 'census.json'
    assert census.main(['build', str(directory), str(out)]) == 0
    built = json.loads(out.read_text())
    assert built['arches']['sm_120a']['keeps'] == {'control_predecessor': 2}
    assert built['arches']['sm_120a']['model_outcomes'] == {'ValueError': 1}
    assert built['nvcc_version'] == 'fixed' and built['schema_sha256'] == {'sm_120a': 'fixed'}


def test_a_fully_resumed_run_succeeds(plugin, tmp_path):
    """A census whose every input already has a receipt exits 0, although pytest ran no test."""
    corpus = tmp_path / 'corpus'
    corpus.mkdir()
    source = corpus / 'input.cu'
    source.write_text('one')
    (corpus / 'test_census.py').write_text(
        'import pytest\nfrom pathlib import Path\n'
        "@pytest.mark.parametrize('arch', ['sm_120a'])\n"
        f"@pytest.mark.parametrize('source', [Path({str(source)!r})], ids=lambda p: p.stem)\n"
        f'def {plugin.TEST}(source, arch):\n    pass\n\n\ndef test_other():\n    pass\n')
    receipts = tmp_path / 'receipts'
    env = dict(os.environ, KSCOPE_JUNCTION_CENSUS=str(receipts),
               PYTHONPATH=os.pathsep.join(filter(None, [str(SCRIPTS), os.environ.get('PYTHONPATH')])))
    nodeid = f'test_census.py::{plugin.TEST}[input-sm_120a]'
    probe = ('import json, sys, types, junction_census_plugin as p\n'
             'c = types.SimpleNamespace(_junction_tree=p._tree(), _junction_provenance={})\n'
             'i = types.SimpleNamespace(callspec=types.SimpleNamespace(params={"source": sys.argv[1], '
             '"arch": "sm_120a"}))\n'
             'p._write_receipt(p._receipt_path(sys.argv[2]), p._identity(c, i))\n')
    subprocess.run([sys.executable, '-c', probe, str(source), nodeid], env=env, check=True, timeout=60)
    argv = [sys.executable, '-m', 'pytest', '-q', '-p', 'junction_census_plugin', '-p', 'no:cacheprovider',
            str(corpus / 'test_census.py'), '-k', 'not test_other']
    done = subprocess.run(argv, cwd=corpus, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    assert '2 deselected' in done.stdout, done.stdout
    source.write_text('two')
    rerun = subprocess.run(argv + ['--collect-only'], cwd=corpus, env=env, capture_output=True, text=True,
                           timeout=60)
    assert rerun.returncode == 0 and nodeid in rerun.stdout, rerun.stdout + rerun.stderr
