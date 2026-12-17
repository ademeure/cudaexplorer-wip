"""Measure junction CPU time while the shipped-word provenance tests run.

Run from studio/kernelscope with scripts and the unit's normal imports on
PYTHONPATH. Load this module as a pytest plugin with ``-p junction_cost`` and
set --junction-cost-dir. The baseline solver comes from --junction-baseline;
all its calls must return the same answer as the current solver.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import time

import pytest

ROOT = Path(__file__).resolve().parents[3]


def pytest_addoption(parser):
    parser.addoption('--junction-cost-dir', type=Path)
    parser.addoption('--junction-baseline', help='the git commit whose junction solver the current one must agree with')


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    output = config.getoption('--junction-cost-dir')
    if output is not None and not config.getoption('--junction-baseline'):
        raise pytest.UsageError('--junction-cost-dir needs --junction-baseline COMMIT')
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        nodes = [item.nodeid for item in items
                 if item.name.startswith('test_final_function_preserves_every_surviving_row')]
        # A setup failure must not leave an earlier passing run's receipt usable.
        for node in nodes:
            (output / (hashlib.sha256(node.encode()).hexdigest() + '.json')).unlink(missing_ok=True)
        (output / 'population.json').write_text(json.dumps(nodes) + '\n')


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_teardown(item):
    try:
        yield
    finally:
        restore = getattr(item, '_junction_cost_restore', None)
        if restore is not None:
            junction, real, patch, real_patch = restore
            junction.required_stall, patch.patch_cubin = real, real_patch


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    phases = getattr(item, '_junction_cost_phases', {})
    phases[report.when] = report.outcome
    item._junction_cost_phases = phases
    record = getattr(item, '_junction_cost_record', None)
    if record is not None and report.when == 'teardown':
        output, receipt = record
        receipt['phases'] = phases
        receipt['failed'] = set(phases) != {'setup', 'call', 'teardown'} or any(
            result != 'passed' for result in phases.values())
        key = hashlib.sha256(item.nodeid.encode()).hexdigest()
        (output / (key + '.json')).write_text(json.dumps(receipt, indent=2) + '\n')


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    output = item.config.getoption('--junction-cost-dir')
    if output is None or not item.name.startswith('test_final_function_preserves_every_surviving_row'):
        yield
        return
    from lineinfo_split.inline_sass import patch, resident
    from lineinfo_split.schedule import stall_modules
    resident.scheduler(item.callspec.params['arch'], 'nvidia_mimicry')
    junction = stall_modules('sass_sched.junction')['sass_sched.junction']
    output.mkdir(parents=True, exist_ok=True)
    source = subprocess.check_output(['git', 'show', item.config.getoption('--junction-baseline')
        + ':sass-isa/tools/stall/sass_sched/junction.py'], cwd=ROOT)
    reference_path = output / 'reference_solver.py'
    reference_path.write_bytes(source)
    spec = importlib.util.spec_from_file_location('sass_sched._junction_cost_reference', reference_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    real, real_patch = junction.required_stall, patch.patch_cubin
    calls, hashes = [], []

    def measured(engine, texts, his, row, addrs):
        start = time.process_time_ns()
        got = real(engine, texts, his, row, addrs)
        after = time.process_time_ns() - start
        start = time.process_time_ns()
        before_answer = old.required_stall(engine, texts, his, row, addrs)
        before = time.process_time_ns() - start
        assert got == before_answer, (item.nodeid, row, got, before_answer)
        calls.append({'after_cpu_ms': after / 1e6, 'before_cpu_ms': before / 1e6})
        return got

    def patched(*args, **kwargs):
        result = real_patch(*args, **kwargs)
        if result.cubin:
            hashes.append(hashlib.sha256(result.cubin).hexdigest())
        return result

    junction.required_stall, patch.patch_cubin = measured, patched
    item._junction_cost_restore = junction, real, patch, real_patch
    try:
        outcome = yield
    finally:
        junction.required_stall, patch.patch_cubin = real, real_patch
    path = item.funcargs['tmp_path'] / 'provenance.json'
    receipt = json.loads(path.read_text()) if path.exists() else {}
    receipt.update(source=str(item.callspec.params['source'].relative_to(ROOT / 'studio/kernelscope')),
        arch=item.callspec.params['arch'], model_cost=calls, cubins=hashes,
        failed=bool(outcome.excinfo), baseline_solver_sha256=hashlib.sha256(source).hexdigest())
    receipt['nodeid'] = item.nodeid
    item._junction_cost_record = output, receipt


def summary(values):
    values = sorted(values)
    return {'count': len(values), 'p50': statistics.median(values),
        'p95': values[min(len(values) - 1, int(.95 * len(values)))], 'max': max(values)}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipts', type=Path)
    args = parser.parse_args()
    population = json.loads((args.receipts / 'population.json').read_text())
    rows = [json.loads((args.receipts / (hashlib.sha256(node.encode()).hexdigest() + '.json'))
                      .read_text()) for node in population]
    assert rows and not any(r['failed'] for r in rows)
    assert {r['nodeid'] for r in rows} == set(population)
    for arch in sorted({r['arch'] for r in rows}):
        cells = [r for r in rows if r['arch'] == arch and r['model_cost']]
        print(arch, json.dumps({owner: summary([sum(c[owner + '_cpu_ms'] for c in r['model_cost'])
            for r in cells]) for owner in ('before', 'after')}))
