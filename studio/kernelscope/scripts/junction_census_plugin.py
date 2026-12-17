"""The pytest plugin behind scripts/junction_census.py: one receipt per inline SASS corpus input.

It wraps tests/test_inline_sass_marker_elision.py's test_final_function_preserves_every_surviving_row.
That test checks every shipped function and writes its provenance receipt to its tmp_path. This plugin
adds the junction model's calls to it, then stores it under $KSCOPE_JUNCTION_CENSUS, named by the test's
node id. A model call records the CPU time of the thread that made it, its raise rounds (the verifier walks
it ran), the CPU time of each phase it called directly, whether it was the first call on its arch in the
process, and its outcome (``ok`` or the name of the exception it raised).

A receipt also records what it was built from: the tree (the commit, the uncommitted diff and the
untracked files under the corpus directories), the input's own bytes, and the toolkit and pins
(junction_census.provenance). A rerun skips an input only when all of these still match, so a stopped
census resumes and an edited input runs again.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from rsi_core.io import atomic_write_json

import junction_census

TEST = 'test_final_function_preserves_every_surviving_row'
ROOT = Path(__file__).resolve().parents[3]
# The directories the corpus test globs its inputs and include files from, relative to the repo root.
CORPUS_DIRS = ('studio/kernelscope/demos', 'studio/kernelscope/tests/kernels')
_SEEN_ARCHES: set[str] = set()


def _out() -> Path:
    out = os.environ.get('KSCOPE_JUNCTION_CENSUS')
    if not out:
        raise pytest.UsageError('junction_census_plugin needs KSCOPE_JUNCTION_CENSUS (the receipt directory)')
    return Path(out)


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(['git', *args], cwd=root, capture_output=True, check=True, timeout=60).stdout


def _tree(root: Path = ROOT) -> dict:
    """The commit, the uncommitted diff and the untracked corpus files the receipts come from, so
    receipts of two trees never mix. The diff is binary so that two edits of a cubin differ."""
    head = _git(root, 'rev-parse', 'HEAD').decode().strip()
    diff = _git(root, 'diff', 'HEAD', '--binary')
    untracked = hashlib.sha256()
    names = _git(root, 'ls-files', '--others', '--exclude-standard', '-z', '--', *CORPUS_DIRS)
    for name in sorted(n for n in names.split(b'\0') if n):
        untracked.update(name + b'\0')
        try:
            untracked.update(hashlib.sha256((root / os.fsdecode(name)).read_bytes()).digest())
        except OSError:
            untracked.update(b'unreadable')
    return {'head': head, 'diff_sha256': hashlib.sha256(diff).hexdigest(),
            'untracked_sha256': untracked.hexdigest()}


def _receipt_path(nodeid: str) -> Path:
    return _out() / (hashlib.sha256(nodeid.encode()).hexdigest() + '.json')


def _provenance(config, arch: str) -> dict:
    cache = config._junction_provenance
    if arch not in cache:
        cache[arch] = junction_census.provenance(arch)
    return cache[arch]


def _identity(config, item) -> dict:
    """What a receipt for this item must have been built from for a rerun to reuse it."""
    params = item.callspec.params
    return {'tree': config._junction_tree,
            'input_sha256': hashlib.sha256(Path(params['source']).read_bytes()).hexdigest(),
            'provenance': _provenance(config, params['arch'])}


def _read_receipt(path: Path) -> dict | None:
    """The receipt at path, or None when there is none or it does not parse (a write that was stopped)."""
    try:
        receipt = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return receipt if isinstance(receipt, dict) else None


def _write_receipt(path: Path, receipt: dict) -> None:
    """Write the receipt whole, so a stopped write leaves no partial receipt (0600 as before; unflushed,
    since a lost receipt only redoes its input)."""
    atomic_write_json(path, receipt, indent=2, newline=True, fsync=False, create_mode=0o600, mkdir=True)


def pytest_configure(config):
    config._junction_tree = _tree()
    config._junction_provenance = {}
    config._junction_all_done = False


# Last, so that -k and -m have already deselected what they will: the rest decides whether every
# selected input was already done.
@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    done, keep = [], []
    for item in items:
        if item.name.startswith(TEST):
            receipt = _read_receipt(_receipt_path(item.nodeid))
            identity = _identity(config, item)
            if receipt is not None and all(receipt.get(k) == v for k, v in identity.items()):
                done.append(item)
                continue
        keep.append(item)
    if done:
        config.hook.pytest_deselected(items=done)
        items[:] = keep
    config._junction_all_done = bool(done) and not keep


def pytest_sessionfinish(session, exitstatus):
    # A census whose every input already has a receipt runs no test, and that is a finished census.
    if exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED and session.config._junction_all_done:
        session.exitstatus = pytest.ExitCode.OK


class _Calls:
    """Measure every junction model call, and each phase it calls itself."""

    PHASES = (('fast', 'constraints', 'seed'), ('guard_law', 'guard_spacing_records', 'guard'),
              ('tryalloc_drain', 'alloc_drain_records', 'drain'),
              ('law_windows', 'law_opaque_records', 'opaque'), ('law_windows', 'law_graph', 'graph'))

    def __init__(self, arch, junction=None):
        if junction is None:
            from sass_sched import junction
        self.junction, self.arch, self.calls = junction, arch, []
        self.real = junction.required_stall
        self.real_walks = junction.recorded_walks

    def _timed(self, fn, phase, code, sink):
        def wrapped(*args, **kw):
            if sys._getframe(1).f_code is not code:
                return fn(*args, **kw)
            start = time.thread_time_ns()
            try:
                return fn(*args, **kw)
            finally:
                rec = sink.setdefault(phase, {'calls': 0, 'cpu_ms': 0.0})
                rec['calls'] += 1
                rec['cpu_ms'] += (time.thread_time_ns() - start) / 1e6
        return wrapped

    def __enter__(self):
        junction, code = self.junction, self.real.__code__

        def measured(engine, texts, his, row, addrs):
            phases, patched, verify_set = {}, [], False
            cold = self.arch not in _SEEN_ARCHES
            _SEEN_ARCHES.add(self.arch)
            call = {'rows': len(texts), 'need': None, 'outcome': 'ok', 'first_in_process': cold,
                    'phases': phases}
            start, wall = time.thread_time_ns(), time.perf_counter_ns()
            try:
                for module, name, phase in self.PHASES:
                    mod = getattr(junction, module)
                    fn = getattr(mod, name)
                    patched.append((mod, name, fn))
                    setattr(mod, name, self._timed(fn, phase, code, phases))
                engine._verify_impl = self._timed(type(engine)._verify_impl.__get__(engine), 'verify', code, phases)
                verify_set = True
                call['need'] = self.real(engine, texts, his, row, addrs)
                return call['need']
            except BaseException as exc:
                call['outcome'] = type(exc).__name__
                raise
            finally:
                call['cpu_ms'] = (time.thread_time_ns() - start) / 1e6
                call['wall_ms'] = (time.perf_counter_ns() - wall) / 1e6
                call['rounds'] = phases.get('verify', {}).get('calls', 0)
                if verify_set:
                    del engine._verify_impl
                for mod, name, fn in reversed(patched):
                    setattr(mod, name, fn)
                self.calls.append(call)

        def walks(engine, texts, his, addrs):
            # the once-per-function record walk the settle runs before its solves
            call = {'kind': 'walks', 'rows': len(texts), 'need': None, 'outcome': 'ok',
                    'first_in_process': False, 'phases': {}, 'rounds': 0}
            start, wall = time.thread_time_ns(), time.perf_counter_ns()
            try:
                return self.real_walks(engine, texts, his, addrs)
            except BaseException as exc:
                call['outcome'] = type(exc).__name__
                raise
            finally:
                call['cpu_ms'] = (time.thread_time_ns() - start) / 1e6
                call['wall_ms'] = (time.perf_counter_ns() - wall) / 1e6
                self.calls.append(call)

        junction.required_stall = measured
        junction.recorded_walks = walks
        return self

    def __exit__(self, *exc):
        self.junction.required_stall = self.real
        self.junction.recorded_walks = self.real_walks


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    if not item.name.startswith(TEST):
        yield
        return
    from kerneltools.sassedit import sched
    arch = item.callspec.params['arch']
    identity = _identity(item.config, item)
    sched.load_sched_engine(arch)  # imports sass_sched; the first junction call still pays its own warm-up
    with _Calls(arch) as calls:
        yield
    tmp = item.funcargs.get('tmp_path')
    if tmp is not None and (tmp / 'provenance.json').is_file():
        receipt = json.loads((tmp / 'provenance.json').read_text())
        receipt['model_calls'] = calls.calls
        receipt.update(identity)
        receipt['nodeid'] = item.nodeid
        _write_receipt(_receipt_path(item.nodeid), receipt)
