"""Observe the audit's emitted hazard report with explicit loop touchers."""
import pickle
from unittest import mock

import pytest

import lc_verify


@pytest.mark.parametrize('dep,reads,writes,score,expected', [
    ('raw', [['R1']], [['R1']], None, 1),
    ('waw', [[]], [['R1']], None, 1),
    ('war', [['R1'], ['R1'], []], [['R1'], [], []], None, 1),
    ('raw', [['R1']], [['R1']], (0, 2), 0),
    ('war', [['R1']], [['R1']], (0, 3), 0),
    ('raw', [[], ['R1'], []], [['R1'], [], ['R1']], None, 0),
])
def test_carried_report(tmp_path, dep, reads, writes, score, expected):
    n = len(reads)
    metas = [(set(rd), set(wr), 'IADD3', 'IADD3', False)
             for rd, wr in zip(reads, writes)]
    ctrls = [[1, 0, 7, 7, 0, 0] for _ in reads]
    if score:
        ctrls[score[0]][score[1]] = 0
    k = dict(arch='sm_90a', name='explicit_loop', texts=['IADD3'] * n,
             his=[0] * n, addrs=list(range(n)))
    inv = dict(metas=metas, ctrls=ctrls, acts=[10] * n,
               fsigs=['IADD3'] * n)
    path = tmp_path / 'chunk.pkl'
    path.write_bytes(pickle.dumps([k]))
    with mock.patch.object(lc_verify.sched_pool, 'get_tables',
                           return_value=mock.Mock(arch='sm_90a')), \
         mock.patch.object(lc_verify.sched_cache, 'load_kernel_invariants',
                           return_value=inv), \
         mock.patch.object(lc_verify, 'refine_metas', side_effect=lambda t, m: m), \
         mock.patch.object(lc_verify.kernel_predict, 'predict_kernel',
                           return_value=[1] * n), \
         mock.patch.object(lc_verify.stall_loops, 'iter_loop_bodies',
                           return_value=[(0, n - 1)]), \
         mock.patch.object(lc_verify, 'floor_for', return_value=20):
        counts, report = lc_verify.verify_chunk((str(path), None, True, (dep,)))
    assert counts[('HAZARD', dep, 'sm_90a')] == expected, report
    assert counts[('meta', 'kern', '-')] == 1
    assert not counts[('meta', 'err', '-')]
    if expected:
        assert any(f'{dep.upper()} IADD3@' in line for line in report)
