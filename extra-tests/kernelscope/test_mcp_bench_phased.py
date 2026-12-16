from __future__ import annotations
from kerneltools import phased
from lineinfo_split.mcp_bench import abba_one_round_why, abba_plan


def test_a_phased_block_stays_whole_in_every_round():
    bench = {"phased": {"measure_ms": 500, "interval_ms": 50}, "warmup": 10, "power": "raw"}
    first, copies = abba_plan(bench, 4)
    assert first == bench and "benchtime" not in first
    assert [side for side, _b in copies] == [1, 0, 0, 1, 1, 0]
    assert all(b == bench and b is not bench for _side, b in copies)

    assert phased.check_bench(first) == phased.validate(bench["phased"])
    for _side, b in copies:
        phased.check_bench(b)

    assert abba_one_round_why(bench, 1000) is None


def test_an_unphased_block_is_still_split():
    first, copies = abba_plan({"benchtime": 1.0, "warmup": 10}, 4)
    assert first == {"benchtime": 0.25, "warmup": 10}
    assert all(b == {"benchtime": 0.25, "warmup": 3} for _side, b in copies)
    assert abba_one_round_why({"benchtime": 0.02}, 4) is not None
