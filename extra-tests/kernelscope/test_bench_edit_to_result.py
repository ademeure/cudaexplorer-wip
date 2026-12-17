"""scripts/bench_edit_to_result.py's edits, the part a hand run on a scratch serve depends on: each sample's edit
is new machine code, so the serve has never seen the bytes it builds and the oracle gate's nvdisasm runs every
sample. The bench drives a real page; it is a tool a lane runs by hand, and no release runs it."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "studio" / "kernelscope" / "scripts" / "bench_edit_to_result.py"


@pytest.fixture
def bench():
    spec = importlib.util.spec_from_file_location("bench_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_new_bytes_every_edit(bench):
    from lineinfo_split.serve.kernel_templates import render
    sass = render(bench.TEMPLATES["a"], "k")
    plain = render(bench.TEMPLATES["b_plain"], "k")
    for scenario, text in (("a", sass), ("b", sass), ("b_plain", plain)):
        one = bench.edit_source(scenario, text, 0x1234)
        two = bench.edit_source(scenario, one, 0x5678)
        assert one != text and two != one and two.count("\n") == one.count("\n"), scenario
        assert "0x5678" in two or "22136.0f" in two, scenario
    # a: the one line the bench owns sits inside the block, after the shared load, with each sample's value
    a2 = bench.edit_source("a", bench.edit_source("a", sass, 1), 2)
    block = a2.split("__sass__(", 1)[1]
    assert block.count("// bench: new bytes") == 1 and "IADD3 $u[3], PT, PT, $imax, 0x2, RZ" in block
    assert block.index("LDS $u[2]") < block.index("IADD3 $u[3]") < block.index("}")
