import ast
import pytest
from torch_graph.standalone import _build_user_insert, _build_loader_fn


# Positions come from metadata; data indices and emitted order follow enumeration.
@pytest.mark.parametrize(("positions", "expected"), [
    ([], ""),
    ([0], "    fw_in[0] = data[0]"),
    ([2, 5], "    fw_in[2] = data[0]\n    fw_in[5] = data[1]"),
    ([3], "    fw_in[3] = data[0]"),
    ([5, 1, 3], "    fw_in[5] = data[0]\n    fw_in[1] = data[1]\n    fw_in[3] = data[2]"),
    ([7], "    fw_in[7] = data[0]"),
    ([0, 2], "    fw_in[0] = data[0]\n    fw_in[2] = data[1]"),
])
def test_user_insert(positions, expected):
    info = [{"position": position, "name": "ignored_name"} for position in positions]
    source = _build_user_insert(info)
    assert source == expected
    if positions:
        ast.parse("def run(fw_in, data):\n" + source)


def test_loader_source_contract():
    source = _build_loader_fn()
    ast.parse(source)
    # Dummy SymInts must be 1: zero breaks divisors; real shapes misbind replay.
    for fragment in ("def _load(filename):", "symint_names", "s\\d+",
                     "spec_from_file_location", "module_from_spec", "CACHE / filename",
                     "return mod", "setattr(mod, name, 1)"):
        assert fragment in source, fragment
