"""torchgraph-opdump@2 writer: its records equal what the v1 adapter reads.

OPDUMP P2's equivalence gate: the committed P0 fixtures were written by the
v1 writer (replay_script text); running the same fixture builders with
today's writer gives v2 dumps whose ``/_meta/records`` must equal, field for
field, the records ``tg_opdump.v1`` rebuilds from the v1 files.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import pytest
import torch

import tg_opdump
from tg_opdump import read as opdump_read

FIX = Path(__file__).resolve().parent / "fixtures" / "opdump_v1"
OPDUMPS = ("mlp_fwbw", "fp8_fp16safe", "lossy_aggressive", "lossy_f32round",
           "opt_adamw", "literals_fw")


def _records(path) -> dict:
    with tg_opdump.open(path) as d:
        return opdump_read.records_to_json(d.records), d.version


def _diff(a, b, where="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{where}/{k}: only in {'v2' if k in b else 'v1'}")
            else:
                out += _diff(a[k], b[k], f"{where}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (p, q) in enumerate(zip(a, b))
                for x in _diff(p, q, f"{where}[{i}]")]
    # == alone would equate -0.0 and 0.0, 1 and 1.0, True and 1: the
    # literals a replay must keep apart. Compare type and JSON spelling.
    same = type(a) is type(b) and json.dumps(a) == json.dumps(b)
    return [] if same else [f"{where}: {str(a)[:100]!r} != {str(b)[:100]!r}"]


@pytest.mark.parametrize("stem", OPDUMPS)
def test_v2_records_equal_the_v1_adapter(stem, opdump_v2_dumps):
    v1_json, v1_version = _records(FIX / f"{stem}.h5")
    v2_json, v2_version = _records(opdump_v2_dumps[stem])
    assert (v1_version, v2_version) == (1, 2)
    diff = _diff(v1_json, v2_json)
    assert not diff, "\n".join(diff[:20])
    assert sum(len(g["ops"]) for gs in v2_json["sections"].values()
               for g in gs) > 0


def test_records_diff_catches_one_literal():
    """Positive control for the equivalence check: one changed literal."""
    a, _ = _records(FIX / "literals_fw.h5")
    b = json.loads(json.dumps(a))
    op = next(o for gs in b["sections"].values() for g in gs
              for o in g["ops"] if any(isinstance(x, float) for x in o["args"]))
    i = next(i for i, x in enumerate(op["args"]) if isinstance(x, float))
    op["args"][i] = op["args"][i] + 1.0
    assert _diff(a, b)


def test_v2_file_layout(opdump_v2_dumps):
    """v2: _meta.format + _meta/records; no /scripts store; the browse tree
    and every /tensors attribute are still there."""
    with h5py.File(opdump_v2_dumps["mlp_fwbw"], "r") as f:
        assert f["_meta"].attrs["format"] == "torchgraph-opdump@2"
        assert "records" in f["_meta"] and "scripts" not in f
        assert {"forward", "backward", "tensors"} <= set(f)
        ds = f["tensors"][sorted(f["tensors"])[0]]
        assert {"torch_dtype", "original_name", "shape"} <= set(ds.attrs)


def test_v2_default_writes_no_replay_text(tmp_path):
    from torch_graph.export import capture_aten_graphs
    from torch_graph.op_dump import dump_grouped_tensors

    torch._dynamo.reset()
    _, cap = capture_aten_graphs(torch.nn.Linear(4, 3), torch.randn(2, 4),
                                 record_real_tensors=True)
    p = tmp_path / "lin.h5"
    groups = dump_grouped_tensors(cap, str(p))
    assert groups and not any(g.replay_script for g in groups)
    texts = []
    with h5py.File(p, "r") as f:
        f.visititems(lambda _n, o: texts.append(o.attrs.get("replay_script")))
    assert not any(texts)
    with tg_opdump.open(p) as d:
        (g, *_rest) = d.groups("forward", "line")
        assert [op.call for op in g.ops][-1].startswith("torch.ops.aten.")


def test_records_hold_a_5000_op_group(tmp_path):
    """Large graphs: the records are one dataset, not attributes, so a
    5,000-op group writes and reads back (no 64 KB header limit)."""
    from torch_graph.export import capture_aten_graphs
    from torch_graph.op_dump import dump_grouped_tensors

    class Chain(torch.nn.Module):
        def forward(self, x):
            for _ in range(2500):
                x = x * 1.0001 + 0.5
            return x

    torch._dynamo.reset()
    _, cap = capture_aten_graphs(Chain(), torch.randn(4),
                                 record_real_tensors=True)
    p = tmp_path / "chain.h5"
    dump_grouped_tensors(cap, str(p), group_by="all", stats=False)
    with tg_opdump.open(p) as d:
        (g,) = d.groups("forward", "all")
        assert len(g.ops) == 5000


@pytest.mark.parametrize("was, now", [(-0.0, 0.0), (1, 1.0), (True, 1),
                                      ([1], {"tuple": [1]})])
def test_records_diff_catches_equal_but_different_literals(was, now):
    """-0.0/0.0, 1/1.0 and True/1 compare equal in Python but replay
    differently; a list is not a tuple. The equivalence check sees each."""
    assert _diff({"args": [was]}, {"args": [now]})
    assert not _diff({"args": [was]}, {"args": [was]})
