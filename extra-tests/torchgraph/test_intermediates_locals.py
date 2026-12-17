"""Intermediate verification must survive GraphModule pickle instability.

torch.save/torch.load of a GraphModule re-traces its generated code, which
REGENERATES node names (aot's ``topk`` loads back as ``topk_default``) and
can CONSTANT-FOLD live regions fed by tensor constants. Harnesses therefore
verify recorded intermediates against the exported code's own locals
(``_tg_record(locals())`` hook) under capture-time names — never against a
re-executed pickle. Found on DSV4-Flash's baked-MoE block, where a rename
collision compared the indexer topk's getitem against the GATE topk's
values (false FAIL); a fragment also lost ~100 live nodes to folding.
"""
import re
import subprocess
import sys

import torch

from torch_graph.export import capture_aten_graphs, export_aten_program


class _TwoTopk(torch.nn.Module):
    """Two topk calls -> aot names them 'topk'/'topk_1', which a pickle
    round-trip renames to 'topk_default'/'topk_default_1' — the exact shape
    of the DSV4 collision."""

    def forward(self, x):
        v1, i1 = torch.topk(x, 3)
        v2, i2 = torch.topk(v1 * 2.0, 2)
        return v2.sum() + i2.float().sum() + i1.float().sum()


def test_harness_verifies_intermediates_from_locals(tmp_path):
    torch.manual_seed(0)
    torch._dynamo.reset()
    _, capture = capture_aten_graphs(_TwoTopk(), torch.randn(8),
                                     run_backward=False,
                                     record_real_tensors=True)
    assert len(capture.forward_graphs) == 1
    node_names = {n.name for n in
                  capture.forward_graphs[0].graph_module.graph.nodes}
    assert "topk" in node_names and "topk_1" in node_names, node_names

    py = tmp_path / "two_topk.py"
    export_aten_program(capture, str(py), skip_weight_stubs=False)

    r = subprocess.run([sys.executable, str(py), "--cpu"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    m = re.search(r"Forward intermediates: (\d+)/(\d+) match, (\d+) missing",
                  r.stdout)
    assert m, r.stdout
    ok, total, missing = int(m.group(1)), int(m.group(2)), int(m.group(3))
    assert ok == total and total > 0 and missing == 0, r.stdout
