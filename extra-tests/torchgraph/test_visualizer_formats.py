import tempfile
from types import SimpleNamespace

import h5py
import torch
import torch.nn as nn
from torch.fx import symbolic_trace

from torch_graph.visualizer import GraphVisualizer


class TinyModule(nn.Module):
    def forward(self, x):
        return torch.relu(x) + 1


def test_visualizer_supports_only_html_json():
    gm = symbolic_trace(TinyModule())
    viz = GraphVisualizer(gm)

    assert not hasattr(GraphVisualizer, "to_dot")
    assert not hasattr(GraphVisualizer, "save_dot")
    assert not hasattr(GraphVisualizer, "to_ascii")
    assert not hasattr(GraphVisualizer, "to_mermaid")

    html = viz.to_html()
    assert "FX Graph Viewer" in html

    graph_json = viz.to_json()
    assert "nodes" in graph_json
    assert "code" in graph_json
    add_node = next(node for node in graph_json["nodes"] if node["name"] == "add")
    assert add_node["op"] == "add"
    assert add_node["fx_op"] == "call_function"


def test_visualizer_combined_json_adds_backward_users():
    class ForwardModule(nn.Module):
        def forward(self, x):
            relu = torch.relu(x)
            sig = torch.sigmoid(x)
            out = relu + sig
            return out, relu, sig

    class BackwardModule(nn.Module):
        def forward(self, saved_relu, saved_sig, grad_out):
            return saved_relu * grad_out + saved_sig

    fw = symbolic_trace(ForwardModule())
    bw = symbolic_trace(BackwardModule())
    shape = (2, 3)

    for node in fw.graph.nodes:
        if node.name in {"relu", "sigmoid", "add"}:
            node.meta["val"] = torch.zeros(shape)
    for node in bw.graph.nodes:
        if node.name in {"saved_relu", "saved_sig", "grad_out"}:
            node.meta["val"] = torch.zeros(shape)

    capture = SimpleNamespace(
        backward_graphs=[SimpleNamespace(graph_module=bw)],
        forward_real_output=torch.zeros(shape),
    )
    combined = GraphVisualizer(fw).to_json(backward_source=capture)

    assert "forward" in combined
    assert "backward" in combined

    fw_nodes = {node["name"]: node for node in combined["forward"]["nodes"]}
    bw_nodes = {node["name"]: node for node in combined["backward"]["nodes"]}

    assert "relu" in fw_nodes
    assert fw_nodes["relu"]["backward_users"] == ["saved_relu"]
    assert fw_nodes["sigmoid"]["backward_users"] == ["saved_sig"]
    assert fw_nodes["add"]["backward_users"] == ["grad_out"]
    assert bw_nodes["saved_relu"]["op"] == "placeholder"
    assert bw_nodes["saved_relu"]["fx_op"] == "placeholder"


def test_visualizer_combined_json_adds_backward_grad_targets():
    class ForwardModule(nn.Module):
        def forward(self, x, weight):
            prod = x * weight
            saved = torch.relu(prod)
            return prod, saved

    class BackwardModule(nn.Module):
        def forward(self, saved_prod, grad_out):
            grad_x = grad_out + saved_prod
            grad_weight = grad_out * saved_prod
            return grad_x, grad_weight

    fw = symbolic_trace(ForwardModule())
    bw = symbolic_trace(BackwardModule())
    shape = (2, 3)

    for node in fw.graph.nodes:
        if node.name in {"x", "weight", "mul", "relu"}:
            node.meta["val"] = torch.zeros(shape)
    for node in bw.graph.nodes:
        if node.name in {"saved_prod", "grad_out", "add", "mul"}:
            node.meta["val"] = torch.zeros(shape)

    capture = SimpleNamespace(
        backward_graphs=[SimpleNamespace(graph_module=bw)],
        forward_real_output=torch.zeros(shape),
        primal_names=[None, "weight"],
    )
    combined = GraphVisualizer(fw).to_json(backward_source=capture)

    bw_nodes = {node["name"]: node for node in combined["backward"]["nodes"]}

    assert bw_nodes["add"]["grad_of"] == "x"
    assert bw_nodes["mul"]["grad_of"] == "weight"
    assert bw_nodes["mul"]["grad_of_display"] == "self.weight"


def test_visualizer_combined_json_adds_optimizer_links():
    class ForwardModule(nn.Module):
        def forward(self, x, weight):
            prod = x * weight
            saved = torch.relu(prod)
            return prod, saved

    class BackwardModule(nn.Module):
        def forward(self, saved_prod, grad_out):
            grad_x = grad_out + saved_prod
            grad_weight = grad_out * saved_prod
            return grad_x, grad_weight

    class OptimizerModule(nn.Module):
        def forward(self, opt_param, opt_grad, opt_state):
            new_state = opt_state + opt_grad
            new_param = opt_param - opt_grad
            return new_param, new_state

    fw = symbolic_trace(ForwardModule())
    bw = symbolic_trace(BackwardModule())
    opt = symbolic_trace(OptimizerModule())
    shape = (2, 3)

    for node in fw.graph.nodes:
        if node.name in {"x", "weight", "mul", "relu"}:
            node.meta["val"] = torch.zeros(shape)
    for node in bw.graph.nodes:
        if node.name in {"saved_prod", "grad_out", "add", "mul"}:
            node.meta["val"] = torch.zeros(shape)
    for node in opt.graph.nodes:
        if node.name in {"opt_param", "opt_grad", "opt_state", "sub", "add"}:
            node.meta["val"] = torch.zeros(shape)

    optimizer_capture = SimpleNamespace(
        forward_graphs=[SimpleNamespace(graph_module=opt)],
        optimizer_slot_info=[[
            {"slot_index": 0, "role": "param", "param_name": "weight"},
            {"slot_index": 1, "role": "grad", "param_name": "weight"},
            {"slot_index": 2, "role": "state", "state_key": "exp_avg", "param_name": "weight"},
        ]],
    )
    capture = SimpleNamespace(
        backward_graphs=[SimpleNamespace(graph_module=bw)],
        optimizer_capture=optimizer_capture,
        forward_real_output=torch.zeros(shape),
        primal_names=[None, "weight"],
        param_names=["weight"],
        buffer_names=[],
    )
    combined = GraphVisualizer(fw).to_json(
        backward_source=capture,
        optimizer_source=capture,
    )

    fw_nodes = {node["name"]: node for node in combined["forward"]["nodes"]}
    bw_nodes = {node["name"]: node for node in combined["backward"]["nodes"]}
    opt_nodes = {node["name"]: node for node in combined["optimizer"]["nodes"]}

    assert fw_nodes["weight"]["param_name"] == "weight"
    assert fw_nodes["weight"]["backward_grads"] == ["mul"]
    assert fw_nodes["weight"]["optimizer_users"] == ["opt_param"]
    assert fw_nodes["weight"]["optimizer_grad_users"] == ["opt_grad"]
    assert fw_nodes["weight"]["optimizer_state_users"] == ["opt_state"]

    assert bw_nodes["mul"]["grad_of_param"] == "weight"
    assert bw_nodes["mul"]["optimizer_users"] == ["opt_grad"]
    assert bw_nodes["mul"]["optimizer_param_users"] == ["opt_param"]
    assert bw_nodes["mul"]["optimizer_state_users"] == ["opt_state"]

    assert opt_nodes["opt_param"]["forward_param"] == "weight"
    assert opt_nodes["opt_param"]["backward_grad"] == "mul"
    assert opt_nodes["opt_param"]["optimizer_role"] == "param"
    assert opt_nodes["opt_grad"]["optimizer_role"] == "grad"
    assert opt_nodes["opt_state"]["optimizer_state_key"] == "exp_avg"


def test_visualizer_combined_json_uses_true_user_output_when_fw_tuple_has_extras():
    class ForwardModule(nn.Module):
        def forward(self, x):
            loss = x.sum()
            extra = torch.ones_like(x, dtype=torch.bool)
            saved = torch.relu(x)
            return loss, extra, saved

    class BackwardModule(nn.Module):
        def forward(self, saved, tangents_1):
            return saved * tangents_1

    fw = symbolic_trace(ForwardModule())
    bw = symbolic_trace(BackwardModule())
    x = torch.randn(2, 3)
    loss = x.sum().detach()
    extra = torch.ones_like(x, dtype=torch.bool)
    saved = torch.relu(x).detach()

    for node in fw.graph.nodes:
        if node.name == "sum_1":
            node.meta["val"] = loss
        elif node.name == "ones_like":
            node.meta["val"] = extra
        elif node.name == "relu":
            node.meta["val"] = saved
    for node in bw.graph.nodes:
        if node.name == "saved":
            node.meta["val"] = saved
        elif node.name == "tangents_1":
            node.meta["val"] = torch.ones_like(loss)

    capture = SimpleNamespace(
        backward_graphs=[SimpleNamespace(graph_module=bw)],
        forward_real_output=(loss, extra, saved),
        forward_user_output=loss,
        backward_real_inputs=[saved, torch.ones_like(loss)],
    )
    combined = GraphVisualizer(fw).to_json(backward_source=capture)

    fw_nodes = {node["name"]: node for node in combined["forward"]["nodes"]}
    assert fw_nodes["sum_1"]["backward_users"] == ["tangents_1"]
    assert "backward_users" not in fw_nodes["ones_like"]
    assert fw_nodes["relu"]["backward_users"] == ["saved"]


def test_visualizer_full_html_supports_optimizer_tabs_links_and_h5_maps():
    class ForwardModule(nn.Module):
        def forward(self, x, weight):
            prod = x * weight
            saved = torch.relu(prod)
            return prod, saved

    class BackwardModule(nn.Module):
        def forward(self, saved_prod, grad_out):
            grad_x = grad_out + saved_prod
            grad_weight = grad_out * saved_prod
            return grad_x, grad_weight

    class OptimizerModule(nn.Module):
        def forward(self, opt_param, opt_grad, opt_state):
            new_state = opt_state + opt_grad
            new_param = opt_param - opt_grad
            return new_param, new_state

    fw = symbolic_trace(ForwardModule())
    bw = symbolic_trace(BackwardModule())
    opt = symbolic_trace(OptimizerModule())
    shape = (2, 3)

    for node in fw.graph.nodes:
        if node.name in {"x", "weight", "mul", "relu"}:
            node.meta["val"] = torch.zeros(shape)
    for node in bw.graph.nodes:
        if node.name in {"saved_prod", "grad_out", "add", "mul"}:
            node.meta["val"] = torch.zeros(shape)
    for node in opt.graph.nodes:
        if node.name in {"opt_param", "opt_grad", "opt_state", "sub", "add"}:
            node.meta["val"] = torch.zeros(shape)

    optimizer_capture = SimpleNamespace(
        forward_graphs=[SimpleNamespace(graph_module=opt)],
        optimizer_slot_info=[[
            {"slot_index": 0, "role": "param", "param_name": "weight"},
            {"slot_index": 1, "role": "grad", "param_name": "weight"},
            {"slot_index": 2, "role": "state", "state_key": "exp_avg", "param_name": "weight"},
        ]],
    )
    capture = SimpleNamespace(
        backward_graphs=[SimpleNamespace(graph_module=bw)],
        optimizer_capture=optimizer_capture,
        forward_real_output=torch.zeros(shape),
        primal_names=[None, "weight"],
        param_names=["weight"],
        buffer_names=[],
    )

    with tempfile.TemporaryDirectory(prefix="tg_vizfmt_test_") as tmpdir:
        fw_h5 = f"{tmpdir}/fw.h5"
        opt_h5 = f"{tmpdir}/opt.h5"
        for path, name in ((fw_h5, "weight"), (opt_h5, "opt_param")):
            with h5py.File(path, "w") as f:
                tensors = f.create_group("tensors")
                ds = tensors.create_dataset(name, data=[1.0])
                ds.attrs["torch_dtype"] = "torch.float32"

        html = GraphVisualizer(fw).to_html(
            title="Tiny Full Viewer",
            backward_source=capture,
            optimizer_source=capture,
            embed_h5={"forward": fw_h5, "backward": fw_h5, "optimizer": opt_h5},
        )

    assert 'data-graph="optimizer"' in html
    assert "optimizer_users" in html
    assert "forward_param" in html
    assert "window.H5_NODE_MAPS" in html
    assert "window.h5webSetGraph" in html


def test_backward_only_html_uses_backward_as_primary_graph(monkeypatch):
    class Model(nn.Module):
        def forward(self, x):
            return x.sin()

    gm = symbolic_trace(Model())
    visualizer = GraphVisualizer(gm)
    selected = {}
    build_graph_data = visualizer._build_graph_data

    def record_primary_metadata(*args, **kwargs):
        selected.update(kwargs)
        return build_graph_data(*args, **kwargs)

    monkeypatch.setattr(visualizer, "_build_graph_data", record_primary_metadata)
    backward = {
        "kernel_map": {"sin": "right_backward_kernel"},
        "kernel_details": {"right_backward_kernel": {}},
        "kernel_timings": {"right_backward_kernel": {"duration_us": 7.0}},
        "source_timings": {"model.py:1": {"duration_us": 11.0}},
    }
    html = visualizer.to_html(
        primary_graph="backward",
        kernel_map={"forward": {"sin": "wrong_forward_kernel"},
                    "backward": backward["kernel_map"]},
        kernel_details={"forward": {}, "backward": backward["kernel_details"]},
        kernel_timings={"forward": {}, "backward": backward["kernel_timings"]},
        source_timings={"forward": {}, "backward": backward["source_timings"]},
    )

    assert "const PRIMARY_GRAPH = 'backward';" in html
    assert "let activeGraph = PRIMARY_GRAPH;" in html
    for name, value in backward.items():
        assert selected[name] is value
    assert "right_backward_kernel" in html
    assert "wrong_forward_kernel" not in html



def test_source_only_html_refuses_incomplete_capture_metadata():
    import pytest
    gm = symbolic_trace(TinyModule())
    capture = SimpleNamespace(primal_names=[], backward_graphs=[])
    with pytest.raises(AttributeError, match="param_names"):
        GraphVisualizer(gm).to_html(backward_source=capture)


def _source_artifact_graph(trace):
    from torch.fx import Graph, GraphModule
    graph = Graph()
    value = graph.placeholder("x")
    result = graph.call_function(torch.ops.aten.neg.default, (value,), name="result")
    graph.output(result)
    values = {"x": torch.tensor([2., -3.]), "result": torch.tensor([-2., 3.])}
    for node in (value, result):
        node.meta["val"] = values[node.name]
    if trace != "absent":
        result.meta["stack_trace"] = trace
    return GraphModule({}, graph), values


import pytest


@pytest.mark.parametrize("trace", [None, False, 0, [], {}, (), "", "absent",
    '  File "user.py", line 23, in negate\n    result = -x'],
    ids=["none", "false", "zero", "empty_list", "empty_dict", "empty_tuple",
         "empty_string", "absent", "trace"])
def test_source_trace_semantics_in_final_html_and_h5(tmp_path, trace):
    import json
    import re
    import numpy as np
    import torch_graph.op_dump as writer
    gm, values = _source_artifact_graph(trace)
    expected = {"file": "user.py", "line": 23, "code": "result = -x"} if trace and trace != "absent" else {}
    html = GraphVisualizer(gm).save_html(str(tmp_path / "source.html")).read_text()
    payload = json.loads(re.search(r"const FW_DATA = (.*);\n", html).group(1))
    info = next(node["sourceInfo"] for node in payload["nodes"] if node["name"] == "result")
    assert {key: info[out] for key, out in (("file", "sourceFile"), ("line", "sourceLine"),
            ("code", "sourceCode")) if out in info} == expected
    groups = writer.build_op_groups(gm, {"result"}, group_by="op", source_map=None)
    for group in groups:
        group.record_ops = writer._build_record_ops(gm, group.all_node_names)
    path = tmp_path / "source.h5"
    writer._write_h5_multi(str(path), {"forward/op": groups}, values, {},
                           writer._build_tensor_meta(gm, None), stats=False)
    with h5py.File(path) as emitted:
        result = emitted["tensors/result"]
        np.testing.assert_array_equal(result[()], [-2., 3.])
        assert {key: result.attrs["source_" + key] for key in ("file", "line", "code")
                if "source_" + key in result.attrs} == expected
        records = json.loads(bytes(emitted["_meta/records"][()]).decode())
        record = records["sections"]["forward/op"][0]["ops"][0]
        assert {key: record["source_" + key] for key in ("file", "line", "code")} == {
            "file": expected.get("file", ""), "line": expected.get("line", 0),
            "code": expected.get("code", "")}


@pytest.mark.parametrize("trace", [1, {"bad": "trace"}, ["bad"]], ids=["int", "dict", "list"])
def test_truthy_malformed_trace_refuses_final_artifacts(tmp_path, trace):
    import torch_graph.op_dump as writer
    gm, _ = _source_artifact_graph(trace)
    path = tmp_path / "bad.html"
    with pytest.raises(AttributeError):
        GraphVisualizer(gm).save_html(str(path))
    assert not path.exists()
    with pytest.raises(AttributeError):
        writer.build_op_groups(gm, {"result"}, group_by="op", source_map=None)


def test_duplicate_kernel_name_keeps_each_callers_definition():
    """build_kernel_node_map keeps the first definition of a duplicated kernel name and op_dump's
    per-call map keeps the last, as each did before they shared one mapper."""
    from torch.fx import Graph, GraphModule
    import torch_graph.op_dump as writer
    from torch_graph.triton import TritonCapture, TritonKernel, build_kernel_node_map

    graph = Graph()
    x, y = graph.placeholder("x"), graph.placeholder("y")
    add = graph.call_function(torch.ops.aten.add.Tensor, (x, x), name="add")
    mul = graph.call_function(torch.ops.aten.mul.Tensor, (y, y), name="mul")
    graph.output((add, mul))
    gm = GraphModule({}, graph)
    first = TritonKernel(name="k", source_code="", fused_aten_ops=["aten.add"],
                         fused_source_nodes=[], kernel_type="triton")
    last = TritonKernel(name="k", source_code="", fused_aten_ops=["aten.mul"],
                        fused_source_nodes=[], kernel_type="triton")
    tc = TritonCapture(kernels=[first, last], call_sequence=[{"name": "k", "type": "triton"}])

    mapping = build_kernel_node_map(
        SimpleNamespace(forward_graphs=[SimpleNamespace(graph_module=gm)]), tc)
    assert mapping.node_to_kernel == {"add": "k"}
    assert mapping.kernel_details["k"] is first
    assert mapping.unmapped_nodes == ["mul"]
    assert writer._build_triton_call_map_for_graph(gm, tc) == {"mul": "k#0"}


def _shared_h5_capture(tmp_path):
    """A forward graph, a capture with backward and optimizer tabs, and one H5 file for all three."""
    import numpy as np

    fw = symbolic_trace(TinyModule())
    bw = symbolic_trace(TinyModule())
    opt = symbolic_trace(TinyModule())
    capture = SimpleNamespace(
        forward_graphs=[SimpleNamespace(graph_module=fw, primal_names=["x", "weight"])],
        backward_graphs=[SimpleNamespace(graph_module=bw, primal_names=["x", "weight"])],
        optimizer_graphs=[SimpleNamespace(graph_module=opt, primal_names=["weight"])],
        primal_names=["x", "weight"],
        param_names=["weight"],
        buffer_names=[],
    )
    h5_path = tmp_path / "shared.h5"
    rng = np.random.default_rng(0)
    with h5py.File(h5_path, "w") as f:
        f.create_group("_meta")
        tensors = f.create_group("tensors")
        ds = tensors.create_dataset("fw__big", data=rng.standard_normal((128, 128), dtype=np.float32))
        ds.attrs["torch_dtype"] = "torch.float32"
        ds.attrs["original_name"] = "big"
    return fw, capture, h5_path


def _page_json(html_text, pattern):
    import json
    import re
    return json.loads(re.search(pattern, html_text).group(1))


def test_shared_h5_embed_deduplicated_across_tabs(tmp_path):
    """Combined fw+bw+opt HTML embeds a shared H5 payload once; tabs that share it hold refs."""
    import json

    fw, capture, h5_path = _shared_h5_capture(tmp_path)
    html_single = GraphVisualizer(fw).to_html(embed_h5=str(h5_path))
    html_all = GraphVisualizer(fw).to_html(
        backward_source=capture,
        optimizer_source=capture,
        embed_h5=str(h5_path),
    )

    emb_single = _page_json(html_single, r"const EMBEDDED_H5 = (.*);\n")
    emb_all = _page_json(html_all, r"const EMBEDDED_H5 = (.*);\n")
    maps_all = _page_json(html_all, r"window\.H5_NODE_MAPS = (.*);\n")

    assert set(emb_all) == {"forward", "backward", "optimizer"}
    assert "data" in emb_all["forward"]
    assert emb_all["backward"] == {"ref": "forward"}
    assert emb_all["optimizer"] == {"ref": "forward"}
    assert isinstance(maps_all["forward"], dict) and "fw__big" in maps_all["forward"]
    assert maps_all["backward"] == "forward"
    assert maps_all["optimizer"] == "forward"

    # Combined 3-tab HTML must stay near 1x the payload size, nowhere near 3x.
    b64_len = len(emb_single["forward"]["data"])
    assert len(json.dumps(emb_all)) < b64_len + 200
    assert len(html_all) - len(html_single) < b64_len

    # Sharing goes by file identity: a symlink to the file is shared, a byte-equal copy is not.
    link, copy = tmp_path / "link.h5", tmp_path / "copy.h5"
    link.symlink_to(h5_path)
    copy.write_bytes(h5_path.read_bytes())
    html_ids = GraphVisualizer(fw).to_html(
        backward_source=capture,
        optimizer_source=capture,
        embed_h5={"forward": str(h5_path), "backward": str(link), "optimizer": str(copy)},
    )
    emb_ids = _page_json(html_ids, r"const EMBEDDED_H5 = (.*);\n")
    assert emb_ids["backward"] == {"ref": "forward"}
    assert "data" in emb_ids["optimizer"]

    # A hard link is the same file under a path that resolves to itself, so only the identity key shares it.
    import os
    hard = tmp_path / "hard.h5"
    os.link(h5_path, hard)
    html_hard = GraphVisualizer(fw).to_html(
        backward_source=capture,
        embed_h5={"forward": str(h5_path), "backward": str(hard)},
    )
    assert _page_json(html_hard, r"const EMBEDDED_H5 = (.*);\n")["backward"] == {"ref": "forward"}


def test_shared_h5_embed_decodes_in_node(tmp_path):
    """The page's boot code gives tabs that share an H5 one map, and decodeEmbedded decodes the
    shared file once, to the file's own bytes."""
    import hashlib
    import re
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node is not on PATH, so the page's JavaScript cannot run")
    fw, capture, h5_path = _shared_h5_capture(tmp_path)
    h5_sha256 = hashlib.sha256(h5_path.read_bytes()).hexdigest()
    html_all = GraphVisualizer(fw).to_html(
        backward_source=capture,
        optimizer_source=capture,
        embed_h5=str(h5_path),
    )
    mod_match = re.search(r"<script type=\"module\">(.*?)</script>", html_all, flags=re.DOTALL)
    assert mod_match
    mod_js = mod_match.group(1)
    boot_js = mod_js.split("// The initial rebuildGroupsPanel()", 1)[0]
    dec_js = mod_js[mod_js.index("function resolveEmbeddedKey("):mod_js.index("async function setEmbeddedGraph(")]
    js_probe = f"""
    const window = {{}};
    const rebuildRecordedSet = () => {{}};
    const rebuildRecordedPanel = () => {{}};
    const draw = () => {{}};
    {boot_js.replace('rebuildRecordedSet();', '').replace('rebuildRecordedPanel();', '').replace('draw();', '')}
    const embeddedBuffers = {{}};
    let decodeCalls = 0;
    const atob = (b64) => {{ decodeCalls++; return Buffer.from(b64, 'base64').toString('binary'); }};
    {dec_js}
    (async () => {{
      if (window.H5_NODE_MAPS.backward !== window.H5_NODE_MAPS.forward) throw new Error('bw alias');
      if (window.H5_NODE_MAPS.optimizer !== window.H5_NODE_MAPS.forward) throw new Error('opt alias');
      const b1 = await decodeEmbedded('forward');
      const b2 = await decodeEmbedded('backward');
      const b3 = await decodeEmbedded('optimizer');
      if (!b1 || b1 !== b2 || b1 !== b3) throw new Error('shared buffer mismatch');
      if (decodeCalls !== 1) throw new Error('decoded ' + decodeCalls + ' times');
      const got = require('crypto').createHash('sha256').update(Buffer.from(b1)).digest('hex');
      if (got !== '{h5_sha256}') throw new Error('the decoded bytes are not the file: ' + got);
      // resolveEmbeddedKey follows a chain of refs to the tab that holds the data, so a ref to a
      // ref shares the decoded buffer. A ref to a missing tab, or a cycle, decodes to null.
      EMBEDDED_H5.chain = {{ ref: 'backward' }};
      if ((await decodeEmbedded('chain')) !== b1) throw new Error('ref to a ref did not share the buffer');
      if (decodeCalls !== 1) throw new Error('chain decoded again: ' + decodeCalls + ' decodes');
      EMBEDDED_H5.dangling = {{ ref: 'missing' }};
      if ((await decodeEmbedded('dangling')) !== null) throw new Error('dangling ref did not return null');
      EMBEDDED_H5.cycA = {{ ref: 'cycB' }};
      EMBEDDED_H5.cycB = {{ ref: 'cycA' }};
      if ((await decodeEmbedded('cycA')) !== null) throw new Error('cycle did not return null');
      EMBEDDED_H5.legacy = Buffer.from('abc').toString('base64');
      const leg = await decodeEmbedded('legacy');
      if (!leg || leg.byteLength !== 3) throw new Error('legacy plain string failed');
      console.log('OK');
    }})().catch(e => {{ console.error(e); process.exit(1); }});
    """
    res = subprocess.run([node_bin, "-e", js_probe], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "OK"
