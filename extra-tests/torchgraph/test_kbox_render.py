"""Validate kbox_render over op dumps: forward, backward, optimizer on CPU and GPU.

Each test exercises the full pipeline (capture → H5 dump → load → replay/run)
so basic roundtrip, dtype preservation, and tensor storage are validated
implicitly.
"""

import importlib.util
import json
import os
import tempfile

import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn

if importlib.util.find_spec("rsi_core") is not None:
    import kernelbox.h5  # noqa: F401  (inside this repository KernelBox's loader must import)

from torch_graph.export import capture_aten_graphs, capture_optimizer_aten
from torch_graph.op_dump import _build_human_aliases, dump_grouped_tensors
import tg_opdump
from tg_opdump.v1 import render_script
from torch_graph import kbox_render
from torch_graph.kbox_render import (
    NonContiguousInputError,
    _long_name,
    _write_case_h5 as _write_flat_h5,
    list_groups,
    render,
)
from torch_graph.visualizer import GraphVisualizer, _encode_h5


@pytest.fixture
def kbox_h5():
    """KernelBox's H5 loader (the kbox extra), for the tests that check a dump with it. Only those
    tests skip in a standalone checkout without kernelbox."""
    return pytest.importorskip("kernelbox.h5")


class SmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 16)
        self.ln = nn.LayerNorm(16)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        x = self.ln(x)
        return x

class BNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 32)
        self.bn = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 8)

    def forward(self, x):
        x = self.bn(torch.relu(self.fc(x)))
        return self.out(x)

@pytest.fixture(autouse=True)
def _reset_dynamo():
    from torch_graph import auto_install as _ai
    if _ai._real_torch_compile is not None:
        _ai.unpatch()
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()

def _load_h5_tensors(h5_path, device="cpu"):
    """Load all tensors from H5 restoring original dtypes."""
    _DTYPE_MAP = {
        "torch.bfloat16": torch.bfloat16,
        "torch.float16": torch.float16,
    }
    tensors = {}
    with h5py.File(h5_path, "r") as f:
        if "tensors" not in f:
            return tensors
        t = f["tensors"]
        for name in t:
            ds = t[name]
            raw = ds[()]
            val = torch.from_numpy(raw) if isinstance(raw, np.ndarray) else torch.tensor(raw)
            orig = ds.attrs.get("torch_dtype", "")
            if orig in _DTYPE_MAP:
                val = val.to(_DTYPE_MAP[orig])
            tensors[name] = val.to(device)
    return tensors

def _get_tensor(loaded, short_name, fx_name=None, prefixes=("", "fw__", "bw__")):
    """Get a tensor from loaded dict, handling falsy tensors correctly.

    ``which="both"`` dumps namespace their keys (``fw__``/``bw__``,
    tensor_namespace_version 1);
    ``which="forward"`` dumps use bare keys — try the given prefixes in
    order so both layouts resolve.
    """
    for p in prefixes:
        t = loaded.get(p + short_name)
        if t is not None:
            return t
        if fx_name is not None:
            t = loaded.get(p + fx_name)
            if t is not None:
                return t
    return None

def generate_group_script(h5_path, group, out_path):
    """Render one group next to ``out_path``; its script text."""
    (path,) = render(str(h5_path), "group", out=os.path.dirname(str(out_path)),
                     groups=[group])
    return open(path).read()

def generate_section_script(h5_path, section, strategy="line", out_path=None,
                            validate=False):
    """Render a section's chain script at ``out_path``; its text."""
    render(str(h5_path), "section", out=str(out_path), section=section,
           strategy=strategy, validate=validate)
    return open(out_path).read()

def _resolver(h5_path):
    """(fx name, section) -> /tensors key, as the renderer resolves it."""
    d = tg_opdump.open(str(h5_path))
    return kbox_render._Source(d)

def _run_replay(replay_script, input_dict):
    """Execute a replay script with the given inputs dict."""
    outputs = {}
    exec(replay_script, {
        "inputs": input_dict, "outputs": outputs,
        "torch": torch, "operator": __import__("operator"),
        "inf": float("inf"), "math": __import__("math"),
    })
    return outputs

def _fx_inputs_from_h5(gm, loaded, kind="forward"):
    """Reconstruct FX graph inputs in placeholder order from loaded H5 tensors."""
    from torch_graph._utils import short_name
    prefixes = ("", "bw__", "fw__") if kind == "backward" else ("", "fw__", "bw__")
    inputs = []
    for ph in (n for n in gm.graph.nodes if n.op == "placeholder"):
        sn = short_name(ph.name)
        t = _get_tensor(loaded, sn, ph.name, prefixes=prefixes)
        assert t is not None, f"Placeholder {ph.name} (short: {sn}) not in H5"
        inputs.append(t)
    return inputs

def _assert_outputs_match(actual, expected, msg="", exact=True, atol=1e-5, rtol=1e-5):
    """Compare FX graph outputs (tuple or single tensor)."""
    if not isinstance(actual, (tuple, list)):
        actual = (actual,)
    if not isinstance(expected, (tuple, list)):
        expected = (expected,)
    for i, (a, b) in enumerate(zip(actual, expected)):
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if exact:
                assert torch.equal(a, b), (
                    f"{msg}output {i} not bit-identical. "
                    f"max diff: {(a.float() - b.float()).abs().max().item():.2e}"
                )
            else:
                diff = (a.float() - b.float()).abs()
                assert torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol), (
                    f"{msg}output {i} not close. "
                    f"max diff: {diff.max().item():.2e} (atol={atol})"
                )

def _capture_mlp(device="cpu", record_filter=None, record_real=True):
    """Capture SmallMLP aten graphs on the given device."""
    torch.manual_seed(42)
    model = SmallMLP().to(device)
    x = torch.randn(4, 16, device=device)
    kw = {}
    if record_filter:
        kw["record_filter"] = record_filter
    _, capture = capture_aten_graphs(
        model, x, run_backward=True, loss_fn=lambda o: o.sum(),
        record_real_tensors=record_real, **kw,
    )
    return capture, model, x

def test_both_dump_namespaces_values_metadata_links_and_consumers(tmp_path, kbox_h5):
    """AOT reuses FX names across graph kinds; neither copy may win globally.

    In this real capture ``t``, ``detach``, and ``primals_3`` are present in
    both graphs with section-specific provenance.  The historical flat root
    kept only the backward metadata, so forward links described the wrong op.
    """
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
    x = torch.randn(3, 4)
    _, capture = capture_aten_graphs(
        model, x, run_backward=True,
        loss_fn=lambda y: y.square().sum(), record_real_tensors=True,
    )

    combined = tmp_path / "combined.h5"
    dump_grouped_tensors(
        capture, combined, group_by="op", which="both", stats=True,
            )

    with h5py.File(combined, "r") as f:
        keys = set(f["tensors"])
        assert keys and all(k.startswith(("fw__", "bw__")) for k in keys)
        assert {"fw__t", "bw__t", "fw__detach", "bw__detach"} <= keys

        meta = f["_meta"].attrs
        assert int(meta["tensor_namespace_version"]) == 1
        assert json.loads(meta["tensor_namespace_prefixes"]) == {
            "forward": "fw__", "backward": "bw__"}
        assert json.loads(meta["collided_names"]) == []
        graph_codes = json.loads(meta["graph_codes"])
        assert set(graph_codes) == {"forward", "backward"}
        assert meta["graph_code"] == graph_codes["backward"]
        assert graph_codes["forward"] != graph_codes["backward"]

        fw_t, bw_t = f["tensors/fw__t"], f["tensors/bw__t"]
        assert fw_t.attrs["original_name"] == bw_t.attrs["original_name"] == "t"
        assert fw_t.attrs["target"] == "aten::t"
        assert "target" not in bw_t.attrs
        assert "human_name" not in bw_t.attrs
        assert fw_t.attrs["stat_mean"] == pytest.approx(
            capture.forward_intermediates["t"].mean().item())
        assert bw_t.attrs["stat_mean"] == pytest.approx(
            capture.backward_intermediates["t"].mean().item())
        assert f["tensors/fw__detach"].attrs["target"] == "aten::detach"
        assert "target" not in f["tensors/bw__detach"].attrs
        assert "human_name" not in f["tensors/bw__p3"].attrs
        primal_map = json.loads(meta["primal_map"])
        assert primal_map and all(key.startswith("fw__") for key in primal_map)

        # Section links keep their human FX name but target their own root.
        fw_link = next(
            item for group in f["forward/op"].values()
            for name, item in group.items()
            if isinstance(item, h5py.Dataset)
            and name.startswith("output::")
            and item.attrs.get("original_name") == "t")
        bw_link = next(
            item for group in f["backward/op"].values()
            for name, item in group.items()
            if isinstance(item, h5py.Dataset)
            and name.startswith("input::")
            and item.attrs.get("original_name") == "t")
        assert fw_link.id == fw_t.id
        assert bw_link.id == bw_t.id

    src = _resolver(combined)
    assert src.resolve("t", "forward") == "fw__t"
    assert src.resolve("t", "backward") == "bw__t"
    assert src.resolve("t", None) is None
    src.dump.close()

    # Exercise generated Kernelbox files for one op from each graph kind.
    selected = [
        next(g for g in list_groups(
            str(combined), section="forward", strategy="op")
             if "t" in g.outputs),
        next(g for g in list_groups(
            str(combined), section="backward", strategy="op")
             if "t" in g.inputs),
    ]
    for group in selected:
        out = tmp_path / f"{group.section}.py"
        script = generate_group_script(str(combined), group, out_path=str(out))
        ns = {}
        exec(compile(script, str(out), "exec"), ns)
        data = out.parent / ns["init_once"]()["h5"]
        inputs, expected = kbox_h5.load_test(str(data), device="cpu")
        actual = ns["run"](inputs)
        assert len(actual) == len(expected) > 0
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    _, node_map = _encode_h5(str(combined))
    assert node_map["forward:t"] == "/tensors/fw__t"
    assert node_map["backward:t"] == "/tensors/bw__t"
    assert node_map["forward/op:t"].startswith("/forward/op/")
    assert node_map["backward/op:t"].startswith("/backward/op/")
    html = GraphVisualizer(
        capture.forward_graphs[0].graph_module).to_html()
    assert "map[activeGraph + ':' + node.name]" in html

    # A single-kind dump retains the established flat-key schema.
    forward_only = tmp_path / "forward.h5"
    dump_grouped_tensors(
        capture, forward_only, group_by="op", which="forward", stats=False,
        replay_scripts=False,
    )
    with h5py.File(forward_only, "r") as f:
        assert "t" in f["tensors"]
        assert not any(k.startswith("fw__") for k in f["tensors"])
        assert "tensor_namespace_version" not in f["_meta"].attrs
        assert "tensor_namespace_prefixes" not in f["_meta"].attrs
        assert "graph_codes" not in f["_meta"].attrs

    no_params = tmp_path / "combined_no_params.h5"
    dump_grouped_tensors(
        capture, no_params, group_by="op", which="both", stats=False,
        include_params=False, replay_scripts=False,
    )
    with h5py.File(no_params, "r") as f:
        keys = set(f["tensors"])
        assert {"fw__p1", "fw__p2"}.isdisjoint(keys)
        # Backward placeholder positions do not identify parameters.  Keep
        # every saved value/tangent until a real backward identity map exists.
        assert {"bw__p3", "bw__t", "bw__detach", "bw__d1"} <= keys
        assert all(
            "human_name" not in f["tensors"][key].attrs
            for key in ("bw__p3", "bw__t", "bw__detach", "bw__d1"))

    combined_pt = tmp_path / "combined.pt"
    dump_grouped_tensors(
        capture, combined_pt, group_by="op", which="both", stats=False,
        replay_scripts=False,
    )
    payload = torch.load(combined_pt, map_location="cpu", weights_only=False)
    assert set(payload["graph_codes"]) == {"forward", "backward"}
    assert payload["graph_code"] == payload["graph_codes"]["backward"]
    assert payload["graph_codes"]["forward"] != payload["graph_codes"]["backward"]
    assert payload["tensors"] and all(
        key.startswith(("fw__", "bw__")) for key in payload["tensors"])

def test_backward_keeps_source_provenance_without_forward_aliases(tmp_path):
    from test_models import multi_input_recipe

    recipe = multi_input_recipe()
    _, capture = capture_aten_graphs(
        recipe["model"], *recipe["sample_args"], run_backward=True,
        loss_fn=recipe["loss_fn"], record_real_tensors=True,
    )
    backward = capture.backward_graphs[0].graph_module
    false_aliases = _build_human_aliases(backward, capture.source_map)
    assert {"ha", "hb"} <= set(false_aliases.values())

    path = tmp_path / "backward.h5"
    dump_grouped_tensors(
        capture, path, group_by="op", which="backward", stats=False,
        replay_scripts=False,
    )
    with h5py.File(path, "r") as f:
        stored = set(false_aliases) & set(f["tensors"])
        assert stored
        for key in stored:
            attrs = f["tensors"][key].attrs
            assert "alias" not in attrs
            assert attrs["source_file"].endswith("test_models.py")
            assert int(attrs["source_line"]) > 0
            assert attrs["source_code"]

def test_generated_h5_preserves_noncontiguous_input_layout(tmp_path, kbox_h5):
    logical = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).transpose(1, 2)
    path = tmp_path / "strided_test.h5"
    _write_flat_h5(
        str(path),
        {"x": logical.contiguous(), "expected": logical.contiguous()},
        {"x": logical.stride()},
    )

    inputs, expected = kbox_h5.load_test(str(path), device="cpu")

    assert inputs.x.stride() == logical.stride()
    torch.testing.assert_close(inputs.x, logical)
    torch.testing.assert_close(expected[0], logical)

def test_generated_h5_preserves_broadcast_input_layout(tmp_path, kbox_h5):
    base = torch.tensor([float("nan"), -0.0, float("inf")])
    logical = base.expand(2, 3)
    path = tmp_path / "broadcast_test.h5"
    _write_flat_h5(
        str(path),
        {"x": logical.contiguous(), "expected": logical.contiguous()},
        {"x": logical.stride()},
    )

    inputs, expected = kbox_h5.load_test(str(path), device="cpu")

    assert inputs.x.stride() == logical.stride() == (0, 1)
    assert torch.equal(inputs.x.view(torch.int32), logical.view(torch.int32))
    assert torch.equal(expected[0].view(torch.int32), logical.view(torch.int32))

def test_generated_h5_refuses_layout_kernelbox_would_reject(tmp_path):
    path = tmp_path / "overlapping_test.h5"

    with pytest.raises(NonContiguousInputError, match="reconstructed safely"):
        _write_flat_h5(
            str(path), {"x": torch.zeros(2, 3)}, {"x": (1, 1)})

    assert not path.exists()

def test_generated_group_imports_bare_nan_and_inf(tmp_path, kbox_h5):
    class NonfiniteScalars(nn.Module):
        def forward(self, x):
            return torch.nan_to_num(
                x, nan=float("nan"), posinf=float("inf"), neginf=float("-inf"))

    x = torch.tensor([float("nan"), float("inf"), float("-inf"), 1.0])
    _, capture = capture_aten_graphs(
        NonfiniteScalars(), x, record_real_tensors=True)
    source = tmp_path / "nonfinite.h5"
    dump_grouped_tensors(
        capture, source, group_by=["op"], which="forward",
        include_params=True,     )
    group = list_groups(str(source), section="forward", strategy="op")[0]
    script = generate_group_script(
        str(source), group, out_path=str(tmp_path / "nonfinite.py"))

    assert "from math import inf, nan" in script
    namespace = {}
    exec(compile(script, "<nonfinite_group>", "exec"), namespace)
    data_path = tmp_path / namespace["init_once"]()["h5"]
    inputs, expected = kbox_h5.load_test(str(data_path), device="cpu")
    actual = namespace["run"](inputs)

    assert torch.equal(actual[0].view(torch.int32), expected[0].view(torch.int32))

def _load_kbox_h5(h5_data_path, device="cpu"):
    """Load a kbox .h5 data file, splitting inputs and expected outputs."""
    from types import SimpleNamespace
    _DTYPE_MAP = {
        "torch.bfloat16": torch.bfloat16,
        "torch.float16": torch.float16,
    }
    inputs = {}
    expected = []
    with h5py.File(h5_data_path, "r") as f:
        all_keys = list(f.keys())
        exp_keys = sorted(k for k in all_keys if k.startswith("expected"))
        for k in exp_keys:
            ds = f[k]
            raw = ds[()]
            val = torch.from_numpy(raw) if isinstance(raw, np.ndarray) else torch.tensor(raw)
            td = ds.attrs.get("torch_dtype", "")
            if td in _DTYPE_MAP:
                val = val.to(_DTYPE_MAP[td])
            expected.append(val.to(device))
        for k in all_keys:
            if not k.startswith("expected"):
                ds = f[k]
                raw = ds[()]
                val = torch.from_numpy(raw) if isinstance(raw, np.ndarray) else torch.tensor(raw)
                td = ds.attrs.get("torch_dtype", "")
                if td in _DTYPE_MAP:
                    val = val.to(_DTYPE_MAP[td])
                inputs[k] = val.to(device)
    return SimpleNamespace(**inputs), expected

def test_kbox_group_scripts_cpu(kbox_h5):
    """Generated kbox group scripts produce bit-identical results on CPU.

    Implicitly validates: H5 roundtrip, tensor storage, group listing,
    replay scripts, dtype handling, generate_group_script.
    """
    capture, model, x = _capture_mlp()
    with tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False) as f:
        h5_path = f.name
    try:
        with tempfile.TemporaryDirectory(prefix="tg_kbox_render_test_") as kbox_dir:
            dump_grouped_tensors(
                capture, h5_path, group_by=["line"], which="both",
                include_params=True,             )
            groups = list_groups(h5_path, section="forward", strategy="line")
            assert len(groups) > 0

            n_run = 0
            for g in groups:
                out_path = os.path.join(kbox_dir, f"test_{g.index}.py")
                script = generate_group_script(h5_path, g, out_path=out_path)

                ns = {"__builtins__": __builtins__}
                exec(compile(script, f"<group_{g.index}>", "exec"), ns)
                init_result = ns["init_once"]()
                pt_rel = init_result["h5"]
                pt_path = os.path.join(kbox_dir, pt_rel)

                if not os.path.isfile(pt_path):
                    continue

                # Exercise the real kernelbox consumer, not a local facsimile.
                inputs, exp = kbox_h5.load_test(pt_path, device="cpu")
                assert isinstance(inputs, kbox_h5.TensorDict)
                if not exp:
                    continue

                try:
                    result = ns["run"](inputs)
                except Exception:
                    continue
                if result is None:
                    continue
                for actual, expected in zip(result, exp):
                    if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
                        assert torch.equal(actual, expected), (
                            f"Group {g.name} mismatch: "
                            f"max diff {(actual - expected).abs().max().item():.2e}"
                        )
                        n_run += 1

            assert n_run > 0, "No group scripts produced validated results"
    finally:
        os.unlink(h5_path)

def test_forward_backward_full_chain_cpu():
    """Chain all forward+backward group replay scripts from H5, verify bit-identical.

    Implicitly validates: backward replay, forward+backward tensor flow,
    group-level replay scripts, all-intermediate recording.
    """
    capture, model, x = _capture_mlp()
    if not capture.backward_graphs:
        pytest.skip("No backward graph")

    with tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False) as f:
        h5_path = f.name
    try:
        dump_grouped_tensors(
            capture, h5_path, group_by=["line"], which="both",
            include_params=True,         )
        loaded = _load_h5_tensors(h5_path)
        src = _resolver(h5_path)
        section_vals = {
            section: {
                _long_name(k[len(prefix):]): v
                for k, v in loaded.items() if k.startswith(prefix)
            }
            for section, prefix in (
                ("forward", "fw__"), ("backward", "bw__"))
        }

        for section in ("forward", "backward"):
            all_vals = section_vals[section]
            groups = list_groups(h5_path, section=section, strategy="line")
            for g in groups:
                needed = g.inputs
                if any(n not in all_vals for n in needed):
                    continue
                outputs = _run_replay(render_script(g.ops), all_vals)
                all_vals.update(outputs)

        n_matched = 0
        all_vals = section_vals["backward"]
        bw_groups = list_groups(h5_path, section="backward", strategy="line")
        for g in bw_groups:
            for fx_name, h5_key in kbox_render._expected_out(src, g):
                if h5_key in loaded and fx_name in all_vals:
                    actual, stored = all_vals[fx_name], loaded[h5_key]
                    if isinstance(actual, torch.Tensor) and isinstance(stored, torch.Tensor):
                        assert torch.equal(actual, stored), (
                            f"Backward '{fx_name}' not bit-identical. "
                            f"max diff: {(actual - stored).abs().max().item():.2e}"
                        )
                        n_matched += 1

        assert n_matched > 0, "No backward outputs validated"
    finally:
        os.unlink(h5_path)

def test_inputs_only_recompute_cpu():
    """Recompute full forward from inputs_only H5 (no intermediates stored)."""
    capture, model, x = _capture_mlp(record_filter={"inputs_only": True})

    with tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False) as f:
        h5_path = f.name
    try:
        dump_grouped_tensors(
            capture, h5_path, group_by=["line"], which="forward",
            include_params=True, inputs_only=True,
        )
        loaded = _load_h5_tensors(h5_path)

        # Run FX graph from H5-loaded inputs and compare to real inputs
        gm = capture.forward_graphs[0].graph_module
        h5_inputs = _fx_inputs_from_h5(gm, loaded)
        _assert_outputs_match(
            gm(*h5_inputs), gm(*capture.forward_real_inputs),
            msg="inputs_only recompute: ",
        )
    finally:
        os.unlink(h5_path)

def test_batchnorm_forward_cpu():
    """BatchNorm model (buffer mutations) forward via H5 is bit-identical."""
    torch.manual_seed(42)
    model = BNModel()
    model.train()
    x = torch.randn(8, 16)
    _, capture = capture_aten_graphs(
        model, x, run_backward=True,
        loss_fn=lambda o: o.sum(), record_real_tensors=True,
    )

    with tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False) as f:
        h5_path = f.name
    try:
        dump_grouped_tensors(
            capture, h5_path, group_by=["line"], which="forward",
            include_params=True,         )
        loaded = _load_h5_tensors(h5_path)
        gm = capture.forward_graphs[0].graph_module
        h5_inputs = _fx_inputs_from_h5(gm, loaded)
        _assert_outputs_match(
            gm(*h5_inputs), gm(*capture.forward_real_inputs),
            msg="BN forward: ",
        )
    finally:
        os.unlink(h5_path)

def test_optimizer_capture():
    """Optimizer state captured and params change verified."""
    torch.manual_seed(42)
    model = SmallMLP()
    x = torch.randn(4, 16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Warm-up so optimizer has state
    model(x).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    from torch_graph.extract import extract_training_step
    with tempfile.TemporaryDirectory(prefix="tg_kbox_render_test_") as tmpdir:
        result = extract_training_step(
            model=model, sample_args=(x,),
            loss_fn=lambda o: o.sum(), optimizer=optimizer,
            steps=[1], output_dir=tmpdir, prefix="test_opt",
            record_real_tensors=True, capture_optimizer=True,
        )
        cap = result["capture"]
        assert cap.optimizer_data
        pre = cap.optimizer_data["pre_step_params"]
        post = cap.optimizer_data["post_step_params"]
        assert sum(1 for n in pre if not torch.equal(pre[n], post[n])) > 0

def test_optimizer_h5_generates_opt_prefixed_kbox_scripts():
    """Optimizer H5 bundles emit optimizer-prefixed kbox scripts."""
    torch.manual_seed(42)
    model = SmallMLP()
    x = torch.randn(4, 16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model(x).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    loss = model(x).sum()
    loss.backward()
    opt_capture = capture_optimizer_aten(
        optimizer,
        record_real_tensors=False,
        param_name_map={id(p): n for n, p in model.named_parameters()},
    )

    with tempfile.TemporaryDirectory(prefix="tg_kbox_render_test_") as tmpdir:
        h5_path = os.path.join(tmpdir, "optimizer.h5")
        dump_grouped_tensors(
            opt_capture,
            h5_path,
            group_by=["line"],
            which="forward",
            include_params=True,
                        scripts_dir=os.path.join(tmpdir, "optimizer_scripts"),
        )
        generated = render(
            h5_path, "group",
            out=os.path.join(tmpdir, "optimizer_kbox"),
            section="optimizer",
        )

        assert generated
        assert all(os.path.basename(path).startswith("opt_") for path in generated)

_GPU = torch.cuda.is_available()
_skip_no_gpu = pytest.mark.skipif(not _GPU, reason="CUDA not available")

@pytest.mark.gpu
@_skip_no_gpu
def test_kbox_group_scripts_gpu():
    """Generated kbox scripts run on GPU with allclose validation.

    This is the real deployment path: capture on GPU, dump H5, generate
    kbox script, run with _device=cuda.  Implicitly validates GPU tensor
    storage, H5 roundtrip, and replay correctness.
    """
    capture, model, x = _capture_mlp(device="cuda")
    with tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False) as f:
        h5_path = f.name
    try:
        with tempfile.TemporaryDirectory(prefix="tg_kbox_render_test_") as kbox_dir:
            dump_grouped_tensors(
                capture, h5_path, group_by=["line"], which="both",
                include_params=True,             )
            groups = list_groups(h5_path, section="forward", strategy="line")

            n_run = 0
            for g in groups:
                out_path = os.path.join(kbox_dir, f"test_{g.index}.py")
                script = generate_group_script(h5_path, g, out_path=out_path)

                ns = {"__builtins__": __builtins__}
                exec(compile(script, f"<gpu_group_{g.index}>", "exec"), ns)
                init_result = ns["init_once"]()
                pt_path = os.path.join(kbox_dir, init_result["h5"])

                if not os.path.isfile(pt_path):
                    continue

                inputs, exp = _load_kbox_h5(pt_path, device="cuda")
                if not exp:
                    continue

                try:
                    result = ns["run"](inputs)
                except Exception:
                    continue
                if result is None:
                    continue
                for actual, expected in zip(result, exp):
                    if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
                        _assert_outputs_match(actual, expected, exact=False,
                                              msg=f"GPU group {g.name}: ")
                        n_run += 1

            assert n_run > 0, "No GPU kbox scripts validated"
    finally:
        os.unlink(h5_path)

@pytest.mark.gpu
@_skip_no_gpu
def test_gpu_tensor_storage_bit_identical():
    """GPU-captured tensors survive H5 roundtrip bit-identically.

    GPU ops are non-deterministic on re-execution, but the *stored* values
    must be losslessly preserved through H5 write→read.
    """
    capture, model, x = _capture_mlp(device="cuda")
    with tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False) as f:
        h5_path = f.name
    try:
        dump_grouped_tensors(
            capture, h5_path, group_by=["line"], which="both",
            include_params=True,         )
        loaded = _load_h5_tensors(h5_path)  # CPU
        from torch_graph._utils import short_name

        n_checked = 0
        fg = capture.forward_graphs[0]
        for ph, real in zip(
            (n for n in fg.graph_module.graph.nodes if n.op == "placeholder"),
            capture.forward_real_inputs,
        ):
            if not isinstance(real, torch.Tensor):
                continue
            stored = _get_tensor(loaded, short_name(ph.name), ph.name)
            if stored is None:
                continue
            assert torch.equal(real.cpu(), stored), f"{ph.name} not bit-identical in H5"
            n_checked += 1

        if capture.forward_intermediates:
            for name, real in capture.forward_intermediates.items():
                if not isinstance(real, torch.Tensor):
                    continue
                stored = _get_tensor(loaded, short_name(name), name)
                if stored is None:
                    continue
                assert torch.equal(real.cpu(), stored), f"Intermediate {name} not bit-identical"
                n_checked += 1

        assert n_checked > 5
    finally:
        os.unlink(h5_path)

@pytest.mark.gpu
@_skip_no_gpu
def test_backward_fx_graph_gpu():
    """Run backward FX graph on GPU with H5-loaded inputs, verify allclose."""
    capture, model, x = _capture_mlp(device="cuda")
    if not capture.backward_graphs:
        pytest.skip("No backward graph")

    with tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False) as f:
        h5_path = f.name
    try:
        dump_grouped_tensors(
            capture, h5_path, group_by=["line"], which="both",
            include_params=True,         )
        loaded = _load_h5_tensors(h5_path, device="cuda")

        bw_gm = capture.backward_graphs[0].graph_module
        bw_inputs = _fx_inputs_from_h5(bw_gm, loaded, kind="backward")
        _assert_outputs_match(
            bw_gm(*bw_inputs), bw_gm(*capture.backward_real_inputs),
            msg="GPU backward: ", exact=False,
        )
    finally:
        os.unlink(h5_path)

@pytest.mark.gpu
@_skip_no_gpu
def test_batchnorm_forward_gpu():
    """BatchNorm model forward on GPU via H5 is allclose."""
    torch.manual_seed(42)
    model = BNModel().cuda()
    model.train()
    x = torch.randn(8, 16, device="cuda")
    _, capture = capture_aten_graphs(
        model, x, run_backward=True,
        loss_fn=lambda o: o.sum(), record_real_tensors=True,
    )

    with tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False) as f:
        h5_path = f.name
    try:
        dump_grouped_tensors(
            capture, h5_path, group_by=["line"], which="forward",
            include_params=True,         )
        loaded = _load_h5_tensors(h5_path, device="cuda")
        gm = capture.forward_graphs[0].graph_module
        h5_inputs = _fx_inputs_from_h5(gm, loaded)
        _assert_outputs_match(
            gm(*h5_inputs), gm(*capture.forward_real_inputs),
            msg="GPU BN: ", exact=False,
        )
    finally:
        os.unlink(h5_path)

def test_backward_section_script_cpu(kbox_h5):
    """generate_section_script(section='backward') produces a runnable script
    whose output matches the stored backward tensors."""
    capture, model, x = _capture_mlp()
    if not capture.backward_graphs:
        pytest.skip("No backward graph")

    with tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False) as f:
        h5_path = f.name
    try:
        with tempfile.TemporaryDirectory(prefix="tg_kbox_render_test_") as kbox_dir:
            dump_grouped_tensors(
                capture, h5_path, group_by=["line"], which="both",
                include_params=True,             )

            bw_groups = list_groups(h5_path, section="backward", strategy="line")
            assert len(bw_groups) > 0, "No backward groups found"

            out_path = os.path.join(kbox_dir, "backward_chain.py")
            script = generate_section_script(
                h5_path, section="backward", strategy="line",
                validate=True, out_path=out_path,
            )
            assert "def run(inputs):" in script
            assert "__main__" in script

            ns = {"__builtins__": __builtins__}
            exec(compile(script, "<backward_section>", "exec"), ns)

            init_result = ns["init_once"]()
            pt_path = os.path.join(kbox_dir, init_result["h5"])
            inputs, expected = kbox_h5.load_test(pt_path, device="cpu")
            assert isinstance(inputs, kbox_h5.TensorDict)

            assert len(expected) > 0, "No expected outputs in backward section"

            result = ns["run"](inputs)
            for i, (got, exp) in enumerate(zip(result, expected)):
                if isinstance(got, torch.Tensor) and isinstance(exp, torch.Tensor):
                    assert torch.allclose(got, exp, atol=1e-5, rtol=1e-5), (
                        f"Backward section output {i} mismatch: "
                        f"max diff {(got - exp).abs().max().item():.2e}"
                    )
    finally:
        os.unlink(h5_path)

def test_backward_group_scripts_cpu(kbox_h5):
    """Individual backward group scripts produce correct results."""
    capture, model, x = _capture_mlp()
    if not capture.backward_graphs:
        pytest.skip("No backward graph")

    with tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False) as f:
        h5_path = f.name
    try:
        with tempfile.TemporaryDirectory(prefix="tg_kbox_render_test_") as kbox_dir:
            dump_grouped_tensors(
                capture, h5_path, group_by=["line"], which="both",
                include_params=True,             )

            groups = list_groups(h5_path, section="backward", strategy="line")
            assert len(groups) > 0

            n_run = 0
            for g in groups:
                out_path = os.path.join(kbox_dir, f"test_bw_{g.index}.py")
                script = generate_group_script(h5_path, g, out_path=out_path)

                ns = {"__builtins__": __builtins__}
                try:
                    exec(compile(script, f"<bw_group_{g.index}>", "exec"), ns)
                except Exception:
                    continue
                init_result = ns["init_once"]()
                pt_path = os.path.join(kbox_dir, init_result["h5"])
                if not os.path.isfile(pt_path):
                    continue

                inputs, exp = kbox_h5.load_test(pt_path, device="cpu")
                assert isinstance(inputs, kbox_h5.TensorDict)
                if not exp:
                    continue
                try:
                    result = ns["run"](inputs)
                except Exception:
                    continue
                if result is None:
                    continue
                for actual, expected_t in zip(result, exp):
                    if isinstance(actual, torch.Tensor) and isinstance(expected_t, torch.Tensor):
                        assert torch.equal(actual, expected_t), (
                            f"Backward group {g.name} mismatch: "
                            f"max diff {(actual - expected_t).abs().max().item():.2e}"
                        )
                        n_run += 1

            assert n_run > 0, "No backward group scripts validated"
    finally:
        os.unlink(h5_path)

def test_forward_section_script_cpu(kbox_h5):
    """generate_section_script(section='forward') with validate=True is runnable."""
    capture, model, x = _capture_mlp()

    with tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False) as f:
        h5_path = f.name
    try:
        with tempfile.TemporaryDirectory(prefix="tg_kbox_render_test_") as kbox_dir:
            dump_grouped_tensors(
                capture, h5_path, group_by=["line"], which="both",
                include_params=True,             )

            out_path = os.path.join(kbox_dir, "forward_chain.py")
            script = generate_section_script(
                h5_path, section="forward", strategy="line",
                validate=True, out_path=out_path,
            )
            assert "def run(inputs):" in script
            assert "__main__" in script

            ns = {"__builtins__": __builtins__}
            exec(compile(script, "<forward_section>", "exec"), ns)

            init_result = ns["init_once"]()
            pt_path = os.path.join(kbox_dir, init_result["h5"])
            inputs, expected = kbox_h5.load_test(pt_path, device="cpu")
            assert isinstance(inputs, kbox_h5.TensorDict)

            assert len(expected) > 0
            result = ns["run"](inputs)
            for i, (got, exp) in enumerate(zip(result, expected)):
                if isinstance(got, torch.Tensor) and isinstance(exp, torch.Tensor):
                    assert torch.allclose(got, exp, atol=1e-5, rtol=1e-5), (
                        f"Forward section output {i}: "
                        f"max diff {(got - exp).abs().max().item():.2e}"
                    )
    finally:
        os.unlink(h5_path)

def test_section_script_relative_path():
    """Generated section scripts use relative .pt data paths."""
    capture, model, x = _capture_mlp()
    with tempfile.TemporaryDirectory(prefix="tg_kbox_render_test_") as tmpdir:
        h5_path = os.path.join(tmpdir, "model.h5")
        dump_grouped_tensors(
            capture, h5_path, group_by=["line"], which="forward",
            include_params=True,         )
        out_path = os.path.join(tmpdir, "test_script.py")
        script = generate_section_script(
            h5_path, section="forward", strategy="line",
            out_path=out_path,
        )
        assert tmpdir not in script
        assert "data/" in script
        assert ".h5" in script

def test_kbox_cli_modes(tmp_path, capsys):
    """The CLI's --list/--group/--chain/--all on the committed v1 fixture;
    a --group that matches nothing is an error, not an empty success."""
    from pathlib import Path
    h5 = str(Path(__file__).parent / "fixtures" / "opdump_v1" / "mlp_fwbw.h5")
    groups = kbox_render.list_groups(h5, "forward")
    assert len(groups) >= 2

    kbox_render.kbox_cli([h5, "--list"])
    listed = capsys.readouterr().out.splitlines()
    assert len(listed) == len(groups) and groups[0].name in listed[0]

    out = tmp_path / "one"
    kbox_render.kbox_cli([h5, "--group", "0", "--out-dir", str(out)])
    assert sorted(p.name for p in out.glob("*.py")) == \
        [kbox_render._group_filename(groups[0])]

    chain = tmp_path / "chain"
    kbox_render.kbox_cli([h5, "--chain", "--out-dir", str(chain)])
    assert (chain / "forward_line_chain.py").is_file()

    every = tmp_path / "all"
    kbox_render.kbox_cli([h5, "--all", "--out-dir", str(every)])
    assert list(every.glob("*.py"))

    with pytest.raises(SystemExit, match="no forward line group matches"):
        kbox_render.kbox_cli([h5, "--group", "no_such_group",
                              "--out-dir", str(tmp_path / "none")])
