"""torch_graph.kbox_remote: a captured graph's ops as run_cubin@1 items for a
hosted KernelBox (no local GPU), and the verdict table of their results.

CPU only, except ``test_live_*``: it runs only with KG_LIVE=1 and an
explicit KBOX_MCP_URL or KBOX_MCP_BOUNDARY (rsi_core/live_optin.py), on the
background line."""
from __future__ import annotations

import json
import os

import pytest
import torch
import torch.nn as nn

from torch_graph import kbox_remote as kr
from torch_graph.export import capture_aten_graphs
from torch_graph.kbox_render import kbox_cli
from torch_graph.op_dump import dump_grouped_tensors


class _MLP(nn.Module):
    """A small model: Linear -> GELU -> Linear."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 256)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(256, 64)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class _Mixed(nn.Module):
    """A tuple-returning op (layer_norm), a Python float in a tensor slot
    (div), a 3-tensor list (cat, bound) and a 2-tensor list (cat, refused:
    the registry entry is lowered for 3)."""

    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(16)

    def forward(self, x):
        y = self.ln(x) / 2.0
        return torch.cat([y, x, y], dim=-1), torch.cat([x, y], dim=0)


def _dump(model, x, path, *, backward=True):
    _, cap = capture_aten_graphs(model, x, run_backward=backward,
                                 loss_fn=lambda o: o.sum(),
                                 record_real_tensors=True)
    dump_grouped_tensors(cap, str(path), group_by=["line"],
                         which="both" if backward else "forward",
                         include_params=True)
    return str(path)


@pytest.fixture(scope="module")
def mlp_h5(tmp_path_factory):
    torch.manual_seed(0)
    return _dump(_MLP(), torch.randn(8, 64),
                 tmp_path_factory.mktemp("mlp") / "mlp.h5")


class _Block(nn.Module):
    """A small transformer block: embedding, layer_norm, attention, SiLU MLP."""

    def __init__(s, d=32, h=4):
        super().__init__()
        s.emb = nn.Embedding(50, d)
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.f1, s.f2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        s.h = h

    def forward(s, idx):
        x = s.emb(idx)
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(C, dim=-1)
        q, k, v = (t.view(B, T, s.h, C // s.h).transpose(1, 2) for t in (q, k, v))
        a = torch.softmax(q @ k.transpose(-1, -2) / (C // s.h) ** 0.5, dim=-1) @ v
        x = x + s.o(a.transpose(1, 2).reshape(B, T, C))
        return x + s.f2(torch.nn.functional.silu(s.f1(s.ln2(x))))


class _Bf16(nn.Module):
    """bf16 ops the bf16 tier has (gelu, silu) and one it lacks (addmm)."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(1024, 1024)

    def forward(self, x):
        return self.fc(torch.nn.functional.silu(torch.nn.functional.gelu(x)))


@pytest.fixture(scope="module")
def block_h5(tmp_path_factory):
    torch.manual_seed(0)
    _, cap = capture_aten_graphs(_Block(), torch.randint(0, 50, (2, 8)),
                                 run_backward=True,
                                 loss_fn=lambda o: o.pow(2).mean(),
                                 record_real_tensors=True)
    path = tmp_path_factory.mktemp("block") / "block.h5"
    dump_grouped_tensors(cap, str(path), group_by=["line"], which="both",
                         include_params=True)
    return str(path)


@pytest.fixture(scope="module")
def bf16_h5(tmp_path_factory):
    torch.manual_seed(0)
    return _dump(_Bf16().to(torch.bfloat16),
                 torch.randn(8, 1024, dtype=torch.bfloat16),
                 tmp_path_factory.mktemp("bf16") / "bf16.h5", backward=False)


@pytest.fixture(scope="module")
def mixed_h5(tmp_path_factory):
    torch.manual_seed(0)
    return _dump(_Mixed(), torch.randn(4, 16),
                 tmp_path_factory.mktemp("mixed") / "mixed.h5",
                 backward=False)


def _bound(summary):
    return sorted((m["section"], m["op"]) for m in summary["items"])


def _refused(summary):
    return {(r["fx_name"], r["code"]) for r in summary["refused"]}


def test_the_mlp_binds_every_compute_op(mlp_h5, tmp_path):
    s = kr.build(mlp_h5, tmp_path / "remote", sections=("forward", "backward"))
    assert _bound(s) == sorted(
        [("forward", "addmm")] * 2 + [("forward", "gelu")]
        + [("backward", "mm")] * 4 + [("backward", "gelu_backward")]
        + [("backward", "sum")] * 2)
    assert not s["refused"]
    assert s["views"] >= 10               # t / view: no kernel needed
    req = json.loads((tmp_path / "remote" / "request.json").read_text())
    assert len(req["items"]) == 10
    man = json.loads((tmp_path / "remote" / "manifest.json").read_text())
    assert man["format"] == kr.MANIFEST_FORMAT
    assert [m["id"] for m in man["items"]] == [m["id"] for m in s["items"]]
    for m in man["items"]:
        assert m["cpu_residual"] == 0.0
        assert m["source"] and m["variant"] and m["atol"] > 0
    # sum's registry buffer is d0 + d1 for a d1 result: compared whole, the
    # extra elements against a NaN sentinel, with the corner stated
    tails = [m for m in man["items"] if m["op"] == "sum"]
    assert tails and all(m["tail"]["elements"] == m["tail"]["buffer"]
                         - m["tail"]["result"] > 0 for m in tails)
    assert all("not a pass signal" in m["tail"]["note"] for m in tails)


def test_every_written_item_passes_the_item_validator(mlp_h5, tmp_path):
    validate_item = pytest.importorskip("kernelbox.ref_kernels.remote_item").validate_item
    kr.build(mlp_h5, tmp_path / "r", sections=("forward", "backward"))
    for item in json.loads((tmp_path / "r" / "request.json").read_text())["items"]:
        validate_item(item)


def test_scalar_and_list_args_bind_and_layer_norm_forward_stays_refused(mixed_h5, tmp_path):
    s = kr.build(mixed_h5, tmp_path / "r", sections=("forward",))
    ops = {m["op"]: m for m in s["items"]}
    assert "div_scalar" in ops and ops["div_scalar"]["call"].endswith("div.Tensor")
    assert "cat" in ops
    assert _refused(s) == {("native_layer_norm", "multi_output"),
                           ("cat_1", "list_arg")}
    text = (tmp_path / "r" / "refused.txt").read_text()
    line = next(ln for ln in text.splitlines() if "multi_output" in ln)
    assert "mean" in line and "rstd" in line and "next:" in line


def test_the_transformer_block_binds_43_of_46(block_h5, tmp_path):
    """Day 2: of the 14 day-1 refusals only layer_norm forward (the entry
    does not write mean and rstd) and _softmax_backward_data (no registry
    kernel) stay refused."""
    s = kr.build(block_h5, tmp_path / "r", sections=("forward", "backward"))
    refused = sorted((r["op"], r["code"]) for r in s["refused"])
    assert refused == [("_softmax_backward_data", "no_registry_kernel"),
                       ("native_layer_norm", "multi_output"),
                       ("native_layer_norm", "multi_output")], refused
    assert len(s["items"]) == 43
    ops = {m["op"] for m in s["items"]}
    assert {"native_layer_norm_backward", "div_scalar", "cat", "embedding",
            "embedding_dense_backward", "sum"} <= ops
    lnb = next(m for m in s["items"] if m["op"] == "native_layer_norm_backward")
    assert len(lnb["outputs"]) == 3


def test_bf16_ops_bind_the_bf16_tier_and_bf16_addmm_is_refused(bf16_h5, tmp_path):
    s = kr.build(bf16_h5, tmp_path / "r", sections=("forward",))
    bound = {m["op"]: m for m in s["items"]}
    assert {"gelu", "silu"} <= set(bound), s
    for m in bound.values():
        assert m["precision"] == "bf16"
        assert m["rtol"] >= 2 ** -7 and "2^-7" in m["tolerance_rule"]
    assert any(r["op"] == "addmm" and r["code"] == "dtype"
               for r in s["refused"]), s["refused"]


def test_a_non_fp32_capture_is_refused_by_dtype(tmp_path):
    torch.manual_seed(0)
    h5 = _dump(nn.Linear(16, 8).to(torch.bfloat16),
               torch.randn(4, 16, dtype=torch.bfloat16), tmp_path / "b.h5",
               backward=False)
    s = kr.build(h5, tmp_path / "r", sections=("forward",))
    assert not s["items"]
    assert any(r["code"] == "dtype" and "bfloat16" in r["detail"]
               for r in s["refused"]), s["refused"]


def test_an_item_over_the_inline_cap_is_refused_too_large(mlp_h5, tmp_path):
    s = kr.build(mlp_h5, tmp_path / "r", sections=("forward",),
                 max_inline_bytes=4096)
    assert ("addmm", "too_large") in _refused(s)


class _Empty(nn.Module):
    def forward(self, x):
        return torch.nn.functional.gelu(x[:, :0]) , torch.nn.functional.gelu(x)


def test_a_zero_element_op_is_refused_and_a_rebuild_leaves_no_stale_files(tmp_path):
    torch.manual_seed(0)
    h5 = _dump(_Empty(), torch.randn(2, 4), tmp_path / "e.h5", backward=False)
    d = tmp_path / "r"
    (d).mkdir()
    (d / "results.json").write_text("{}")         # an older run's results
    s = kr.build(h5, d, sections=("forward",))
    assert any(r["code"] == "empty" for r in s["refused"]), s["refused"]
    assert [m["op"] for m in s["items"]] == ["gelu"]
    assert not (d / "results.json").exists()


def test_the_cli_writes_the_remote_dir(mlp_h5, tmp_path, capsys):
    out = tmp_path / "out"
    kbox_cli([mlp_h5, "--remote", "--section", "both", "--out-dir", str(out)])
    for name in ("request.json", "manifest.json", "refused.txt"):
        assert (out / "remote" / name).is_file(), name
    said = capsys.readouterr().out
    assert "10 op(s) bound" in said and "kbox-submit" in said
    # the "next:" hint names the token too: a URL alone does not authenticate
    nxt = next(line for line in said.splitlines() if "next:" in line)
    assert "KBOX_MCP_URL" in nxt and "KBOX_MCP_TOKEN_FILE" in nxt, nxt


# ── submit: a fake Remote stands in for the boundary ──────────────────────


class _FakeRemote:
    """A boundary stand-in: ``results(items)`` answers one call;
    ``fail_on`` maps a call number (0-based) to the exception it raises."""
    name = "fake"

    def __init__(self, results, *, max_items=64, fail_on=None):
        self._results = results
        self._max = max_items
        self._fail = dict(fail_on or {})
        self.sent = []

    def max_items(self):
        return self._max

    def run_batch(self, items):
        k = len(self.sent)
        self.sent.append(list(items))
        if k in self._fail:
            exc = self._fail[k]
            raise exc() if isinstance(exc, type) else exc
        return {"ok": True, "results": self._results(items)}

    def close(self):
        pass


def _gpu():
    return {"device_name": "NVIDIA L4", "sm_arch": "sm_89", "uuid": "u"}


def _pass(item):
    return {"kind": "run_cubin_result@1", "ok": True, "mode": "gpu_run_cubin",
            "gpu": _gpu(),
            "outputs": [{"nbytes": 4, "sha256": "0" * 64}],
            "compare": {"pass": True, "outputs": [{
                "ok": True, "max_abs": 1e-7, "max_rel": 1e-6,
                "failed_elements": 0, "numel": 1, "atol": 1e-5, "rtol": 1e-5,
                "nonfinite_mismatch": 0, "worst": []}]}}


def _fail(item):
    r = _pass(item)
    r["ok"] = False                 # the worker's ok IS the compare verdict
    r["compare"] = {"pass": False, "outputs": [{
        "ok": False, "max_abs": 0.5, "max_rel": 0.25, "failed_elements": 3,
        "numel": 2048, "atol": 1e-5, "rtol": 1e-5, "nonfinite_mismatch": 1,
        "nan": {"mismatch": 1},
        "worst": [{"index": 300, "got": 1.5, "want": 1.0, "abs_diff": 0.5}]}]}
    return r


def test_submit_all_pass_exits_0_and_writes_results(mlp_h5, tmp_path, capsys):
    d = tmp_path / "r"
    kr.build(mlp_h5, d, sections=("forward", "backward"))
    fake = _FakeRemote(lambda items: [_pass(i) for i in items])
    assert kr.submit(d, remote=fake) == 0
    out = capsys.readouterr().out
    verdicts = [ln.split()[0] for ln in out.splitlines()
                if ln.startswith(("PASS", "FAIL", "ERROR"))]
    assert verdicts == ["PASS"] * 10
    res = json.loads((d / "results.json").read_text())
    assert res["status"] == "done"
    assert len(res["items"]) == 10 and all(r["verdict"] == "PASS"
                                           for r in res["items"])


def test_a_mismatch_report_names_the_op_and_the_worst_element(mlp_h5, tmp_path, capsys):
    d = tmp_path / "r"
    kr.build(mlp_h5, d, sections=("forward",))
    # forward items in op order: addmm, gelu, addmm_1
    fake = _FakeRemote(lambda items: [
        _fail(i) if k == 1 else _pass(i) for k, i in enumerate(items)])
    assert kr.submit(d, remote=fake) == 1
    out = capsys.readouterr().out
    fail = [ln for ln in out.splitlines() if ln.startswith("FAIL")]
    assert fail and "gelu" in fail[0]
    assert "max_abs 5.00e-01" in out and "failed 3/2048" in out
    assert "nan/inf mismatch 1" in out
    # index 300 of the captured [8, 256] output
    assert "[1, 44]" in out and "got 1.5" in out and "want 1" in out
    assert "cpu replay" in out


def test_a_mismatch_with_ok_false_is_a_fail_not_an_error(mlp_h5, tmp_path, capsys):
    """The worker answers a compare mismatch with
    ok: false and no error text; that is FAIL (exit 1), never ERROR."""
    d = tmp_path / "r"
    kr.build(mlp_h5, d, sections=("forward",))
    fake = _FakeRemote(lambda items: [_fail(i) for i in items])
    assert kr.submit(d, remote=fake) == 1
    out = capsys.readouterr().out
    assert "ERROR" not in out.replace("0 ERROR", "")


@pytest.mark.parametrize("bad", [
    {"kind": "run_cubin_result@1", "ok": True, "mode": "gpu_run_cubin",
     "outputs": [{"nbytes": 4}]},
    {"kind": "run_cubin_result@999", "ok": True, "mode": "gpu_run_cubin",
     "outputs": [{"nbytes": 4}],
     "compare": {"pass": True, "outputs": [{"ok": True}]}},
    {"kind": "run_cubin_result@1", "ok": True, "mode": "gpu_run_cubin",
     "outputs": [{"nbytes": 4}], "compare": {"outputs": [{}]}},
], ids=["no-compare", "unknown-kind", "unjudgeable-compare"])
def test_an_unknown_result_state_is_an_error(mlp_h5, tmp_path, capsys, bad):
    """An item that sent expected and got back no compare, a result of
    another protocol or a compare without verdict booleans: ERROR, exit 2
    (unknown states refuse; never RAN or PASS)."""
    d = tmp_path / "r"
    kr.build(mlp_h5, d, sections=("forward",))
    fake = _FakeRemote(lambda items: [dict(bad) for _ in items])
    assert kr.submit(d, remote=fake) == 2
    out = capsys.readouterr().out
    assert "PASS " not in out and "RAN " not in out


def test_a_bf16_pass_states_its_tolerance_rule(bf16_h5, tmp_path, capsys):
    d = tmp_path / "r"
    kr.build(bf16_h5, d, sections=("forward",))
    fake = _FakeRemote(lambda items: [_pass(i) for i in items])
    assert kr.submit(d, remote=fake) == 0
    out = capsys.readouterr().out
    passes = [ln for ln in out.splitlines() if ln.startswith("PASS")]
    assert passes and all("bf16 tolerance: rtol" in ln and "2^-7" in ln
                          for ln in passes), out
    res = json.loads((d / "results.json").read_text())
    assert all("2^-7" in r["tolerance_rule"] for r in res["items"])


def test_bf16_items_are_not_sent_to_a_gpu_older_than_sm90(bf16_h5, mlp_h5, tmp_path, capsys):
    """The bf16 tier's kernels use sm_90 PTX (mul.bf16x2, tanh.bf16x2): an L4
    (sm_89) fails to compile them. kbox-submit marks them
    ERROR "not run" for a --gpu-type older than sm_90 and sends the rest."""
    d = tmp_path / "r"
    s = kr.build(bf16_h5, d, sections=("forward",))
    assert all(m["min_sm"] == 90 for m in s["items"])
    fake = _FakeRemote(lambda items: [_pass(i) for i in items])
    assert kr.submit(d, remote=fake, gpu_type="L4") == 2
    assert not fake.sent
    out = capsys.readouterr().out
    assert "sm_90" in out and "not run" in out
    res = json.loads((d / "results.json").read_text())
    assert all(r["verdict"] == "ERROR" for r in res["items"])
    fake = _FakeRemote(lambda items: [_pass(i) for i in items])
    assert kr.submit(d, remote=fake, gpu_type="H100") == 0
    assert len(fake.sent[0]) == len(s["items"])
    fake = _FakeRemote(lambda items: [_pass(i) for i in items])
    fake.gpu_type = "L4"                 # an injected Remote's own gpu type
    assert kr.submit(d, remote=fake) == 2 and not fake.sent


def _rows(n, bad=None):
    rows = []
    for i in range(n):
        ok = i != bad
        rows.append({"ok": ok, "max_abs": 0.0 if ok else 0.5, "max_rel": 0.0,
                     "failed_elements": 0 if ok else 2, "numel": 4,
                     "atol": 1e-4, "rtol": 1e-4, "nonfinite_mismatch": 0,
                     "worst": []})
    return rows


def _multi(items, rows):
    out = []
    for i in items:
        r = _pass(i)
        n = len(i["outputs"])
        rr = rows(n)
        r["compare"] = {"pass": all(x["ok"] for x in rr), "outputs": rr}
        r["ok"] = r["compare"]["pass"]
        out.append(r)
    return out


def test_a_multi_output_item_passes_only_if_every_output_does(block_h5, tmp_path, capsys):
    d = tmp_path / "r"
    s = kr.build(block_h5, d, sections=("backward",))
    lnb = [m["id"] for m in s["items"] if m["op"] == "native_layer_norm_backward"]
    fake = _FakeRemote(lambda items: _multi(items, lambda n: _rows(n, bad=n - 1)))
    assert kr.submit(d, remote=fake, only=lnb[:1]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "output 2" in out


def test_a_multi_output_item_with_too_few_compare_rows_is_an_error(block_h5, tmp_path, capsys):
    d = tmp_path / "r"
    s = kr.build(block_h5, d, sections=("backward",))
    lnb = [m["id"] for m in s["items"] if m["op"] == "native_layer_norm_backward"]
    fake = _FakeRemote(lambda items: _multi(items, lambda n: _rows(1)))
    assert kr.submit(d, remote=fake, only=lnb[:1]) == 2


def test_a_failed_item_exits_2(mlp_h5, tmp_path, capsys):
    d = tmp_path / "r"
    kr.build(mlp_h5, d, sections=("forward",))
    fake = _FakeRemote(lambda items: [
        {"ok": False, "mode": "gpu_run_cubin_error", "error": "nvrtc: boom"}
        for _ in items])
    assert kr.submit(d, remote=fake) == 2
    assert "nvrtc: boom" in capsys.readouterr().out


def test_a_failed_submit_leaves_no_stale_pass_rows(mlp_h5, tmp_path, capsys):
    """Run 1 all PASS, run 2 refused by the boundary: results.json must say
    run 2 failed, never keep run 1's PASS rows."""
    d = tmp_path / "r"
    kr.build(mlp_h5, d, sections=("forward",))
    assert kr.submit(d, remote=_FakeRemote(lambda items: [_pass(i) for i in items])) == 0
    boom = RuntimeError("router restarted")
    assert kr.submit(d, remote=_FakeRemote(lambda items: [], fail_on={0: boom})) == 2
    res = json.loads((d / "results.json").read_text())
    assert res["status"] == "failed" and "router restarted" in res["error"]
    assert not any(r["verdict"] == "PASS" for r in res["items"])
    out = capsys.readouterr().out
    assert "re-run" in out


def test_finished_chunks_are_kept_when_a_later_chunk_fails(mlp_h5, tmp_path, capsys):
    d = tmp_path / "r"
    kr.build(mlp_h5, d, sections=("forward", "backward"))       # 10 items
    fake = _FakeRemote(lambda items: [_pass(i) for i in items], max_items=4,
                       fail_on={1: RuntimeError("chunk 2 lost")})
    assert kr.submit(d, remote=fake) == 2
    assert [len(c) for c in fake.sent] == [4, 4]                # stopped after
    res = json.loads((d / "results.json").read_text())
    v = [r["verdict"] for r in res["items"]]
    assert v == ["PASS"] * 4 + ["ERROR"] * 6
    errs = [r["error"] for r in res["items"][4:]]
    assert all("not run" in e for e in errs)
    assert "chunk 2 lost" in errs[0] and "an earlier chunk failed" in errs[-1]
    out = capsys.readouterr().out
    assert out.count("--only") >= 6                              # ERROR advice


def test_a_gpu_app_still_importing_is_retried_within_a_bound(mlp_h5, tmp_path, capsys):
    """d1's offpath router refuses a BLOCKING call while the GPU image
    imports (81-123 s after a deploy); kbox-submit waits and retries."""
    d = tmp_path / "r"
    kr.build(mlp_h5, d, sections=("forward",))
    msg = ("GpuAppNotReady: KernelBox's GPU image is still importing (40 s in): "
           "each deploy imports it once. Retry in 80 s, or use submit_cubin_batch")
    fake = _FakeRemote(lambda items: [_pass(i) for i in items],
                       fail_on={0: RuntimeError(msg), 1: RuntimeError(msg)})
    slept = []
    assert kr.submit(d, remote=fake, sleep=slept.append) == 0
    assert len(fake.sent) == 3 and slept == [80, 80]
    assert "GPU app is still importing; retrying in 80 s" in capsys.readouterr().out


def test_the_gpu_app_retry_gives_up_after_its_budget(mlp_h5, tmp_path, capsys):
    d = tmp_path / "r"
    kr.build(mlp_h5, d, sections=("forward",))
    msg = "KernelBox's GPU image is still importing (1 s in): Retry in 119 s"

    class Always(_FakeRemote):
        def run_batch(self, items):
            self.sent.append(list(items))
            raise RuntimeError(msg)
    fake = Always(lambda items: [])
    slept = []
    assert kr.submit(d, remote=fake, sleep=slept.append) == 2
    assert sum(slept) <= kr.GPU_APP_RETRY_S
    res = json.loads((d / "results.json").read_text())
    assert res["status"] == "failed"


def test_chunks_split_by_encoded_size():
    items = [{"x": "a" * 1000} for _ in range(10)]
    chunks = kr._chunks(items, max_items=64, max_bytes=3500)
    assert [len(c) for c in chunks] == [3, 3, 3, 1]
    assert sum(chunks, []) == items
    assert [len(c) for c in kr._chunks(items, max_items=4, max_bytes=10 ** 9)] == [4, 4, 2]


def test_only_submits_the_named_items(mlp_h5, tmp_path):
    d = tmp_path / "r"
    s = kr.build(mlp_h5, d, sections=("forward",))
    want = s["items"][0]["id"]
    fake = _FakeRemote(lambda items: [_pass(i) for i in items])
    assert kr.submit(d, remote=fake, only=[want]) == 0
    assert len(fake.sent[0]) == 1


# ── live: one dispatch through the KernelBox MCP, on the background line ──


def _merge(dirs, out):
    """One remote dir from several builds (ids prefixed), for ONE dispatch."""
    out.mkdir(parents=True, exist_ok=True)
    items, rows, refused = [], [], []
    for tag, d in dirs:
        man = json.loads((d / "manifest.json").read_text())
        items += json.loads((d / "request.json").read_text())["items"]
        rows += [{**m, "id": f"{tag}_{m['id']}"} for m in man["items"]]
        refused += man["refused"]
    (out / "request.json").write_text(json.dumps({"items": items}))
    (out / "manifest.json").write_text(json.dumps(
        {"format": kr.MANIFEST_FORMAT, "items": rows, "refused": refused}))
    return rows, items


def _tail_controls(rows, items):
    """Two sentinel-tail controls built from the MLP's sum item, both must
    FAIL on the GPU: the worker zeroes the outputs before step 0 (as a
    kernel writing the tail would), and the grid one block short (the last
    result element is never written, so it keeps the sentinel)."""
    import copy
    k = next(i for i, m in enumerate(rows) if m["op"] == "sum" and m.get("tail"))
    written = copy.deepcopy(items[k])
    written["plan"]["steps"][0]["clear_outputs"] = True
    skipped = copy.deepcopy(items[k])
    v = skipped["plan"]["vars"]
    axis = v["SUM_AXIS"]
    v["out_max"] = int(v["d1"] if axis == 0 else v["d0"]) - 1
    return [("control_tail_written", written), ("control_element_skipped", skipped)]


@pytest.mark.live_gpu
def test_live_day2_on_a_hosted_gpu(mlp_h5, block_h5, bf16_h5, tmp_path, capsys):
    """ONE dispatch on a real GPU (KG_TG_GPU_TYPE, default L4): the MLP (10,
    two sums through the sentinel tail), the transformer block (43), the
    bf16 capture, and two sentinel controls that must FAIL."""
    Remote = pytest.importorskip("kernelbox.remote_run").Remote
    dirs = []
    for tag, h5, secs in (("mlp", mlp_h5, ("forward", "backward")),
                          ("blk", block_h5, ("forward", "backward")),
                          ("bf", bf16_h5, ("forward",))):
        dirs.append((tag, tmp_path / tag))
        kr.build(h5, dirs[-1][1], sections=secs)
    d = tmp_path / "all"
    rows, items = _merge(dirs, d)
    remote = Remote(gpu_type=os.environ.get("KG_TG_GPU_TYPE", "L4"),
                    priority="background", prog="torch_graph kbox-submit",
                    whole_step=False)
    rc = kr.submit(d, remote=remote, extra=_tail_controls(rows, items))
    out = capsys.readouterr().out
    res = json.loads((d / "results.json").read_text())
    with capsys.disabled():
        print(out)
        print("results:", d / "results.json")
    by_id = {r["id"]: r for r in res["items"]}
    sm = kr._sm_of(os.environ.get("KG_TG_GPU_TYPE", "L4"))
    held = [m["id"] for m in rows if m.get("min_sm") and sm is not None
            and sm < m["min_sm"]]
    assert all(by_id[i]["verdict"] == "ERROR" and "sm_90" in by_id[i]["error"]
               for i in held), out
    bad = [m["id"] for m in rows
           if m["id"] not in held and by_id[m["id"]]["verdict"] != "PASS"]
    assert not bad, out
    assert by_id["control_tail_written"]["verdict"] == "FAIL", out
    assert by_id["control_element_skipped"]["verdict"] == "FAIL", out
    assert rc == (2 if held else 1)


# ── a CPU-only remote client: no MCP server stack, a plain error ──────────


def _run_blocked(code, blocked):
    import subprocess
    import sys
    pre = "import sys\n" + "".join(f"sys.modules[{m!r}] = None\n" for m in blocked)
    return subprocess.run([sys.executable, "-c", pre + code],
                          capture_output=True, text=True, timeout=300)


def test_remote_build_needs_no_pydantic_or_mcp_sdk(mlp_h5, tmp_path):
    """--remote runs in an env without kernelbox's [mcp] extra (pydantic,
    the mcp SDK): the offline item validator must not pull the MCP server's
    tool modules (once a ModuleNotFoundError: pydantic from
    kernelbox/mcp/tools/profile.py)."""
    r = _run_blocked(
        "from torch_graph import kbox_remote as kr\n"
        f"s = kr.build({mlp_h5!r}, {str(tmp_path / 'r')!r}, "
        "sections=('forward', 'backward'))\n"
        "print('bound', len(s['items']))\n",
        ["pydantic", "mcp"])
    assert r.returncode == 0, r.stderr[-2000:]
    assert "bound 10" in r.stdout


def test_a_missing_kernelbox_is_one_line_naming_the_install(mlp_h5, tmp_path):
    r = _run_blocked(
        "from torch_graph.kbox_render import kbox_cli\n"
        f"kbox_cli([{mlp_h5!r}, '--remote', '--out-dir', {str(tmp_path)!r}])\n",
        ["kernelbox", "kernelbox.ref_kernels",
         "kernelbox.ref_kernels.remote_item"])
    assert r.returncode != 0
    assert "Traceback" not in r.stderr, r.stderr[-2000:]
    assert "kernelbox" in r.stderr and "pip install" in r.stderr


def test_the_remote_extra_is_a_light_client():
    """The `remote` extra must not pull kernelbox (its torch pin replaces the
    user's torch and adds ~3.5 GB of CUDA wheels on a CPU box)."""
    import tomllib
    from pathlib import Path
    py = tomllib.loads((Path(__file__).resolve().parents[2] / "torchgraph" / "pyproject.toml")
                       .read_text())
    remote = py["project"]["optional-dependencies"]["remote"]
    names = {r.split("[")[0].split(">")[0].split("<")[0].split("=")[0].strip()
             for r in remote}
    assert {"rsi-core", "mcp"} <= names
    assert not names & {"kernelbox", "torch", "cuda-python", "modal"}


def test_a_refused_submit_rewrites_results_json(mlp_h5, tmp_path, capsys):
    d = tmp_path / "r"
    kr.build(mlp_h5, d, sections=("forward",))
    (d / "results.json").write_text('{"status": "done", "items": [{"verdict": "PASS"}]}')
    assert kr.submit(d, remote=_FakeRemote(lambda i: []), only=["nope"]) == 2
    res = json.loads((d / "results.json").read_text())
    assert res["status"] == "refused" and not res["items"]


def test_a_null_or_extra_compare_row_is_an_error_not_a_pass():
    """Rows line up with outputs; [ok, ok, null, ok] for three
    expected outputs must not read as PASS."""
    ok = {"ok": True, "max_abs": 0.0}
    res = {"kind": kr.RESULT_KIND, "ok": True, "mode": "gpu_run_cubin",
           "outputs": [{}] * 3,
           "compare": {"pass": True, "outputs": [ok, ok, None, ok]}}
    assert kr._verdict(res, expects=3)[0] == "ERROR"
    res["compare"]["outputs"] = [ok, ok, ok]
    assert kr._verdict(res, expects=3)[0] == "PASS"
    res["compare"]["outputs"] = [ok, None, ok]
    assert kr._verdict(res, expects=3)[0] == "ERROR"


def test_the_gpu_app_retry_budget_counts_the_refused_calls_too(mlp_h5, tmp_path, capsys):
    """Calls that take 100 s each, refused with 'Retry in 80 s',
    must stop within the 300 s budget counting the calls' own time."""
    d = tmp_path / "r"
    kr.build(mlp_h5, d, sections=("forward",))
    now = [0.0]
    msg = "KernelBox's GPU image is still importing (1 s in): Retry in 80 s"

    starts = []

    class Slow(_FakeRemote):
        def run_batch(self, items):
            self.sent.append(list(items))
            starts.append(now[0])
            now[0] += 100.0
            raise RuntimeError(msg)

    def sleep(s):
        now[0] += s
    fake = Slow(lambda items: [])
    assert kr.submit(d, remote=fake, sleep=sleep, clock=lambda: now[0]) == 2
    # no retry starts after the budget (the call times counted), and the
    # old sleep-only count would have started one at 360 s
    assert starts == [0.0, 180.0, 300.0]


def test_a_keepdim_true_sum_binds_a_keepdim_true_variant(mlp_h5, tmp_path):
    """The bias grads are sum.dim_IntList(g, [0], True); the manifest
    label says keepdim_true (it said dim_0_keepdim_false: equal values,
    misleading label)."""
    s = kr.build(mlp_h5, tmp_path / "remote", sections=("backward",))
    sums = [m for m in s["items"] if m["op"] == "sum"]
    assert len(sums) == 2
    for m in sums:
        assert m["variant"] == "dim_0_keepdim_true", m
        assert m["out_shape"][0] == 1 and len(m["out_shape"]) == 2
        assert m["cpu_residual"] == 0.0
        assert "variant_note" not in m


def test_bool_literals_read_the_schema_with_defaults():
    class _Op:
        def __init__(self, args, kwargs=None):
            self.args, self.kwargs = args, kwargs or {}

    ref = {"ref": "x"}
    assert kr._bool_literals("sum", "dim_IntList", _Op([ref, [0], True])) \
        == {"keepdim": True}
    assert kr._bool_literals("sum", "dim_IntList", _Op([ref, [0]])) \
        == {"keepdim": False}
    assert kr._bool_literals("gelu", "default", _Op([ref])) == {}
    assert kr._bool_literals("no_such_op", "default", _Op([ref])) == {}
