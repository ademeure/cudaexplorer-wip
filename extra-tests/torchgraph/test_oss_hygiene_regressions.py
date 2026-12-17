"""Regression tests for OSS hygiene, sandboxing, security, and correctness fixes."""

from __future__ import annotations

import ast
import gc
import os
import subprocess
import sys
import types
import weakref
from pathlib import Path

import pytest
import torch
import torch.nn as nn


def test_capture_inductor_debug_isolates_cache_dir_and_restores_trace(monkeypatch, tmp_path):
    from torch_graph import triton as triton_mod
    import torch._inductor.codecache as codecache
    import torch._inductor.config as inductor_config

    user_cache = tmp_path / "user_inductor_cache"
    user_cache.mkdir()
    sentinel = user_cache / "keep_me.bin"
    sentinel.write_text("precious", encoding="utf-8")

    monkeypatch.delitem(sys.modules, "torch_graph.auto_install", raising=False)
    monkeypatch.setattr(codecache, "cache_dir", lambda: str(user_cache))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(user_cache))
    monkeypatch.setattr(inductor_config.trace, "enabled", False)
    seen_env_dirs: list[str | None] = []

    def fake_compile(fn, **kwargs):
        seen_env_dirs.append(codecache.os.environ.get("TORCHINDUCTOR_CACHE_DIR"))
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(
        triton_mod,
        "_find_and_parse_debug_artifacts_split",
        lambda debug_dir: (triton_mod.TritonCapture(), None),
    )

    triton_mod.capture_inductor_debug(lambda x: x + 1, torch.tensor([1.0]))

    assert sentinel.read_text(encoding="utf-8") == "precious"
    assert seen_env_dirs and seen_env_dirs[0] != str(user_cache)
    assert codecache.os.environ.get("TORCHINDUCTOR_CACHE_DIR") == str(user_cache)
    assert inductor_config.trace.enabled is False


def test_write_scripts_dir_preserves_existing_files_and_sanitizes_long_names(tmp_path):
    from torch_graph._op_dump_write import _write_scripts_dir

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    stranger = scripts_dir / "do_not_delete.txt"
    stranger.write_text("safe", encoding="utf-8")

    long_name = 'weird:group/name|with spaces & "quotes" ' + ("x" * 220)
    rec = types.SimpleNamespace(
        name="relu",
        call="torch.ops.aten.relu.default",
        args=[{"ref": "x"}],
        kwargs={},
    )
    group = types.SimpleNamespace(name=long_name, record_ops=[rec])
    group2 = types.SimpleNamespace(name=long_name + "_different_suffix", record_ops=[rec])

    written = _write_scripts_dir(str(scripts_dir), {"fw": [group, group2]})
    assert written == 2
    assert stranger.read_text(encoding="utf-8") == "safe"
    py_files = sorted(p.name for p in scripts_dir.glob("*.py"))
    assert len(py_files) == 2
    assert all(len(name) <= 125 for name in py_files)
    assert all("/" not in name and ":" not in name and "|" not in name for name in py_files)


def test_write_scripts_dir_rerun_replaces_only_its_own_scripts(tmp_path):
    """A re-run into an existing output tree leaves no stale or duplicate replay scripts (main
    cleared the folder), while files the writer did not write stay."""
    from torch_graph._op_dump_write import _write_scripts_dir

    rec = types.SimpleNamespace(name="relu", call="torch.ops.aten.relu.default", args=[{"ref": "x"}], kwargs={})

    def groups(*names):
        return [types.SimpleNamespace(name=name, record_ops=[rec]) for name in names]

    scripts_dir = tmp_path / "scripts"
    assert _write_scripts_dir(str(scripts_dir), {"forward/line": groups("a", "b"), "backward/line": groups("c")}) == 3
    old_name = scripts_dir / "a script under an older name.py"
    old_name.write_text((scripts_dir / "forward" / "line" / "a.py").read_text())
    (scripts_dir / "mine.py").write_text("print('mine')\n")
    (scripts_dir / "notes.txt").write_text("keep\n")

    assert _write_scripts_dir(str(scripts_dir), {"groups": groups("a", "d")}) == 2
    left = sorted(p.relative_to(scripts_dir).as_posix() for p in scripts_dir.rglob("*") if p.is_file())
    assert left == ["a.py", "d.py", "mine.py", "notes.txt"]
    assert (scripts_dir / "mine.py").read_text() == "print('mine')\n"


def _relu_groups(*names):
    rec = types.SimpleNamespace(name="relu", call="torch.ops.aten.relu.default", args=[{"ref": "x"}], kwargs={})
    return [types.SimpleNamespace(name=name, record_ops=[rec]) for name in names]


def test_write_scripts_dir_removes_its_crlf_scripts_and_writes_lf(tmp_path):
    """A script written on Windows starts with CRLF, and a re-run still recognises it as its own."""
    from torch_graph._op_dump_write import _SCRIPT_HEADER, _write_scripts_dir

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    old = scripts_dir / "old.py"
    old.write_bytes((_SCRIPT_HEADER + "outputs['y'] = 1\n").replace("\n", "\r\n").encode())

    assert _write_scripts_dir(str(scripts_dir), {"groups": _relu_groups("a")}) == 1
    assert not old.exists()
    assert b"\r\n" not in (scripts_dir / "a.py").read_bytes()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no os.mkfifo on this platform")
def test_write_scripts_dir_skips_a_fifo_named_like_a_script(tmp_path):
    """Opening a FIFO blocks until a writer comes, so the writer must not open one."""
    import threading
    from torch_graph._op_dump_write import _write_scripts_dir

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    fifo = scripts_dir / "pipe.py"
    os.mkfifo(fifo)
    result = []
    worker = threading.Thread(target=lambda: result.append(
        _write_scripts_dir(str(scripts_dir), {"groups": _relu_groups("a")})), daemon=True)
    worker.start()
    worker.join(10)
    blocked = worker.is_alive()
    if blocked:  # a reader waiting in open() is released by this open; a merely slow worker is not
        try:     # in open(), and then the open raises ENXIO
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass
        worker.join(10)
    assert not blocked, "_write_scripts_dir opened the FIFO"
    assert result == [1]
    assert fifo.exists()


def test_write_scripts_dir_names_a_script_of_its_own_it_cannot_remove(tmp_path, monkeypatch, caplog):
    """A read-only folder or a Windows sharing violation leaves an old script beside the new ones,
    so the writer says which one."""
    from torch_graph._op_dump_write import _write_scripts_dir

    scripts_dir = tmp_path / "scripts"
    assert _write_scripts_dir(str(scripts_dir), {"groups": _relu_groups("stuck")}) == 1
    real_unlink = os.unlink

    def unlink_refused(path, *args, **kwargs):
        if os.fspath(path).endswith("stuck.py"):
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink_refused)
    with caplog.at_level("WARNING", logger="torch_graph.op_dump"):
        assert _write_scripts_dir(str(scripts_dir), {"groups": _relu_groups("a")}) == 1
    monkeypatch.undo()
    assert sorted(p.name for p in scripts_dir.iterdir()) == ["a.py", "stuck.py"]
    assert "stuck.py" in caplog.text


def test_write_scripts_dir_skips_a_script_that_vanishes(tmp_path, monkeypatch):
    """Two runs into one folder race, so a script that another run removes is skipped."""
    from torch_graph._op_dump_write import _write_scripts_dir

    scripts_dir = tmp_path / "scripts"
    assert _write_scripts_dir(str(scripts_dir), {"groups": _relu_groups("gone")}) == 1
    real_lstat = os.lstat

    def lstat_after_the_other_run(path, *args, **kwargs):
        if os.fspath(path).endswith("gone.py"):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat_after_the_other_run)
    assert _write_scripts_dir(str(scripts_dir), {"groups": _relu_groups("a")}) == 1
    monkeypatch.undo()
    assert sorted(p.name for p in scripts_dir.iterdir()) == ["a.py"]


def test_git_snapshot_records_unknown_dirty_when_status_times_out(tmp_path, monkeypatch):
    from torch_graph import capture_artifacts

    status_timeout = True

    def fake_run(cmd, **kwargs):
        if "status" in cmd and status_timeout:
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))
        return subprocess.CompletedProcess(cmd, 0, stdout="" if "status" in cmd else "x\n", stderr="")

    monkeypatch.setattr(capture_artifacts.subprocess, "run", fake_run)
    assert capture_artifacts._git_snapshot(tmp_path)["dirty"] is None
    status_timeout = False
    assert capture_artifacts._git_snapshot(tmp_path)["dirty"] is False


def test_export_writes_loadable_code_for_a_path_weights_path(tmp_path):
    import importlib.util
    from torch_graph.export import capture_aten_graphs, export_aten_program

    torch.manual_seed(0)
    _, cap = capture_aten_graphs(nn.Linear(4, 4), torch.randn(2, 4), loss_fn=lambda o: o.sum(),
                                 record_real_tensors=True)
    out = tmp_path / "lin_aten.py"
    export_aten_program(cap, str(out), weights_path=tmp_path / "lin.pt", skip_weight_stubs=False)
    text = out.read_text(encoding="utf-8")
    assert "PosixPath(" not in text and "WindowsPath(" not in text
    spec = importlib.util.spec_from_file_location("tg_path_weights_aten", out)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.weights


def test_stack_location_preserves_user_paths_containing_torch():
    from torch_graph.internal_ir import SourceFacts

    trace = (
        '  File "/workspace/my_torch_project/models/gpt.py", line 42, in forward\n'
        "    out = self.proj(x)\n"
        '  File "/venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1700, in _call_impl\n'
        "    return forward_call(*args, **kwargs)"
    )
    facts = SourceFacts(modules=(), functions=(), stack_trace=trace)
    loc = facts.stack_location(policy="opdump")
    assert loc["file"] == "/workspace/my_torch_project/models/gpt.py"
    assert loc["line"] == 42


def test_dump_cli_executes_script_once_and_exits_zero_when_empty(tmp_path, capsys):
    """A script that calls no model is run once and exits 0 (main's exit code, which wrappers that
    dump many scripts rely on)."""
    from torch_graph import op_dump

    counter = tmp_path / "runs.txt"
    script = tmp_path / "empty_script.py"
    script.write_text(
        f"with open({str(counter)!r}, 'a', encoding='utf-8') as f:\n    f.write('1\\n')\n",
        encoding="utf-8",
    )
    out_h5 = tmp_path / "out.h5"

    op_dump.dump_cli([str(script), "-o", str(out_h5)])

    assert "No models found in script." in capsys.readouterr().out
    assert counter.read_text(encoding="utf-8").splitlines() == ["1"]


def test_auto_main_exits_zero_when_a_script_calls_no_model(tmp_path, monkeypatch):
    from torch_graph import auto

    script = tmp_path / "no_model.py"
    script.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["torch-graph", str(script), "-o", str(tmp_path / "out")])
    auto.main()


def test_auto_main_exits_nonzero_on_broken_script(tmp_path, monkeypatch):
    from torch_graph import auto

    broken = tmp_path / "broken.py"
    broken.write_text("def broken(:\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["torch-graph", str(broken), "-o", str(tmp_path)])
    with pytest.raises(SystemExit) as exc_info:
        auto.main()
    assert exc_info.value.code != 0


def test_auto_install_optimizer_replay_capture_does_not_leak_strong_refs(capture_state, tmp_path):
    ai = capture_state
    ai.configure(cache_dir=str(tmp_path), replay_optimizer=True, verbose=False)
    ai.patch()

    p = nn.Parameter(torch.randn(4, 4))
    opt = torch.optim.SGD([p], lr=0.01)
    opt_id = id(opt)
    opt_ref = weakref.ref(opt)

    (p * p).sum().backward()
    opt.step()
    assert opt_id in ai._optimizer_captured
    assert ai._optimizer_captured[opt_id]["replay"] is not None

    del opt
    gc.collect()

    assert opt_ref() is None
    assert opt_id not in ai._patched_optimizer_instances
    assert opt_id not in ai._optimizer_captured
    assert opt_id not in ai._optimizer_refs


def test_auto_install_optimizer_tracking_does_not_leak_strong_refs(capture_state):
    ai = capture_state
    ai.patch()

    p = nn.Parameter(torch.randn(4, 4))
    opt = torch.optim.SGD([p], lr=0.01)
    opt_id = id(opt)
    opt_ref = weakref.ref(opt)
    ai._optimizer_captured[opt_id] = {"source": "test"}

    del opt
    gc.collect()

    assert opt_ref() is None
    assert opt_id not in ai._patched_optimizer_instances
    assert opt_id not in ai._optimizer_captured


def test_auto_install_drops_a_dead_optimizers_capture_after_unpatch(capture_state):
    """unpatch() keeps the optimizer weakrefs, so a dead optimizer's capture entry still goes, and an
    entry whose weakref is dead counts as stale for the optimizer now at that id."""
    ai = capture_state
    ai.patch()

    p = nn.Parameter(torch.randn(4, 4))
    opt = torch.optim.SGD([p], lr=0.01)
    opt_id = id(opt)
    ai._optimizer_captured[opt_id] = {"source": "test"}
    ai.unpatch()
    del opt
    gc.collect()
    assert opt_id not in ai._optimizer_captured

    class _Gone:
        pass

    gone = _Gone()
    dead_ref = weakref.ref(gone)
    del gone
    opt = torch.optim.SGD([p], lr=0.01)
    ai._optimizer_refs[id(opt)] = dead_ref
    ai._optimizer_captured[id(opt)] = {"source": "stale"}
    ai._track_optimizer_weakref(opt, id(opt))
    assert id(opt) not in ai._optimizer_captured


def test_auto_install_held_bound_step_keeps_its_optimizer(capture_state, tmp_path):
    """`step = SGD(params).step; step()` updates the weights, as in plain PyTorch and on main."""
    ai = capture_state
    ai.configure(cache_dir=str(tmp_path), verbose=False)
    ai.patch()

    p = nn.Parameter(torch.ones(2))
    p.grad = torch.ones(2)
    step = torch.optim.SGD([p], lr=0.1).step
    gc.collect()
    step()
    assert torch.allclose(p.detach(), torch.full((2,), 0.9))


def test_register_optimizer_held_bound_step_keeps_its_optimizer(capture_state):
    ai = capture_state
    ai.configure(capture_optimizer=False)

    class Opt:
        def step(self):
            return "ok"

    opt = Opt()
    ai.register_optimizer(opt)
    step = opt.step
    del opt
    gc.collect()
    assert step() == "ok"


def test_param_slot_identifier_keywords_and_validate_sequential_shapes():
    from torch_graph._utils import param_slot_identifier
    from torch_graph.install import _validate_shapes

    assert param_slot_identifier("in") == "p_in"
    assert param_slot_identifier("class") == "p_class"
    assert param_slot_identifier("None") == "p_None"
    assert param_slot_identifier("0.weight") == "p_0_weight"

    model = nn.Sequential(nn.Linear(4, 3))

    def fake_aten(p_0_weight: "float32[9, 4]"):
        return p_0_weight

    with pytest.raises(ValueError, match="Shape mismatch"):
        _validate_shapes(model, ["0.weight"], fake_aten)


def test_derive_named_intermediate_sanitizes_hyphens_and_keywords():
    from torch_graph._export_naming import _derive_named_intermediate

    node_mod = types.SimpleNamespace(
        op="call_function",
        target=types.SimpleNamespace(__name__="relu"),
        meta={"nn_module_stack": {"k": ("self.block1-0", nn.ReLU)}},
    )
    derived_mod = _derive_named_intermediate(node_mod)
    assert derived_mod is not None and derived_mod.isidentifier()
    assert "-" not in derived_mod

    node_kw = types.SimpleNamespace(
        op="call_function",
        target=types.SimpleNamespace(__name__="class"),
        meta={"source_fn_stack": [("in", None)]},
    )
    assert _derive_named_intermediate(node_kw) == "in_class"

    import keyword
    # Force an exact Python keyword by using empty src_fn and mod_path "self.123" vs keyword
    node_num = types.SimpleNamespace(
        op="call_function",
        target=types.SimpleNamespace(__name__="0"),
        meta={"nn_module_stack": {"k": ("self.0", nn.ReLU)}},
    )
    derived_num = _derive_named_intermediate(node_num)
    assert derived_num is not None and derived_num.isidentifier() and not keyword.iskeyword(derived_num)


def test_uninstall_invokes_hop_cleanup():
    from torch_graph import install as install_mod

    class Tiny(nn.Module):
        def forward(self, x):
            return x

    model = Tiny()
    orig_fwd = model.forward
    called = []

    def compiled_fwd(x):
        return x

    compiled_fwd._hop_cleanup = lambda: called.append(True)
    model._original_forward = orig_fwd
    model._aten_installed = True
    model.forward = compiled_fwd

    install_mod.uninstall(model)
    assert called == [True]
    assert model.forward == orig_fwd


def test_standalone_does_not_patch_torch_compile_and_escapes_header(tmp_path):
    code = (
        "import sys\n"
        "from torch_graph import standalone\n"
        "assert 'torch_graph.auto_install' not in sys.modules\n"
        "assert standalone._get_inner_replay_plan(object()) is None\n"
        "assert 'torch_graph.auto_install' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout

    from torch_graph.standalone import _build_header

    header = _build_header(
        tmp_path / 'dir"quote' / "m_aten.py",
        tmp_path / "dir\\slash" / 'state"name.pt',
        'bad"""model"',
        5,
    )
    ast.parse(header)
    assert "weights_only=True" in header


def test_kbox_render_safe_docstring():
    from torch_graph.kbox_render import _safe_docstring

    raw = 'op """ weird \\ path trailing"'
    escaped = _safe_docstring(raw)
    ast.parse(f'"""{escaped}\n"""')


def test_tensor_dump_precision_and_nonnegative_std(monkeypatch):
    from torch_graph.tensor_dump import _compare_tensor_pair, compute_tensor_stats

    a = torch.tensor([1.0 + 1e-10], dtype=torch.float64)
    b = torch.tensor([1.0], dtype=torch.float64)
    cmp = _compare_tensor_pair("x", a, b, atol=1e-12, rtol=1e-12)
    assert not cmp.matches
    assert cmp.max_abs_diff > 5e-11

    monkeypatch.setattr(
        torch,
        "var_mean",
        lambda t, *args, **kwargs: (torch.tensor(-1e-12), torch.tensor(1.5)),
    )
    stats = compute_tensor_stats({"t": torch.tensor([1.0, 2.0])})
    assert stats["t"]["std"] == 0.0

    import math
    monkeypatch.setattr(
        torch,
        "var_mean",
        lambda t, *args, **kwargs: (torch.tensor(float("nan")), torch.tensor(float("nan"))),
    )
    nan_stats = compute_tensor_stats({"t": torch.tensor([1.0, float("nan")])})
    assert math.isnan(nan_stats["t"]["std"])


def test_sanitize_remote_url_preserves_ipv6_brackets():
    from torch_graph.capture_artifacts import _sanitize_remote_url

    assert _sanitize_remote_url("https://user:pass@[::1]:8443/repo.git") == "https://[::1]:8443/repo.git"
    assert _sanitize_remote_url("https://user@github.com/org/repo.git") == "https://github.com/org/repo.git"


def test_op_dump_cli_detects_imported_and_annotated_recipes(monkeypatch, tmp_path):
    from torch_graph import extract, op_dump

    for src in ("from other import setup\n", "setup: object = lambda: {}\n"):
        script = tmp_path / "recipe.py"
        script.write_text(src)
        seen = []
        monkeypatch.setattr(extract, "load_recipe", lambda p, setup_fn="setup": seen.append((p, setup_fn)) or {"model": nn.Linear(2, 2), "sample_args": (torch.randn(1, 2),)})
        monkeypatch.setattr(extract, "extract_training_step", lambda **kw: (_ for _ in ()).throw(RuntimeError("stop-after-detect")))
        with pytest.raises(RuntimeError, match="stop-after-detect"):
            op_dump.dump_cli([str(script), "-o", str(tmp_path / "out.h5")])
        assert seen == [(str(script), "setup")]


def test_ai_fn_proxy_nan_unchanged_not_marked_mutated(capture_state, tmp_path):
    ai = capture_state
    ai.configure(cache_dir=str(tmp_path), record_real_tensors=False)
    ai.patch()

    @torch.compile
    def fn(x):
        return x * 2

    t = torch.tensor([1.0, float("nan"), 3.0])
    out = fn(t)
    assert len(fn._variants) == 1
    assert torch.equal(torch.isnan(out), torch.tensor([False, True, False]))
    variant = next(iter(fn._variants.values()))
    assert not variant.mutated_arg_indices
    assert not variant.mutated_input_refs

    @torch.compile
    def mut_fn(x):
        x.add_(1.0)
        return x * 2

    m = torch.tensor([1.0, float("nan")])
    mut_fn(m)
    mut_variant = next(iter(mut_fn._variants.values()))
    assert mut_variant.mutated_arg_indices == [0]

    @torch.compile
    def fill_fn(x):
        x.nan_to_num_(nan=0.0)
        return x

    f = torch.tensor([1.0, float("nan")])
    fill_fn(f)
    fill_variant = next(iter(fill_fn._variants.values()))
    assert fill_variant.mutated_arg_indices == [0]


def test_register_optimizer_is_idempotent_and_allows_gc(capture_state):
    import gc
    import weakref
    ai = capture_state

    class Opt:
        def __init__(self):
            self.calls = 0

        def step(self):
            self.calls += 1
            return "ok"

    opt = Opt()
    orig_func = Opt.step
    ai.register_optimizer(opt)
    ai.register_optimizer(opt)
    assert ai._registered_optimizers[id(opt)]["original_step"] is orig_func
    assert not callable(opt.step.__dict__.get("_torch_graph_inner"))
    assert "wrapped_step" not in ai._registered_optimizers[id(opt)]
    assert opt.step() == "ok"
    assert opt.calls == 1
    assert opt.step() == "ok"
    assert opt.calls == 2

    opt_id = id(opt)
    ref = weakref.ref(opt)
    del opt
    gc.collect()
    assert ref() is None
    assert opt_id not in ai._registered_optimizers


def test_reinstall_invokes_previous_hop_cleanup():
    from torch_graph import install as install_mod

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))

        def forward(self, x):
            return x + self.w

    model = Tiny()
    called = []
    prev_fwd = lambda x: x
    prev_fwd._hop_cleanup = lambda: called.append(True)
    model._original_forward = Tiny.forward.__get__(model, Tiny)
    model._aten_installed = True
    model.forward = prev_fwd

    aten_mod = types.SimpleNamespace(forward=lambda w, x: x + w, backward=None)
    install_mod.install(model, aten_mod, param_paths=["w"], validate=False)
    assert called == [True]
    install_mod.uninstall(model)


def test_custom_ops_loader_cleans_up_failed_package_and_skips_reload(tmp_path):
    import os
    from io import StringIO
    from torch_graph.custom_ops import OpProvider, emit_custom_op_imports

    pkg_dir = tmp_path / "tg_fail_op_pkg"
    pkg_dir.mkdir()
    so_path = pkg_dir / "dummy.so"
    so_path.write_bytes(b"")
    (pkg_dir / "__init__.py").write_text("raise RuntimeError('init-boom')\n")

    buf = StringIO()
    emit_custom_op_imports(buf, [
        OpProvider(namespace="tg_fail_ns", example_op="op", so_path=str(so_path), so_filename="dummy.so"),
    ])
    ns = {"os": os, "torch": types.SimpleNamespace(ops=types.SimpleNamespace(load_library=lambda p: None))}
    with pytest.raises(RuntimeError, match="init-boom"):
        exec(buf.getvalue(), ns)
    assert "tg_fail_op_pkg" not in sys.modules

    pkg_ok = tmp_path / "tg_ok_op_pkg"
    pkg_ok.mkdir()
    (pkg_ok / "dummy.so").write_bytes(b"")
    (pkg_ok / "__init__.py").write_text(
        "import sys\n"
        "try:\n"
        "    COUNT += 1\n"
        "except NameError:\n"
        "    COUNT = 1\n"
        "sys._tg_test_ops.tg_ok_ns = type('Ns', (), {'op': lambda *a: None})()\n"
    )
    buf_ok = StringIO()
    emit_custom_op_imports(buf_ok, [
        OpProvider(namespace="tg_ok_ns", example_op="op", so_path=str(pkg_ok / "dummy.so"), so_filename="dummy.so"),
    ])
    sys._tg_test_ops = ns["torch"].ops
    try:
        exec(buf_ok.getvalue(), ns)
        assert sys.modules["tg_ok_op_pkg"].COUNT == 1
        delattr(ns["torch"].ops, "tg_ok_ns")
        ns["_load_custom_ops"]("dummy.so", str(pkg_ok / "dummy.so"), "tg_ok_ns", "op")
        assert sys.modules["tg_ok_op_pkg"].COUNT == 1
    finally:
        sys.modules.pop("tg_ok_op_pkg", None)
        if hasattr(sys, "_tg_test_ops"):
            delattr(sys, "_tg_test_ops")


def test_custom_ops_loader_finds_hf_kernel_in_its_repo_snapshots_only(tmp_path, monkeypatch):
    """An export made on one host finds a Hugging Face hub kernel in this host's hub cache (main
    searched the whole hub), looking only under the captured repo's snapshots."""
    import os
    from io import StringIO
    from torch_graph import custom_ops

    repo = "models--kernels-community--activation"
    captured = f"/srv/elsewhere/.cache/huggingface/hub/{repo}/snapshots/f00d/build/torch-cpu/_ops.so"
    custom_ops.op_registrations["tg_hf_ns"] = custom_ops.OpRegistration(namespace="tg_hf_ns", so_path=captured)
    try:
        providers = custom_ops.build_op_providers({"tg_hf_ns": "op"})
    finally:
        custom_ops.op_registrations.pop("tg_hf_ns", None)
    buf = StringIO()
    custom_ops.emit_custom_op_imports(buf, providers)

    loaded = []

    def load_library(path):
        loaded.append(path)
        ops.tg_hf_ns = types.SimpleNamespace(op=lambda *a: None)

    def run_export():
        loaded.clear()
        if hasattr(ops, "tg_hf_ns"):
            del ops.tg_hf_ns
        exec(buf.getvalue(), {"os": os, "torch": types.SimpleNamespace(ops=ops)})
        return loaded

    ops = types.SimpleNamespace(load_library=load_library)
    monkeypatch.delenv("TORCH_GRAPH_CUSTOM_OP_DIR", raising=False)
    other_repo = tmp_path / "hub" / "models--someone--else" / "snapshots" / "abc" / "_ops.so"
    other_repo.parent.mkdir(parents=True)
    other_repo.write_bytes(b"")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    with pytest.raises(FileNotFoundError, match="_ops.so"):
        run_export()

    so = tmp_path / "hub" / repo / "snapshots" / "beef" / "build" / "torch-cpu" / "_ops.so"
    so.parent.mkdir(parents=True)
    so.write_bytes(b"")
    assert run_export() == [str(so)]

    monkeypatch.delenv("HF_HUB_CACHE")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert run_export() == [str(so)]


def test_safe_script_filename_casefold_and_sanitize_scp_url():
    from torch_graph._op_dump_write import _safe_script_filename
    from torch_graph.capture_artifacts import _sanitize_remote_url

    used: set[str] = set()
    first = _safe_script_filename("MyGroup", used)
    second = _safe_script_filename("mygroup", used)
    assert first == "MyGroup.py"
    assert second != first and second.lower() != first.lower()
    bounded = _safe_script_filename("." * 125 + "abc", used)
    assert len(bounded) <= 123

    assert _sanitize_remote_url("git@github.com:org/repo.git") == "github.com:org/repo.git"
    assert _sanitize_remote_url("deploy:tok@github.com:org/repo.git") == "github.com:org/repo.git"
    assert _sanitize_remote_url("ssh://git@github.com/org/repo.git") == "ssh://github.com/org/repo.git"
    assert _sanitize_remote_url("ssh://user:pass@github.com/org/repo.git") == "ssh://github.com/org/repo.git"
    assert _sanitize_remote_url("gcrypt::https://tok:sec@example.com/repo.git?token=secret#frag") == "gcrypt::https://example.com/repo.git"
    assert _sanitize_remote_url("https://tok:sec@example.com?token=1") == "https://example.com"
    assert _sanitize_remote_url("https://tok:sec@example.com?token=ab/cd") == "https://example.com"
    assert _sanitize_remote_url("https://tok:sec@example.com:badport/repo.git") == "https://example.com:badport/repo.git"
    assert _sanitize_remote_url("https://host/org/repo.git?x=1#frag") == "https://host/org/repo.git"
    # An `@` after the first `/`, `?` or `#` that follows `://` is a password that holds one of them or
    # a path or query that holds an `@`: neither reading is printed, so no part of either secret is.
    assert _sanitize_remote_url("https://user:p#ss@host/r") == "https://[redacted]"
    assert _sanitize_remote_url("https://example.com?token=abc@def") == "https://[redacted]"
    assert _sanitize_remote_url("https://h?next=/x@y") == "https://[redacted]"
    assert _sanitize_remote_url("https://u:p?x/y@host/r") == "https://[redacted]"
    assert _sanitize_remote_url("https://user:pa/ss@host/r") == "https://[redacted]"
    assert _sanitize_remote_url("https://user:p@ss@host/r") == "https://host/r"
    assert _sanitize_remote_url("u:p@ss@host:r") == "host:r"
    assert _sanitize_remote_url("host:repo@v1") == "host:repo@v1"
    # Text before `://` that is no scheme name makes the address scp-style.
    assert _sanitize_remote_url("deploy:tok@host:mirror/https://up/r.git") == "host:mirror/https://up/r.git"
    # An address with `://` and an `@` that is neither a URL nor scp-style is not printed at all.
    assert _sanitize_remote_url("a::b::https://u:p@h/r") == "a::[redacted]"
    assert _sanitize_remote_url("my_scheme://u:p@h/r") == "[redacted]"
    assert _sanitize_remote_url("://u:p@h") == "[redacted]"


def test_safe_docstring_trailing_triple_quotes_roundtrip():
    from torch_graph._utils import safe_docstring

    for raw in ("", 'a"', 'a""', 'a"""', 'a""""', '"""', r'a\"', r'a\"\"\"', "line1\rline2"):
        escaped = safe_docstring(raw)
        assert ast.literal_eval(f'"""{escaped}"""') == raw, (raw, escaped)


def test_patch_and_reload_restore_both_compile_and_optimizer(capture_state):
    import importlib
    import torch_graph
    ai = capture_state

    ai.patch()
    saved_compile = ai._real_torch_compile
    saved_init = ai._real_optimizer_init
    assert saved_compile is not None and saved_init is not None
    try:
        reloaded = importlib.reload(ai)
        assert reloaded._real_torch_compile is saved_compile
        assert reloaded._real_optimizer_init is saved_init
        param = nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([param], lr=0.1)
        assert getattr(opt.step, "_torch_graph_wrapped", False)
        reloaded.unpatch()
        assert torch.compile is saved_compile
        assert torch.optim.Optimizer.__init__ is saved_init
    finally:
        torch.compile = saved_compile
        torch.optim.Optimizer.__init__ = saved_init
        sys.modules["torch_graph.auto_install"] = ai
        torch_graph.auto_install = ai


def test_standalone_load_escapes_filenames_and_does_not_inherit_annotations(tmp_path):
    from torch_graph.standalone import _generate_inner_fn_script, _generate_monolithic_script, _load_aten_module

    aten_file = tmp_path / "ann_aten.py"
    aten_file.write_text('Spec = "f32[2, 3]"\ndef forward(x: Spec):\n    return x\n')
    aten_file.chmod(0o600)
    tmp_path.chmod(0o700)
    mod = _load_aten_module(aten_file)
    assert mod.forward.__annotations__["x"] == "f32[2, 3]"

    m_path = tmp_path / 'model"v1_aten.py'
    s_path = tmp_path / "state.pt"
    src = _generate_monolithic_script(
        model_aten_path=m_path,
        opt_aten_path=None,
        state_path=s_path,
        n_fw=2, num_mutations=0, num_real_outputs=1,
        param_positions=[0], buffer_positions=[], mut_positions=[],
        user_positions=[1], symint_positions=[], symint_values={},
        user_input_info=[{"name": "x", "position": 1, "shape": [1], "dtype": "torch.float32"}],
        layout_lines=[], opt_slots=[], opt_mutated_slots=[],
        num_steps=1, model_name="M", opt_name="O",
    )
    ast.parse(src)
    assert "_load('model\"v1_aten.py')" in src or '_load("model\\"v1_aten.py")' in src

    inner_src = _generate_inner_fn_script(
        model_aten_path=m_path,
        inner_fn_calls=[{
            "fn_file": "evil\nraise RuntimeError('pwned')_aten.py",
            "arg_roles": [],
            "num_mutations": 0,
            "mutated_arg_indices": [],
            "call_order": [],
            "symint_specs": [],
            "copy_back_groups": [],
        }],
        state_path=s_path,
        n_fw=2, num_mutations=0, num_real_outputs=1,
        param_positions=[0], buffer_positions=[], mut_positions=[],
        user_positions=[1], symint_positions=[], symint_values={},
        user_input_info=[{"name": "x", "position": 1, "shape": [1], "dtype": "torch.float32"}],
        layout_lines=[], group_params=[], step_state_indices=[],
        num_steps=1, model_name="M",
    )
    tree = ast.parse(inner_src)
    assert not any(isinstance(n, ast.Raise) for n in ast.walk(tree))


def test_standalone_layout_comments_escape_names_and_annotations(tmp_path):
    from torch_graph.standalone import _generate_monolithic_script, _layout_comment_lines

    evil = "w\nraise RuntimeError('pwned')"
    evil_cr = "b\rraise RuntimeError('pwned')"
    layout_lines = _layout_comment_lines(
        [evil, None, evil_cr],
        [{"position": 1, "name": evil, "annotation": evil}],
        {evil},
        {evil_cr},
        {},
    )
    src = _generate_monolithic_script(
        model_aten_path=tmp_path / "m_aten.py",
        opt_aten_path=None,
        state_path=tmp_path / "state.pt",
        n_fw=3, num_mutations=0, num_real_outputs=1,
        param_positions=[0], buffer_positions=[2], mut_positions=[],
        user_positions=[1], symint_positions=[], symint_values={},
        user_input_info=[{"name": "x", "position": 1, "shape": [1], "dtype": "torch.float32"}],
        layout_lines=layout_lines, opt_slots=[], opt_mutated_slots=[],
        num_steps=1, model_name="M", opt_name="O",
    )
    tree = ast.parse(src)
    assert not any(isinstance(n, ast.Raise) for n in ast.walk(tree))


def test_count_fx_outputs_counts_a_tuple_a_single_value_and_none():
    from torch.fx import symbolic_trace
    from torch_graph._utils import _count_fx_outputs

    def pair(x):
        return x, x + 1

    def single(x):
        return x + 1

    def nothing(x):
        return None

    assert _count_fx_outputs(symbolic_trace(pair)) == 2
    assert _count_fx_outputs(symbolic_trace(single)) == 1
    assert _count_fx_outputs(symbolic_trace(nothing)) == 0


@pytest.mark.parametrize("first", [
    "from torch_graph import ExplainResult, explain",
    "import torch_graph.explain",
])
def test_torch_graph_explain_stays_the_function(first):
    """Importing the torch_graph.explain submodule must not rebind torch_graph.explain to it (main
    bound the function, and explain(model, x) on the module raised TypeError)."""
    code = (
        f"{first}\n"
        "import sys, torch_graph\n"
        "fn = sys.modules['torch_graph.explain'].explain\n"
        "assert torch_graph.explain is fn, torch_graph.explain\n"
        "from torch_graph import explain as again\n"
        "assert again is fn, again\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:] + proc.stdout[-1000:]


def test_bare_import_exposes_mains_submodules_lazily():
    """`import torch_graph; torch_graph.export.export_aten_program(...)` worked on main. The bare
    import still loads no torch, and auto_install (which patches torch.compile) stays unloaded."""
    code = (
        "import sys, torch_graph\n"
        "assert 'torch' not in sys.modules, 'import torch_graph imported torch'\n"
        "assert {'export', 'custom_ops', 'capture'} <= set(dir(torch_graph)), dir(torch_graph)\n"
        "assert callable(torch_graph.export.export_aten_program)\n"
        "assert callable(torch_graph.custom_ops.track_custom_ops)\n"
        "assert 'torch_graph.auto_install' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:] + proc.stdout[-1000:]


def test_bare_import_installs_the_tracker_once_when_torch_loads():
    """Before torch loads, a bare import leaves one hook that installs the custom-op tracker right
    after torch's module executes, then does nothing; a blocked torch leaves the import working."""
    code = (
        "import importlib, sys\n"
        "sys.modules['torch'] = None\n"
        "import torch_graph\n"
        "del sys.modules['torch']\n"
        "importlib.reload(torch_graph)\n"
        "hooks = lambda: [f for f in sys.meta_path if getattr(f, 'torch_graph_tracker_hook', False)]\n"
        "waiting = lambda: [f for f in hooks() if not f.done]\n"
        "assert len(hooks()) == 1 and len(waiting()) == 1, sys.meta_path\n"
        "assert 'torch' not in sys.modules and 'torch_graph.custom_ops' not in sys.modules\n"
        "import torch\n"
        "assert 'torch_graph.custom_ops' in sys.modules\n"
        "assert waiting() == [], sys.meta_path\n"
        "assert torch.__spec__.loader is torch.__loader__\n"
        "assert not type(torch.__loader__).__module__.startswith('torch_graph')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:] + proc.stdout[-1000:]


def test_bare_import_installs_the_tracker_after_a_find_spec_probe():
    """transformers, diffusers and accelerate probe for torch with importlib.util.find_spec and drop
    the spec, so the hook must still be there for the real import."""
    code = (
        "import importlib.util, sys, torch_graph\n"
        "assert importlib.util.find_spec('torch') is not None\n"
        "assert 'torch' not in sys.modules\n"
        "import torch\n"
        "assert 'torch_graph.custom_ops' in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:] + proc.stdout[-1000:]


def test_the_tracker_hook_waits_through_a_failed_torch_import(tmp_path):
    """A torch import that fails (a missing CUDA library, say) and is retried still gets the tracker."""
    fake = tmp_path / "torch"
    fake.mkdir()
    (fake / "__init__.py").write_text(
        "import sys\n"
        "if not getattr(sys, '_tg_torch_ok', False):\n"
        "    raise ImportError('first try fails')\n"
    )
    code = (
        f"import sys; sys.path.insert(0, {str(tmp_path)!r})\n"
        "import torch_graph\n"
        "waiting = lambda: [f for f in sys.meta_path\n"
        "                   if getattr(f, 'torch_graph_tracker_hook', False) and not f.done]\n"
        "try:\n"
        "    import torch\n"
        "except ImportError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('the fake torch imported')\n"
        "assert len(waiting()) == 1, sys.meta_path\n"
        "sys._tg_torch_ok = True\n"
        "import torch\n"
        "assert waiting() == [], sys.meta_path\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:] + proc.stdout[-1000:]


def test_a_tracker_failure_never_fails_the_torch_import_under_w_error():
    """The tracker's failure is logged, because under -W error a warning would raise in import torch."""
    code = (
        "import sys, torch_graph\n"
        "sys.modules['torch_graph.custom_ops'] = None\n"
        "import torch\n"
        "assert sys.modules['torch_graph.custom_ops'] is None\n"
    )
    proc = subprocess.run([sys.executable, "-W", "error::UserWarning", "-c", code], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:] + proc.stdout[-1000:]
    assert "could not install its custom-op tracker" in proc.stderr
