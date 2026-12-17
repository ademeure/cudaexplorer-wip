"""torch_graph installs into a PyTorch user's own environment.

A first install once hit two faults:

1. `uv pip install -e torchgraph` failed: torch-graph required kernelbox,
   kernelbox requires rsi-core, and uv applies only the ROOT project's
   `[tool.uv.sources]` (a path dependency's own sources and its transitive
   monorepo requirements are looked up on PyPI, where rsi-core does not
   exist). Capture, export, install, the H5 dump and rendering kbox scripts
   never import kernelbox; only running those scripts (`kbox iterate`) and
   the CUDA reference registry (`torch_graph.cuda_ref_kernels`) do. So the base install now needs no
   other package of this repository, and the `kbox` extra lists every one its
   closure reaches, each with a path source.
2. `torch>=2.12,<2.13` silently replaced the user's torch 2.14.1+cpu with
   a CUDA build of 2.12.1. torch_graph has no CUDA or ABI tie to a torch version (it
   is pure Python over torch's public and private tracing APIs); 2.12 is the
   version CI runs. The requirement is a lower bound, and the docs say which
   versions were tested.

The base install is now the light reader alone (h5py, hdf5plugin, numpy), and
torch is the `torch` extra, so the studio images, which use only the reader,
never pull PyTorch in.

These tests read pyproject.toml. They encode the resolver rule measured with
uv 0.12; they do not resolve over the network.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = pytest.importorskip("tomli")

UNIT = Path(__file__).resolve().parents[2] / "torchgraph"
REPO = UNIT.parent
_SKIP_DIRS = {".git", ".venv", "legacy", "node_modules", "build", "target"}


def _load(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _monorepo_projects() -> dict[str, Path]:
    """Distribution name -> its directory, for every pyproject.toml in the
    checkout that declares a [project] (three levels deep is enough)."""
    out: dict[str, Path] = {}
    for top, dirs, files in os.walk(REPO):
        rel = Path(top).relative_to(REPO)
        dirs[:] = [d for d in dirs
                   if d not in _SKIP_DIRS and not d.startswith(".")
                   and len(rel.parts) < 3]
        if "pyproject.toml" in files:
            name = _load(Path(top) / "pyproject.toml").get(
                "project", {}).get("name")
            if name:
                out[_norm(name)] = Path(top)
    return out


def _norm(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def _reqs(project: dict, extra: str | None) -> list[Requirement]:
    proj = project["project"]
    raw = (proj.get("dependencies", []) if extra is None
           else proj.get("optional-dependencies", {}).get(extra, []))
    return [Requirement(r) for r in raw]


def _closure(names: set[str], projects: dict[str, Path]) -> set[str]:
    """Every monorepo distribution reachable from `names` through base
    dependencies (the ones a plain install of each pulls in)."""
    seen: set[str] = set()
    todo = [n for n in names if n in projects]
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        for r in _reqs(_load(projects[n] / "pyproject.toml"), None):
            m = _norm(r.name)
            if m in projects and m not in seen:
                todo.append(m)
    return seen


@pytest.fixture(scope="module")
def pyproject() -> dict:
    return _load(UNIT / "pyproject.toml")


@pytest.fixture(scope="module")
def projects() -> dict[str, Path]:
    found = _monorepo_projects()
    assert "torch-graph" in found and "rsi-core" in found, sorted(found)
    return found


def test_base_install_needs_no_monorepo_sibling(pyproject, projects):
    """`pip install -e torchgraph` resolves from PyPI alone."""
    sibling = sorted(_norm(r.name) for r in _reqs(pyproject, None)
                     if _norm(r.name) in projects)
    assert not sibling, (
        f"base dependencies name monorepo distributions {sibling}; a "
        "torch_graph-only install cannot find them on PyPI. Put them in an "
        "extra (kernelbox lives in [kbox]).")


def test_base_install_is_the_reader_without_torch(pyproject):
    """The studio images and numscope use only tg_opdump, the viewer assets and the reference-kernel
    alias, so the base install must not pull PyTorch in."""
    assert "torch" not in {_norm(r.name) for r in _reqs(pyproject, None)}
    assert {_norm(r.name) for r in _reqs(pyproject, "torch")} == {"torch"}


def test_torch_requirement_is_a_lower_bound(pyproject):
    """An upper bound makes the resolver replace the user's newer torch."""
    torch = [r for r in _reqs(pyproject, "torch") if _norm(r.name) == "torch"]
    assert len(torch) == 1, torch
    ops = {s.operator for s in torch[0].specifier}
    assert ops == {">="}, (
        f"torch requirement {torch[0]} must be a plain lower bound: an upper "
        "bound or pin silently downgrades a user's torch")


def test_every_extra_lists_its_monorepo_closure_with_path_sources(
        pyproject, projects):
    """uv honours only the root project's sources, so every monorepo
    distribution an extra reaches (kernelbox -> rsi-core) must be named in
    that extra and have a path source pointing at the right directory."""
    sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    sources = {_norm(k): v for k, v in sources.items()}
    extras = pyproject["project"].get("optional-dependencies", {})
    checked = 0
    me = _norm(pyproject["project"]["name"])
    for extra in extras:
        # a self-reference (all = torch-graph[kbox,...]) pulls in extras
        # that this loop checks on their own
        direct = {_norm(r.name) for r in _reqs(pyproject, extra)} - {me}
        mono = direct & set(projects)
        if not mono:
            continue
        need = _closure(mono, projects)
        missing = sorted(need - direct)
        assert not missing, (
            f"[{extra}] reaches {missing} through {sorted(mono)} but does not "
            "list it: uv looks it up on PyPI and fails ('rsi-core was not "
            "found in the package registry')")
        for name in sorted(need):
            src = sources.get(name)
            assert isinstance(src, dict) and "path" in src, (
                f"{name} has no [tool.uv.sources] path entry")
            target = (UNIT / src["path"]).resolve()
            assert target == projects[name].resolve(), (
                f"{name} source {src['path']} -> {target}, but the "
                f"distribution lives in {projects[name]}")
            checked += 1
    assert checked, "no extra names a monorepo distribution (expected [kbox])"


def test_kbox_extra_is_in_all(pyproject):
    """torchgraph[all] is the whole development install: the kernelbox
    hand-off (and the cuda_ref_kernels alias) must stay in it."""
    extras = pyproject["project"]["optional-dependencies"]
    assert "kernelbox" in {_norm(r.name) for r in
                           (Requirement(x) for x in extras["kbox"])}
    all_extras = set()
    for r in (Requirement(x) for x in extras["all"]):
        assert _norm(r.name) == "torch-graph", r
        all_extras |= r.extras
    assert "kbox" in all_extras, extras["all"]


def test_capture_export_install_without_kernelbox(tmp_path):
    """The base install's promise: capture, export, the H5 dump, rendering
    and install work with kernelbox unimportable (a meta-path blocker
    stands in for its absence)."""
    script = textwrap.dedent("""
        import importlib.abc, sys
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in ("kernelbox", "rsi_core"):
                    raise ModuleNotFoundError(f"blocked: {name}", name=name)
        sys.meta_path.insert(0, Block())
        import torch, torch.nn as nn
        from torch_graph.export import capture_aten_graphs, export_aten_program
        from torch_graph.op_dump import dump_grouped_tensors
        from torch_graph.auto_install import install_from_file
        from torch_graph.kbox_render import render
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))
        x = torch.randn(4, 8)
        _, cap = capture_aten_graphs(model, x, run_backward=True,
                                     loss_fn=lambda o: o.sum(),
                                     record_real_tensors=True)
        export_aten_program(cap, "m_aten.py", skip_weight_stubs=False)
        dump_grouped_tensors(cap, "m.h5", group_by=["line"], which="both",
                             include_params=True)
        assert render("m.h5", "unique", out="kb/", section="forward")
        ref = model(x).detach()
        install_from_file(model, "m_aten.py")
        out = model(x)
        assert torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()
        out.sum().backward()
        assert model[0].weight.grad is not None
        bad = sorted(m for m in sys.modules
                     if m.split(".")[0] in ("kernelbox", "rsi_core"))
        assert not bad, bad
        print("OK")
    """)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(UNIT)
    env["CUDA_VISIBLE_DEVICES"] = ""
    run = subprocess.run([sys.executable, "-c", script], cwd=tmp_path,
                         env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0 and run.stdout.strip().endswith("OK"), (
        run.stdout[-2000:] + run.stderr[-4000:])
