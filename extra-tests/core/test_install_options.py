"""Install options in deploy.py and studio/cloud/bootstrap.py: Nsight Compute is always on, so neither takes
--ncu or --no-ncu, and an installation that saved an "ncu" setting updates with profiling on."""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "studio/cloud"))
sys.path.append(str(ROOT))

import bootstrap  # noqa: E402

ARCHES = ["sm_90a", "sm_100a", "sm_120a"]


@pytest.fixture
def root_deploy(monkeypatch):
    """The root deploy.py, loaded with a stand-in for the modal package: its options need no Modal client."""
    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(is_local=lambda: False))
    spec = importlib.util.spec_from_file_location("root_deploy", ROOT / "deploy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("flag", ["--ncu", "--no-ncu"])
def test_deploy_py_has_no_ncu_option(root_deploy, monkeypatch, flag):
    monkeypatch.setattr(sys, "argv", ["deploy.py", flag])
    with pytest.raises(SystemExit) as exc:
        root_deploy.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("flag", ["--ncu", "--no-ncu"])
def test_installer_has_no_ncu_option(flag):
    with pytest.raises(SystemExit):
        bootstrap.parser().parse_args(["install", flag])


def test_deploy_py_passes_no_profiling_option(root_deploy):
    args = argparse.Namespace(cpu_only=False, gpu="L4", worker_snapshots=None, rotate_tokens=None)
    opts = root_deploy.install_options(args)
    assert not {"--ncu", "--no-ncu"} & set(opts)
    bootstrap.parser().parse_args(["install", *opts])


@pytest.mark.parametrize("saved", [True, False])
def test_a_saved_ncu_setting_updates_with_profiling_on(saved):
    kept = {"ncu": saved, "gpu": "L4", "package": "full", "arches": ARCHES}
    opts = bootstrap.options(argparse.Namespace(arches=None), kept, ARCHES)
    assert "ncu" not in opts and opts["gpu"] == "L4"
    env = bootstrap.worker_environment(opts, "0a1b2c3d4e", {})
    assert "KBOX_PROFILING_UNAVAILABLE" not in env and "KBOX_GPU_BASE" not in env


def test_installs_use_the_13_5_disassembler_without_selecting_it():
    """The tree's own oracle is nvdisasm 13.5.37, like its compilers, so an install deploys under no
    KG_ORACLE_BUILD of its own and its images carry none (kernelbox.modal_shared._oracle_env)."""
    assert "KG_ORACLE_BUILD" not in bootstrap.PY_ENV
    code = "from rsi_core import toolkit; print(toolkit.VERSION, toolkit.ORACLE_VERSION)"
    env = {k: v for k, v in bootstrap.os.environ.items() if k not in ("KG_ORACLE_BUILD", "KG_TOOLKIT_EPOCH")}
    out = subprocess.run([sys.executable, "-c", code], env={**env, "PYTHONPATH": str(ROOT / "core")},
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.split() == ["13.5.37", "13.5.37"], out.stderr


def test_the_ides_runs_reuse_gpu_workers_as_the_owners_agents_do():
    env = bootstrap.worker_environment({"sweep_schedule": False, "gpu": None, "package": "full"}, None, {})
    assert bootstrap.STUDIO_AGENT in env["KBOX_TRUSTED_POSTURE_AGENTS"].split(",")
    assert "KBOX_MCP_STUDIO_AGENTS" not in env          # KernelBox refuses to start with an agent on both lists
    assert bootstrap.STUDIO_POSTURE == {"KBOX_MCP_POSTURE": "trusted"}
