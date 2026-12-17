"""The launcher (local.py): which mode a plain start picks, which settings reach the services,
which CUDA it finds, how a Mac reaches its compiler and KernelBox on Modal, how it fits a shared
GPU and what it says when an example or the scheduler fails."""
from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
import signal
import socket
import socketserver
import stat
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _script(name, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(f"launcher_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tool(folder, name):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _launcher(monkeypatch, *, mac):
    spec = importlib.util.spec_from_file_location("launcher_local", ROOT / "local.py")
    local = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(local)
    monkeypatch.setattr(local, "MAC", mac)
    return local


def _plain(local, **options):
    """The options of a plain uv run local.py, as argparse gives them."""
    return SimpleNamespace(**{**dict(cpu=False, gpu=False, modal=None, gpu_type=None, env=local.TOOLS_ENV,
                                     kbox_port=None, offline=False), **options})


class _Parser:
    def error(self, message):
        raise SystemExit(message)


def _dedicated(monkeypatch):
    """The module local.py imports as scripts.dedicated, so that patches reach it."""
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import dedicated
    return dedicated


@pytest.mark.parametrize("driver, landlock, mode, reason", [
    ({"sm_arch": "sm_120a", "device_name": "RTX PRO 6000"}, 8, "gpu", "this computer's GPU"),
    ({"error": "no CUDA driver"}, 8, "cpu", "no NVIDIA GPU answered"),
    ({"sm_arch": "sm_107a", "device_name": "Rubin"}, 8, "cpu", "Rubin (sm_107a) has no assembler tables"),
    ({"sm_arch": "sm_120a", "device_name": "RTX PRO 6000"}, 6, "cpu", "lacks Landlock ABI 8"),
])
def test_a_plain_start_on_linux_runs_kernels_only_where_gpu_would(tmp_path, monkeypatch, capsys, driver, landlock,
                                                                    mode, reason):
    local = _launcher(monkeypatch, mac=False)
    for tool in ("nvcc", "ptxas", "nvdisasm", "cuobjdump"):
        _tool(tmp_path, "bin/" + tool)
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))     # no other toolkit on this computer counts
    dedicated = _dedicated(monkeypatch)
    monkeypatch.setattr(local.platform, "system", lambda: "Linux")
    monkeypatch.setattr(local.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(local, "viewer_files", lambda: {"architectures": ["sm_89", "sm_120a"]})
    monkeypatch.setattr(dedicated, "local_environment", lambda: {})
    monkeypatch.setattr(dedicated, "query", lambda env, action: driver)
    monkeypatch.setattr(dedicated, "landlock_abi", lambda: landlock)
    args = _plain(local)
    local.choose(args, _Parser())
    assert (args.gpu, args.cpu) == (mode == "gpu", mode == "cpu")
    line = capsys.readouterr().out
    assert reason in line and f"as --{mode} does" in line and len(line.splitlines()) == 1
    # A mode named on the command line is kept as it is, and Modal settings belong to a Mac or --modal.
    named = _plain(local, cpu=True)
    local.choose(named, _Parser())
    assert named.cpu and not named.gpu and not capsys.readouterr().out
    for options, refusal in ((dict(gpu_type="L4"), "--gpu-type with --modal"), (dict(env="cx-lab"), "--env")):
        with pytest.raises(SystemExit, match=refusal):
            local.choose(_plain(local, **options), _Parser())
    # Without CUDA it names the missing tools before it names a mode.
    (tmp_path / "bin/ptxas").unlink()
    with pytest.raises(SystemExit, match="Missing ptxas"):
        local.choose(_plain(local), _Parser())
    assert not capsys.readouterr().out


def _record(root, env, *, mtime, cpu_only=False, mode=0o600, token="t", workspace="workspace"):
    path = root / workspace / env / "cudaexplorer.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"app": "cudaexplorer", "cpu_only": cpu_only, "kbox_url": "https://kbox.example.modal.run/mcp",
                                "kbox": {"agents": {"agent": {"token": token}}}}))
    path.chmod(mode)
    os.utime(path, (mtime, mtime))
    return path


def test_a_mac_runs_kernels_on_the_kernelbox_that_deploy_py_installed(tmp_path, monkeypatch, capsys):
    local = _launcher(monkeypatch, mac=True)
    worker_access = _script("worker_access", monkeypatch)
    root = tmp_path / "cudaexplorer"
    assert worker_access.find_kernelbox(root, "workspace") == (None, None)
    # Neither a record without GPU workers or a token, one others can read, nor a removed environment's counts.
    _record(root, "cx-cpu", mtime=9, cpu_only=True)
    _record(root, "cx-tokenless", mtime=9, token="")
    _record(root, "cx-shared", mtime=9, mode=0o644)
    _record(root, "cudaexplorer.removed-20261201T000000", mtime=9)
    assert worker_access.find_kernelbox(root, "workspace") == (None, None)
    newest = _record(root, "cx-lab", mtime=3)
    assert worker_access.find_kernelbox(root, "workspace") == (newest, None)
    _record(root, "cx-old", mtime=2)
    kbox = _record(root, "cudaexplorer-kbox", mtime=1)
    assert worker_access.find_kernelbox(root, "workspace") == (kbox, None)
    full = _record(root, "cudaexplorer", mtime=0)
    assert worker_access.find_kernelbox(root, "workspace") == (full, None)
    # GPU work only goes to the active profile's workspace, which also compiles: another one's record never counts,
    # nor does any when the active workspace cannot be told.
    other = _record(root, "cudaexplorer", mtime=0, workspace="team")
    assert worker_access.find_kernelbox(root, "workspace") == (full, None)
    assert worker_access.find_kernelbox(root, "team") == (other, None)
    assert worker_access.find_kernelbox(root, "lab") == (
        None, "records of other Modal workspaces (team, workspace) than the active one, lab")
    assert worker_access.find_kernelbox(root, None)[0] is None
    other.unlink()

    from scripts import modal_account
    monkeypatch.setattr(modal_account, "workspace_name", lambda: "workspace")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    args = _plain(local)
    local.choose(args, _Parser())
    assert args.modal == full and args.gpu_type == "L4" and not args.gpu
    line = capsys.readouterr().out
    assert local.TOOLS_ENV in line and str(full) in line and "--cpu" in line and len(line.splitlines()) == 1
    chosen = _plain(local, gpu_type="RTX-PRO-6000", env="cx-lab")
    local.choose(chosen, _Parser())
    assert chosen.gpu_type == "RTX-PRO-6000" and "cx-lab" in capsys.readouterr().out
    # --cpu compiles only, and without a record so does a plain start.
    only = _plain(local, cpu=True)
    local.choose(only, _Parser())
    assert only.modal is None and "--cpu" in capsys.readouterr().out
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "nothing"))
    alone = _plain(local)
    local.choose(alone, _Parser())
    assert alone.modal is None and "uv run deploy.py --kernelbox-only" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--gpu-type needs a KernelBox"):
        local.choose(_plain(local, gpu_type="L4"), _Parser())
    for refused in (dict(gpu=True), dict(kbox_port=8766, cpu=True), dict(offline=True)):
        with pytest.raises(SystemExit, match="a Mac has no NVIDIA GPU"):
            local.choose(_plain(local, **refused), _Parser())


def test_a_mac_start_names_its_tools_environment_and_kernelbox(tmp_path, monkeypatch, capsys):
    local = _launcher(monkeypatch, mac=True)
    dedicated = _dedicated(monkeypatch)
    monkeypatch.setattr(dedicated, "check_ports", lambda ports: None)
    monkeypatch.setattr(dedicated, "check_build_tools", lambda env: None)
    monkeypatch.setattr(local.shutil, "which", lambda name, path=None: "/fake/" + name)
    record = _record(tmp_path / "cudaexplorer", "cudaexplorer", mtime=1)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    from scripts import modal_account
    monkeypatch.setattr(modal_account, "workspace_name", lambda: "workspace")
    commands = []
    monkeypatch.setattr(local.os, "execv", lambda path, cmd: commands.append(cmd))
    args = _plain(local, port=8764, viewer_port=8765, data=None, demos=False, courses=False, prepare=False,
                  rebuild=False, verbose=False, no_browser=True)
    local.serve(args, _Parser())
    (cmd,) = commands
    serve = cmd.index(str(ROOT / "scripts/serve.py"))
    assert cmd[:2] == ["/fake/uv", "run"] and "--with" not in cmd
    assert cmd[cmd.index("--tools-env") + 1] == local.TOOLS_ENV
    assert cmd[cmd.index("--modal") + 1] == str(record) and cmd[cmd.index("--gpu-type") + 1] == "L4"
    assert cmd[cmd.index("--data") + 1] == str(ROOT / ".local") and "--no-browser" in cmd[serve:]


def test_the_shims_carry_their_modal_environment_and_packages(tmp_path, monkeypatch):
    # A compiler runs with a filtered environment (rsi_core.proc.tool_env), which has no PYTHONPATH.
    from kernelbox.remote_cuda import __main__ as tools, _daemon
    monkeypatch.setenv("MODAL_ENVIRONMENT", "cx-lab")
    tools.install_shims(str(tmp_path), "/usr/bin/python3", {"nvcc": "ab12"})
    shim = (tmp_path / "bin/nvcc").read_text()
    assert "MODAL_ENVIRONMENT=cx-lab " in shim and "KG_REMOTE_CUDA_EXPECT_SHA256=ab12 " in shim
    path = shim.split("PYTHONPATH=", 1)[1].split()[0].split(os.pathsep)
    assert {str(ROOT / "core"), str(ROOT / "studio/kernelbox/python"), str(ROOT / "studio/kerneltools/python")} == set(path)
    # A Unix socket's whole path must fit in about 100 bytes, so the relay's name is short.
    assert len(os.path.basename(_daemon.socket_path(str(tmp_path)))) == len("relay-01234567.sock")


def test_a_mac_start_takes_the_digests_of_the_compiler_tools_deployed_now(tmp_path, monkeypatch, capsys):
    """A saved deployment is asked for its digests on every start, so tools deployed again since under the same
    app give shims that name the new digests, and a fresh --version cache, rather than calls the container refuses."""
    modal = pytest.importorskip("modal")
    serve = _script("serve", monkeypatch)
    import modal_account
    from kernelbox.remote_cuda import __main__ as tools
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    monkeypatch.setattr(serve, "REMOTE_CUDA", tmp_path / ".local/cuda")
    (tmp_path / ".local/cuda/include").mkdir(parents=True)
    (tmp_path / ".local/cuda/include/cuda_runtime.h").write_text("")
    (tmp_path / ".local/cuda/version.json").write_text(
        json.dumps({"cuda": tools.TOOLKIT_VERSION, "cccl": tools.CCCL_VERSION}))
    old, new = ({t: c * 64 for t in serve.REMOTE_REQUIRED} for c in "ab")
    pinged = []
    monkeypatch.setattr(modal.Function, "from_name", lambda app, name, environment_name=None: (app, name))
    monkeypatch.setattr(modal_account, "call", lambda fn: pinged.append(fn) or {"sha256": new})
    plan = {"key": {"sources": "s"}, "saved": {"key": {"sources": "s"}, "sha256": old}}
    serve.remote_tools("cx-lab", plan, verbose=False)
    assert [name for _app, name in pinged] == ["ping"]
    assert f"KG_REMOTE_CUDA_EXPECT_SHA256={'b' * 64} " in (tmp_path / ".local/cuda/bin/nvcc").read_text()
    assert json.loads((tmp_path / ".local/remote-tools.json").read_text())["sha256"] == new
    assert "changed since the last start" in capsys.readouterr().out


def test_a_compile_sends_the_same_headers_whatever_the_order_of_its_arguments(tmp_path):
    """The source's own folder is scanned flat; an -I naming the same folder still sends its nested headers."""
    from kernelbox.remote_cuda import shim
    project = tmp_path / "project"
    (project / "detail").mkdir(parents=True)
    (project / "test.cu").write_text("#include <detail/types.cuh>\n")
    (project / "detail/types.cuh").write_text("struct T {};\n")
    sent = []
    for argv in (["test.cu", "-I."], ["-I.", "test.cu"]):
        req, _watch = shim.build_request("nvcc", argv, cwd=str(project), home=str(tmp_path / "cuda"), env={})
        sent.append(sorted(path for path, _data, _mode in req["files"]))
    assert sent[0] == sent[1] == [str(project / "detail/types.cuh"), str(project / "test.cu")]


def test_a_header_counts_once_against_the_upload_budget_whatever_the_order_of_the_arguments(tmp_path, monkeypatch):
    """`nvcc a.cu -I.` scans the folder flat and then recursively, and each header is charged once, as with
    `nvcc -I. a.cu`, so a folder within the budget fits in either order."""
    from kernelbox.remote_cuda import shim
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.cu").write_text("__global__ void k() {}\n")
    for n in range(6):
        (project / f"h{n}.cuh").write_text("// header\n")
    monkeypatch.setattr(shim, "MAX_HEADER_FILES", 8)          # 6 headers fit; charged twice, 12 would not
    for argv in (["-I.", "a.cu"], ["a.cu", "-I."]):
        req, _watch = shim.build_request("nvcc", argv, cwd=str(project), home=str(tmp_path / "cuda"), env={})
        assert len(req["files"]) == 7


def test_cuda_home_comes_before_path_and_kept_settings_pass(tmp_path, monkeypatch):
    dedicated = _script("dedicated", monkeypatch)
    home, old = tmp_path / "cuda-13.5", tmp_path / "old"
    _tool(home, "bin/nvcc")
    _tool(home, "bin/ncu")
    _tool(old, "bin/nvcc")
    monkeypatch.setenv("PATH", str(old / "bin"))
    monkeypatch.setenv("CUDA_HOME", str(home))
    monkeypatch.setenv("KBOX_LOCAL_WORKER_RESERVE", "1")
    monkeypatch.setenv("KBOX_SOMETHING_ELSE", "x")
    monkeypatch.setenv("KSCOPE_NVRTC_PREVIEW", "on")
    monkeypatch.setenv("KSCOPE_SOMETHING_ELSE", "x")
    monkeypatch.delenv("KBOX_NCU_BIN", raising=False)
    env = dedicated.local_environment()
    assert env["PATH"].split(os.pathsep)[:2] == [str(home / "bin"), str(old / "bin")]
    assert env["KBOX_LOCAL_WORKER_RESERVE"] == "1" and "KBOX_SOMETHING_ELSE" not in env
    # the NVRTC preview's operator switch reaches the serve
    assert env["KSCOPE_NVRTC_PREVIEW"] == "on" and "KSCOPE_SOMETHING_ELSE" not in env
    assert env["KBOX_NCU_BIN"] == str(home / "bin/ncu")
    assert "KG_ORACLE_BUILD" not in env          # the tree's own oracle is the 13.5.37 nvdisasm
    # A CUDA_HOME without nvcc leaves PATH alone.
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "empty"))
    assert dedicated.cuda_path(os.environ) == str(old / "bin")


def test_cuda_home_follows_the_nvcc_on_path(tmp_path, monkeypatch):
    dedicated = _script("dedicated", monkeypatch)
    home = tmp_path / "toolkit"
    _tool(home, "bin/nvcc")
    (home / "include").mkdir()
    (home / "include/cuda.h").write_text("")
    monkeypatch.setenv("PATH", str(home / "bin"))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    assert dedicated.local_environment()["CUDA_HOME"] == str(home.resolve())
    # A CUDA_HOME without nvcc would give the worker build the wrong headers.
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "missing"))
    assert dedicated.local_environment()["CUDA_HOME"] == str(home.resolve())


def test_the_toolkit_found_here_is_the_release_root(tmp_path, monkeypatch):
    dedicated = _script("dedicated", monkeypatch)
    home = tmp_path / "cuda-13.5.37"
    _tool(home, "bin/nvcc").write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.5, V13.5.37'\n")
    monkeypatch.setenv("CUDA_HOME", str(home))
    monkeypatch.setenv("KG_CUDA_ROOTS", "13.4=/opt/cuda-13.4")
    monkeypatch.delenv("CUDA_BIN", raising=False)
    monkeypatch.delenv("KG_TOOLKIT_EPOCH", raising=False)
    env = dedicated.local_environment()
    assert env["KG_CUDA_ROOTS"] == f"13.4=/opt/cuda-13.4,13.5={home}"
    assert env["CUDA_BIN"] == str(home / "bin")      # the studio compiles with it, not /usr/local/cuda
    mine = tmp_path / "mine"
    _tool(mine, "bin/nvcc")
    monkeypatch.setenv("KG_CUDA_ROOTS", f"13.5={mine}")            # a person's own entry wins,
    monkeypatch.setenv("CUDA_BIN", "/usr/local/cuda-13.4/bin")     # and the studio compiles with it
    env = dedicated.local_environment()
    assert env["KG_CUDA_ROOTS"] == f"13.5={mine}" and env["CUDA_BIN"] == str(mine / "bin")
    monkeypatch.setenv("KG_TOOLKIT_EPOCH", "13.5")                # an epoch runs only its own root
    env = dedicated.local_environment()
    assert env["KG_CUDA_ROOTS"] == f"13.5={mine}" and env["CUDA_BIN"] == "/usr/local/cuda-13.4/bin"
    # With no 13.5 root at all, the studio takes the nvcc on PATH, as the checks do.
    monkeypatch.delenv("KG_TOOLKIT_EPOCH")
    monkeypatch.delenv("CUDA_BIN")
    monkeypatch.setenv("KG_CUDA_ROOTS", f"13.5={tmp_path / 'none'}")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "none"))
    monkeypatch.setenv("PATH", str(home / "bin"))
    assert dedicated.local_environment()["CUDA_BIN"] == str((home / "bin").resolve())

    def roots(**selected):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path), **selected)
        for name in ("KG_TOOLKIT_EPOCH", "KBOX_CUDA_TOOLKIT_VERSION", "KG_ORACLE_BUILD"):
            if name not in selected:
                env.pop(name, None)
        code = "from rsi_core import toolkit; print(toolkit.ROOT, toolkit.ORACLE_ROOT)"
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
        return out.stdout.split() or out.stderr
    # The compile and oracle roots follow it, so a /usr/local/cuda-13.5 of another build is not used.
    assert roots(KG_CUDA_ROOTS=f"13.5=/old,13.5={home}") == [str(home), str(home)]
    # A 13.4 frontend moves neither, nor the 13.4 oracle that KG_ORACLE_BUILD=13.4.92 selects.
    assert roots(KG_CUDA_ROOTS="13.4=/opt/frontend") == ["/usr/local/cuda-13.5", "/usr/local/cuda-13.5"]
    assert roots(KG_CUDA_ROOTS="13.4=/opt/frontend", KG_ORACLE_BUILD="13.4.92") == [
        "/usr/local/cuda-13.5", "/usr/local/cuda-13.4"]


def test_ncu_folders_sort_by_version(monkeypatch):
    dedicated = _script("dedicated", monkeypatch)
    found = ["/opt/nvidia/nsight-compute/2026.9.1/ncu", "/opt/nvidia/nsight-compute/2026.10.0/ncu"]
    assert dedicated.newest_first(found) == found[::-1]


def test_a_rootless_toolkit_lends_only_its_nvrtc(tmp_path, monkeypatch):
    dedicated = _script("dedicated", monkeypatch)
    import ctypes

    def missing(name, *args, **kwargs):
        raise OSError(name)
    monkeypatch.setattr(ctypes, "CDLL", missing)          # a system loader with no NVRTC
    monkeypatch.setattr(dedicated, "ROOT", tmp_path / "checkout")
    home = tmp_path / "cuda-13.5"
    for name in ("lib64/libnvrtc.so.13", "lib64/libnvrtc-builtins.so.13.5", "lib64/libcudart.so.13"):
        _tool(home, name)
    folder = Path(dedicated.nvrtc_folder(str(home)))
    assert sorted(p.name for p in folder.iterdir()) == ["libnvrtc-builtins.so.13.5", "libnvrtc.so.13"]
    assert dedicated.nvrtc_folder(str(tmp_path / "none")) is None


def test_toolkit_refusal_names_the_build_and_the_fix(monkeypatch):
    dedicated = _script("dedicated", monkeypatch)
    for problem in ("nvcc /usr/local/cuda-13.4/bin/nvcc prints build 13.4.92, not VERSION 13.5.37",
                    "nvcc: not found"):
        report = f"toolkit: epoch none (pinned split), root /home/me/cuda, nvcc ?\ntoolkit: MIXED: {problem}\n"
        text = dedicated.toolkit_advice(report, {"CUDA_HOME": "/home/me/cuda"})
        assert "CUDA 13.5.37" in text and "13.4" in text and "CUDA_HOME" in text
        assert text.endswith("docs/local.md#install-cuda-13537.") and "KG_CUDA_ROOTS" not in text
        # A KG_CUDA_ROOTS entry also chooses the toolkit, so the advice names it.
        assert "KG_CUDA_ROOTS" in dedicated.toolkit_advice(report, {"KG_CUDA_ROOTS": "13.5=/opt/x"})
    # A right toolkit with a stray setting is told to fix the setting, not to install CUDA.
    text = dedicated.toolkit_advice("toolkit: MIXED: NVCC_APPEND_FLAGS is set, and it changes every "
                                    "nvcc command line\n", {})
    assert "unsetting" in text and "13.5.37" not in text
    assert "13.5.37" not in dedicated.toolkit_advice("Traceback (most recent call last):\n", {})


def test_a_full_gpu_keeps_fewer_idle_workers(monkeypatch, capsys):
    dedicated = _script("dedicated", monkeypatch)
    env = {}
    dedicated.fit_workers(env, {"free_mib": 3000})
    assert env["KBOX_LOCAL_WORKER_RESERVE"] == "0" and "3000 MiB free" in capsys.readouterr().out
    env = {}
    dedicated.fit_workers(env, {"free_mib": 5500})
    assert env["KBOX_LOCAL_WORKER_RESERVE"] == "4"      # and 2 GiB stay free for the others
    for env, info in (({}, {"free_mib": 90000}), ({}, {"free_mib": None}),
                      ({"KBOX_LOCAL_WORKER_RESERVE": "6"}, {"free_mib": 100})):
        before = dict(env)
        dedicated.fit_workers(env, info)
        assert env == before


def test_no_nvml_gives_no_free_memory(monkeypatch):
    dedicated = _script("dedicated", monkeypatch)
    import ctypes

    def missing(name, *args, **kwargs):
        raise OSError(name)
    monkeypatch.setattr(ctypes, "CDLL", missing)
    assert dedicated.free_mib() is None


def test_an_installer_that_dies_stops_only_a_new_store(tmp_path, monkeypatch, capsys):
    serve = _script("serve", monkeypatch)
    monkeypatch.setattr(serve.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1))
    with pytest.raises(subprocess.CalledProcessError):      # no record: the next start could not tell
        serve.prepare_examples({}, tmp_path, tmp_path, False, "sm_120a")
    (tmp_path / ".starting_kernels.json").write_text("{}")
    assert serve.prepare_examples({}, tmp_path, tmp_path, False, "sm_120a") is False
    assert "builds them again on the next start" in capsys.readouterr().err


def test_prepare_with_courses_fails_when_the_courses_do(tmp_path, monkeypatch, capsys):
    """--prepare --courses is for automation, so a course installer that fails makes the whole run fail, where the
    studio itself would start without the courses."""
    serve = _script("serve", monkeypatch)
    monkeypatch.setattr(serve.platform, "system", lambda: "Linux")
    monkeypatch.setattr(serve.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(serve.os, "umask", lambda mask: 0o022)
    monkeypatch.setattr(serve.signal, "signal", lambda *a: None)
    for name in ("check_storage", "check_toolkit", "native", "prepare_cli"):
        monkeypatch.setattr(serve, name, lambda *a, **k: None)
    monkeypatch.setattr(serve, "runtime", lambda *a, **k: {})
    monkeypatch.setattr(serve, "prepare_examples", lambda *a: True)
    monkeypatch.setattr(serve.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 2))
    monkeypatch.setattr(sys, "argv", ["serve.py", "--port", "1", "--viewer-port", "2", "--data", str(tmp_path),
                                      "--prepare", "--courses"])
    with pytest.raises(SystemExit) as stop:
        serve.main()
    assert "not the courses" in str(stop.value.code)
    assert "course installer stopped with code 2" in capsys.readouterr().err


def _free_ports(n):
    socks = [socket.socket() for _ in range(n)]
    for sock in socks:
        sock.bind(("127.0.0.1", 0))
    ports = [sock.getsockname()[1] for sock in socks]
    for sock in socks:
        sock.close()
    return ports


# An ssh that runs here: the login prints a greeting and runs the port probe when $FAKE_PROBE is
# set, and each relay connects to $FAKE_BACKEND instead of the server's port.
FAKE_SSH = """#!{python}
import os, socket, sys, threading
args = sys.argv[1:]
if "-O" in args:
    sys.exit(0)
if "-T" not in args:
    print("Welcome to the server", end="", flush=True)  # a greeting without its newline
    if os.environ.get("FAKE_PROBE"):
        os.execvp("sh", ["sh", "-c", args[-1]])
    sys.exit(0)
sock = socket.create_connection(("127.0.0.1", int(os.environ["FAKE_BACKEND"])))
def up():
    while data := os.read(0, 65536):
        sock.sendall(data)
    sock.shutdown(socket.SHUT_WR)
threading.Thread(target=up, daemon=True).start()
while data := sock.recv(65536):
    os.write(1, data)
"""


def _forward(tmp_path, ports, **env):
    """The relay in a process of its own, with launch_key.wanted() False as on Linux, where the relay must still
    make and require its key (it reads no caller's account)."""
    bin_dir = tmp_path / "bin"
    _tool(bin_dir, "ssh").write_text(FAKE_SSH.format(python=sys.executable))
    code = (f"import sys; sys.path.insert(0, {str(ROOT / 'core')!r}); from rsi_core import launch_key; "
            f"launch_key.wanted = lambda: False; import dedicated; dedicated.forward('server', {ports!r})")
    return subprocess.Popen([sys.executable, "-c", code], cwd=ROOT / "scripts", text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", **env))


def _relay_key(proc) -> str:
    import re
    return re.search(r"\?launch_key=([\w-]+) and the ISA viewer", proc.stdout.readline()).group(1)


def test_the_ssh_relay_takes_many_connections_at_once(tmp_path):
    class Echo(socketserver.StreamRequestHandler):
        def handle(self):
            self.wfile.write(b"ok:" + self.rfile.readline())    # the request line

    class Backend(socketserver.ThreadingTCPServer):
        daemon_threads = True
        request_queue_size = 128        # with the default of 5, macOS resets some of the connections below

    backend = Backend(("127.0.0.1", 0), Echo)
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    ports = _free_ports(2)
    proc = _forward(tmp_path, ports, FAKE_BACKEND=str(backend.server_address[1]))
    try:
        key = _relay_key(proc)
        replies = []

        def ask(i):
            with socket.create_connection(("127.0.0.1", ports[i % 2]), timeout=30) as sock:
                sock.sendall(f"GET /{i} HTTP/1.1\r\nX-KScope-Launch-Key: {key}\r\n\r\n".encode())
                replies.append(sock.makefile("rb").read())
        threads = [threading.Thread(target=ask, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert sorted(replies) == sorted(f"ok:GET /{i} HTTP/1.1\r\n".encode() for i in range(16))
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(30)
        backend.shutdown()


def test_the_ssh_relay_admits_only_requests_that_carry_its_launch_key_on_any_platform(tmp_path):
    """The relay once listened on the client's loopback with no key and ran every connection as the owner on the
    server, so another account on the client reached the owner's Linux studio as the owner. A first fix made a
    key only on a Mac: on Linux (launch_key.wanted() False, as _forward sets) it still made none, and the relay
    reads no caller's account."""
    import re
    import urllib.error
    import urllib.request
    seen = []

    class Studio(socketserver.StreamRequestHandler):
        def handle(self):
            head = b"".join(iter(self.rfile.readline, b"\r\n"))
            seen.append(head.decode())
            self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")

    class Backend(socketserver.ThreadingTCPServer):
        daemon_threads = True

    backend = Backend(("127.0.0.1", 0), Studio)
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    ports = _free_ports(2)
    proc = _forward(tmp_path, ports, FAKE_BACKEND=str(backend.server_address[1]))
    no_redirect = urllib.request.build_opener(urllib.request.HTTPRedirectHandler())

    def get(port, path="/", headers=None):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
        try:
            with no_redirect.open(req, timeout=30) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()
    try:
        line = proc.stdout.readline()
        key = re.search(r"\?launch_key=([\w-]+) and the ISA viewer", line).group(1)
        assert f"{ports[1]}/?launch_key={key}" in line
        for port, server in zip(ports, ("IDE", "ISA viewer")):       # another account knows the ports, not the key
            status, _, body = get(port)
            assert status == 401 and json.loads(body)["code"] == "launch_key_needed" and server in body.decode()
        assert seen == []
        status, headers, body = get(ports[0], f"/?launch_key={key}&tab=sass")
        assert status == 200 and b'url=/?tab=sass"' in body and seen == []
        cookie = headers["Set-Cookie"].split(";")[0]
        assert "HttpOnly" in headers["Set-Cookie"] and "SameSite=Strict" in headers["Set-Cookie"]
        assert get(ports[0], "/?tab=sass", {"Cookie": cookie})[2] == b"ok"             # the browser, on to the page
        assert get(ports[1], "/", {"Cookie": cookie})[2] == b"ok"                      # the viewer shares the cookie
        assert get(ports[0], "/mcp", {"X-KScope-Launch-Key": key})[2] == b"ok"         # cx.py's header
        assert seen[0].startswith("GET /?tab=sass HTTP/1.1") and cookie in seen[0]     # the head reached it whole
        assert get(ports[0], "/", {"X-KScope-Launch-Key": "x" * len(key)})[0] == 401
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(30)
        backend.shutdown()



def _relay_with_backend(tmp_path):
    """A relay whose server end is a stand-in that records each request's head and answers it with "ok"."""
    seen = []

    class Studio(socketserver.StreamRequestHandler):
        def handle(self):
            while head := b"".join(iter(self.rfile.readline, b"\r\n")):
                seen.append(head.decode())
                self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                if b"connection: close" in head.lower():
                    return

    class Backend(socketserver.ThreadingTCPServer):
        daemon_threads = True

    backend = Backend(("127.0.0.1", 0), Studio)
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    ports = _free_ports(2)
    return _forward(tmp_path, ports, FAKE_BACKEND=str(backend.server_address[1])), ports, seen, backend


def _raw(port, data: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=30) as sock:
        sock.sendall(data)
        sock.shutdown(socket.SHUT_WR)
        return sock.makefile("rb").read()


def test_the_ssh_relay_lets_the_viewers_public_tables_through_one_request_at_a_time(tmp_path):
    """The IDE's ISA pane reads /api/archs, /api/atlas_index and /api/atlas_resolve
    from the viewer's port, where a browser sends no cookie, so the keyed relay answered them 401. The viewer
    answers them without its key; the relay now lets each through alone, ending its connection, so a keyless
    request carries no other request in behind it."""
    proc, ports, seen, backend = _relay_with_backend(tmp_path)
    try:
        _relay_key(proc)
        for path in ("/api/archs", "/api/atlas_index", "/api/atlas_resolve?arch=sm_100a&text=NOP&context=x"):
            reply = _raw(ports[1], f"GET {path} HTTP/1.1\r\nHost: x\r\nConnection: keep-alive\r\n\r\n".encode())
            assert reply.endswith(b"ok") and seen[-1].startswith(f"GET {path} HTTP/1.1")
            assert "Connection: close" in seen[-1] and "keep-alive" not in seen[-1]
        n = len(seen)
        reply = _raw(ports[1], b"GET /api/archs HTTP/1.1\r\n\r\nPOST /api/rewrite HTTP/1.1\r\nContent-Length: 0\r\n\r\n")
        assert reply.count(b"ok") == 1 and len(seen) == n + 1 and "rewrite" not in "".join(seen)
        assert b"401" in _raw(ports[0], b"GET /api/archs HTTP/1.1\r\n\r\n")             # the IDE's port: no
        assert b"401" in _raw(ports[1], b"GET /api/other HTTP/1.1\r\n\r\n")
        assert b"401" in _raw(ports[1], b"GET /api/archs HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello")
        assert len(seen) == n + 1
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(30)
        backend.shutdown()


def test_the_ssh_relay_never_forwards_the_key_in_a_request_line(tmp_path):
    """A request with the cookie and ?launch_key= took the cookie branch and went on
    with the key in its request line, which a viewer with access_log on prints."""
    proc, ports, seen, backend = _relay_with_backend(tmp_path)
    try:
        key = _relay_key(proc)
        from rsi_core import launch_key
        cookie = f"{launch_key.cookie_name(key)}={key}"
        reply = _raw(ports[1], f"GET /?launch_key={key} HTTP/1.1\r\nCookie: {cookie}\r\n\r\n".encode())
        assert b"200 OK" in reply and b'url=/"' in reply and seen == []
        assert key not in "".join(seen)
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(30)
        backend.shutdown()

def test_the_ssh_relay_names_ports_that_do_not_answer(tmp_path, monkeypatch):
    ports = _free_ports(2)
    proc = _forward(tmp_path, ports, FAKE_PROBE="1")  # the probe runs here, where nothing listens
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 1
    assert f"Nothing answers on ports {ports[0]} and {ports[1]} of server" in err and "--viewer-port" in err
    # A port taken here must be the server's number too, so the message says both ends.
    dedicated = _script("dedicated", monkeypatch)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        with pytest.raises(SystemExit, match="server must use the same --port"):
            dedicated.forward("server", [taken.getsockname()[1], ports[1]])


def test_a_clean_stop_is_not_reported_as_a_failure(monkeypatch):
    serve = _script("serve", monkeypatch)
    for code in (0, -signal.SIGINT, -signal.SIGTERM):
        assert "stopped" in serve.exit_message(code)
    assert "exited with code 1" in serve.exit_message(1)
    assert "memory limit" in serve.exit_message(-signal.SIGKILL)


class _Examples:
    """starting_kernels for one example that fails to build."""
    def __init__(self):
        self.record = None

    def read_record(self, data):
        return self.record

    def write_record(self, data, rec):
        self.record = rec

    def begin(self, data):
        self.record = {"started": [], "done": [], "failed": []}

    def default_kernel(self):
        return "demo_saxpy_fma"

    def install(self, data, work, arch, only=None):
        return {"installed": [], "kept": [], "unbuildable": [],
                "failed": {"demo_saxpy_fma": "TutorialError: refused"}}


def test_a_failed_example_does_not_stop_the_studio(tmp_path, monkeypatch, capsys):
    install_examples = _script("install_examples", monkeypatch)
    fake = _Examples()
    monkeypatch.setattr(install_examples, "starting_kernels", fake)
    assert install_examples.install(str(tmp_path), str(tmp_path), "sm_120a", False) is False
    assert not fake.record.get("finished")        # the next start builds it again
    err = capsys.readouterr().err
    assert "Could not build demo_saxpy_fma" in err and "next start" in err
    monkeypatch.setattr(install_examples, "_build_image", lambda *a: fake.install(*a[:3]))
    with pytest.raises(SystemExit):
        install_examples.install(str(tmp_path), str(tmp_path), "sm_120a", True, image_jobs=2)


class _Gallery(_Examples):
    """starting_kernels for a gallery whose second example fails once and then builds."""
    def __init__(self):
        super().__init__()
        self.built = []

    def begin(self, data):
        if self.record is None:
            super().begin(data)

    def install(self, data, work, arch, only=None):
        rec = self.record
        todo = [n for n in ("demo_saxpy_fma", "demo_rmsnorm", "demo_softmax") if n not in rec["done"]]
        self.built.append(todo)
        failed = {"demo_rmsnorm": "TutorialError: refused"} if len(self.built) == 1 else {}
        rec["done"] += [n for n in todo if n not in failed]
        rec["finished"] = True
        return {"installed": [n for n in todo if n not in failed], "kept": [], "unbuildable": [], "failed": failed}


def test_a_failed_gallery_example_is_built_again_on_the_next_start(tmp_path, monkeypatch):
    install_examples = _script("install_examples", monkeypatch)
    fake = _Gallery()
    monkeypatch.setattr(install_examples, "starting_kernels", fake)
    assert install_examples.install(str(tmp_path), str(tmp_path), "sm_120a", True) is True
    assert not fake.record["finished"]            # the studio starts, and the record stays open
    assert install_examples.install(str(tmp_path), str(tmp_path), "sm_120a", True) is True
    assert fake.built == [["demo_saxpy_fma", "demo_rmsnorm", "demo_softmax"], ["demo_rmsnorm"]]
    assert fake.record["finished"]
    assert install_examples.install(str(tmp_path), str(tmp_path), "sm_120a", True) is True
    assert len(fake.built) == 2                   # a finished gallery is not built again


def test_out_of_memory_says_so():
    pytest.importorskip("numpy")          # the quick suite has none; make extra-tests runs this
    from lineinfo_split import mcp_result
    for text in ("cuDevicePrimaryCtxRetain: CUDA error 2", "scratch alloc failed: CUDA_ERROR_OUT_OF_MEMORY"):
        assert "out of memory" in mcp_result._fault_or_load_hint(text.lower(), False)
    for text in ("cuda error 20", "memoryerror: out of memory"):
        assert "out of memory" not in mcp_result._fault_or_load_hint(text, False)


def test_an_internal_scheduler_error_asks_for_a_report():
    from lineinfo_split.serve import inline_sass_errors
    raised = {"stage": "sched", "error": "found no valid schedule (minimal-pin: fill_partial raised: "
                                         "AttributeError(\"'ExactFloors' object has no attribute 'refreshed'\"))"}
    message = inline_sass_errors.diagnostics(raised)[0]["message"]
    assert "Internal error" in message and "AttributeError" in message and "report" in message
    plain = {"stage": "sched", "error": "found no valid schedule (minimal-pin: dep 3->5 needs spacing >= 4)"}
    assert "Check the block" in inline_sass_errors.diagnostics(plain)[0]["message"]


def test_the_scheduler_reads_the_shipped_tables_by_default(monkeypatch):
    from rsi_core import paths
    monkeypatch.delenv("SASS_SCHED_DATA", raising=False)
    assert Path(paths.sched_data_dir()) == ROOT / "scheduler"
    monkeypatch.setenv("SASS_SCHED_DATA", "/elsewhere")
    assert paths.sched_data_dir() == "/elsewhere"


def test_the_ssh_relay_answers_a_keyed_head_itself_and_refuses_a_head_with_a_bare_lf(tmp_path):
    """A HEAD with the cookie and ?launch_key= went on whole, key in its
    request line; and a keyless GET whose head ended in a bare LF went on with a second request inside it, which a
    lenient server reads as two."""
    proc, ports, seen, backend = _relay_with_backend(tmp_path)
    try:
        key = _relay_key(proc)
        from rsi_core import launch_key
        cookie = f"{launch_key.cookie_name(key)}={key}"
        reply = _raw(ports[1], f"HEAD /?launch_key={key} HTTP/1.1\r\nCookie: {cookie}\r\n\r\n".encode())
        assert reply.startswith(b"HTTP/1.1 200 OK") and seen == [] and reply.endswith(b"\r\n\r\n")
        got = _raw(ports[1], f"GET /?launch_key={key} HTTP/1.1\r\n\r\n".encode())
        length = lambda r: re.search(rb"Content-Length: (\d+)", r).group(1)
        assert length(reply) == length(got) == str(len(got.split(b"\r\n\r\n", 1)[1])).encode()   # the GET's length
        smuggled = b"GET /api/archs HTTP/1.1\r\n\nPOST /api/rewrite HTTP/1.1\r\nContent-Length: 0\r\n\r\n"
        assert b"401" in _raw(ports[1], smuggled) and seen == []
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(30)
        backend.shutdown()
