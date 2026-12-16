"""The Linux launcher (local.py --cpu/--gpu): which settings reach the services, which CUDA
it finds, how it fits a shared GPU and what it says when an example or the scheduler fails."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import signal
import socket
import socketserver
import stat
import subprocess
import sys
import threading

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
    monkeypatch.delenv("KBOX_NCU_BIN", raising=False)
    env = dedicated.local_environment()
    assert env["PATH"].split(os.pathsep)[:2] == [str(home / "bin"), str(old / "bin")]
    assert env["KBOX_LOCAL_WORKER_RESERVE"] == "1" and "KBOX_SOMETHING_ELSE" not in env
    assert env["KBOX_NCU_BIN"] == str(home / "bin/ncu")
    assert env["KG_ORACLE_BUILD"] == dedicated.CUDA_BUILD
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
    assert roots(KG_CUDA_ROOTS=f"13.5=/old,13.5={home}", KG_ORACLE_BUILD="13.5.37") == [str(home), str(home)]
    # A 13.4 frontend does not move the 13.4 oracle of the pinned split.
    assert roots(KG_CUDA_ROOTS="13.4=/opt/frontend") == ["/usr/local/cuda-13.5", "/usr/local/cuda-13.4"]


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
    bin_dir = tmp_path / "bin"
    _tool(bin_dir, "ssh").write_text(FAKE_SSH.format(python=sys.executable))
    code = f"import dedicated; dedicated.forward('server', {ports!r})"
    return subprocess.Popen([sys.executable, "-c", code], cwd=ROOT / "scripts", text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", **env))


def test_the_ssh_relay_takes_many_connections_at_once(tmp_path):
    class Echo(socketserver.StreamRequestHandler):
        def handle(self):
            self.wfile.write(b"ok:" + self.rfile.readline())

    backend = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Echo)
    backend.daemon_threads = True
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    ports = _free_ports(2)
    proc = _forward(tmp_path, ports, FAKE_BACKEND=str(backend.server_address[1]))
    try:
        assert "Open the studio" in proc.stdout.readline()
        replies = []

        def ask(i):
            with socket.create_connection(("127.0.0.1", ports[i % 2]), timeout=30) as sock:
                sock.sendall(f"{i}\n".encode())
                replies.append(sock.makefile("rb").read())
        threads = [threading.Thread(target=ask, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert sorted(replies) == sorted(f"ok:{i}\n".encode() for i in range(16))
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
