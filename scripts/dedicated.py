"""Launch one authenticated, loopback-only KernelBox on a personal CUDA server."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "studio/kernelbox"
HOST = "127.0.0.1"
# Measured GPU memory of a local server: the KernelBox process after its
# warmup, and each idle worker it keeps ready for the next run.
IDLE_MIB = 1100
WORKER_MIB = 550
# GPU memory left to the other users of a shared GPU when the launcher sizes the reserve.
SPARE_MIB = 2048


def check_ports(ports):
    if not all(0 < port < 65536 for port in ports) or len(set(ports)) != len(ports):
        raise SystemExit("Use different ports between 1 and 65535.")
    for port, flag in zip(ports, ("--port", "--viewer-port", "--kbox-port")):
        with socket.socket() as sock:
            # Allow an immediate restart with old connections in TIME_WAIT.
            # The server itself also uses SO_REUSEADDR. A listener still blocks us.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((HOST, port))
            except OSError as exc:
                raise SystemExit(f"Could not bind {HOST} port {port}. {exc}. "
                                 f"Choose a free port with {flag}.") from None


# The one CUDA build this release runs. All seven distributed sets of witnesses
# were verified with its disassembler, and the tool pins name its files.
CUDA_BUILD = "13.5.37"
# The server settings a person may change through the launcher (docs/local.md).
# Every other KBOX_, SASS_ and KSCOPE_ value belongs to another installation.
KEPT = ("VIEWER_MEMORY_MAX", "VIEWER_WARM_AT_BOOT", "KBOX_LOCAL_WORKER_RESERVE",
        "KBOX_LOCAL_WORKER_IDLE_S", "KBOX_LOCAL_PREWARM", "KBOX_MCP_PRIORITY_SCHED", "KBOX_NCU_BIN",
        "KBOX_VMM_INPUT_ARENA_MIN_MIB", "KBOX_VMM_OUTPUT_ARENA_MIN_MIB",
        "KBOX_VMM_SIDE_INPUT_ARENA_MIN_MIB", "KBOX_VMM_SIDE_OUTPUT_ARENA_MIN_MIB",
        # the operator's switch for the NVRTC preview, off unless it says on (lineinfo_split/nvrtc_path.py)
        "KSCOPE_NVRTC_PREVIEW")


def has_nvcc(home):
    return bool(home) and os.access(os.path.join(home, "bin", "nvcc"), os.X_OK)


def nvcc_release(home):
    """The ``X.Y`` release the nvcc in ``home`` prints, or None."""
    try:
        out = subprocess.run([os.path.join(home, "bin", "nvcc"), "--version"], capture_output=True,
                             text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"release (\d+\.\d+)", out)
    return found and found.group(1)


def roots(env):
    """KG_CUDA_ROOTS as {release: folder}, the last entry of a release winning, as in rsi_core.toolkit."""
    pairs = (entry.partition("=") for entry in env.get("KG_CUDA_ROOTS", "").split(","))
    return {release.strip(): path.strip() for release, sep, path in pairs
            if sep and os.path.isabs(path.strip())}


def cuda_path(environ):
    """PATH with $CUDA_HOME/bin first when it holds nvcc, so the toolkit a person names wins."""
    path = environ.get("PATH") or os.defpath
    if has_nvcc(environ.get("CUDA_HOME")):
        path = os.pathsep.join([os.path.join(environ["CUDA_HOME"], "bin"), path])
    return path


def nvrtc_folder(home):
    """A folder that lends the GPU worker the toolkit's NVRTC, which it links, when the system's
    loader knows none (a toolkit unpacked without root), or None. Only NVRTC, so PyTorch keeps
    its own CUDA runtime."""
    import ctypes

    try:
        ctypes.CDLL("libnvrtc.so.13")
        return None
    except OSError:
        pass
    import hashlib
    import tempfile

    libs = glob.glob(os.path.join(home or "", "lib64", "libnvrtc*.so.*"))
    if not libs:
        return None
    # One folder per toolkit, made whole or not at all, so a running server keeps its own.
    real = os.path.realpath(home)
    folder = ROOT / ".local/cuda-lib" / hashlib.sha256(real.encode()).hexdigest()[:12]
    if not folder.is_dir():
        folder.parent.mkdir(parents=True, exist_ok=True)
        staged = Path(tempfile.mkdtemp(dir=folder.parent))
        for lib in libs:
            (staged / os.path.basename(lib)).symlink_to(os.path.realpath(lib))
        try:
            staged.rename(folder)
        except OSError:                     # another start made it first
            shutil.rmtree(staged, ignore_errors=True)
    return str(folder)


def newest_first(paths):
    """Paths by the version numbers in them, newest first, so 2026.10 comes before 2026.9."""
    return sorted(paths, key=lambda p: [int(n) for n in re.findall(r"\d+", p)], reverse=True)


def find_ncu(env):
    """Nsight Compute from PATH, the CUDA install or NVIDIA's default folder, newest first."""
    found = shutil.which("ncu", path=env["PATH"])
    if found:
        return found
    roots = [os.path.join(env.get("CUDA_HOME") or "/usr/local/cuda", "bin", "ncu")]
    roots += newest_first(glob.glob("/opt/nvidia/nsight-compute/*/ncu"))
    roots += newest_first(glob.glob("/usr/local/cuda*/bin/ncu"))
    return next((p for p in roots if os.access(p, os.X_OK)), None)


def local_environment():
    """Resolve the driver and CUDA tools in the same environment on both sides of uv."""
    env = {k: v for k, v in os.environ.items()
           if k in KEPT or not k.startswith(("KBOX_", "SASS_", "KSCOPE_", "KG_STUDIO_", "SYNTH_", "VIEWER_"))}
    env["PATH"] = cuda_path(env)
    nvcc = shutil.which("nvcc", path=env["PATH"])
    if not has_nvcc(env.get("CUDA_HOME")) and nvcc:
        # The worker build reads headers from CUDA_HOME. Use the nvcc on PATH.
        home = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
        if os.path.isfile(os.path.join(home, "include", "cuda.h")):
            env["CUDA_HOME"] = home
    epoch = env.get("KG_TOOLKIT_EPOCH", "").strip()      # as rsi_core.toolkit reads it
    if not epoch:
        # The checks look for the release at /usr/local/cuda-X.Y unless KG_CUDA_ROOTS names its
        # folder, and that folder may hold another build. Name the toolkit found here.
        release = CUDA_BUILD.rsplit(".", 1)[0]
        home = os.path.realpath(env["CUDA_HOME"]) if has_nvcc(env.get("CUDA_HOME")) else None
        if (home and release not in roots(env) and "," not in home
                and nvcc_release(home) == release):
            env["KG_CUDA_ROOTS"] = ",".join(filter(None, [env.get("KG_CUDA_ROOTS"), f"{release}={home}"]))
        # The studio compiles with $CUDA_BIN, else /usr/local/cuda/bin, which may hold another
        # release, so point it at the toolkit the checks use.
        root = roots(env).get(release, f"/usr/local/cuda-{release}")
        if has_nvcc(root):
            env["CUDA_BIN"] = os.path.join(root, "bin")
        elif nvcc := shutil.which("nvcc", path=env["PATH"]):
            # Without that root, the checks take $CUDA_BIN and then the nvcc on PATH.
            env.setdefault("CUDA_BIN", os.path.dirname(os.path.realpath(nvcc)))
    if lend := nvrtc_folder(env.get("CUDA_HOME")):
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [lend, env.get("LD_LIBRARY_PATH")]))
    if not env.get("KBOX_NCU_BIN") and (ncu := find_ncu(env)):
        env["KBOX_NCU_BIN"] = ncu
    env.pop("KG_CPU_ONLY", None)
    # The viewer, studio and worker load many of the same modules. Keep
    # Python's normal import cache in the ignored local build directory.
    env.setdefault("PYTHONPYCACHEPREFIX", str(ROOT / ".local/pycache"))
    env["KBOX_MCP_OFFLINE"] = "1"
    return env


def check_toolkit(env, *, quiet=False):
    """Resolve the same toolkit before a large install and inside the final runtime."""
    result = subprocess.run([sys.executable, "-m", "rsi_core", "toolkit"], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE)
    report = result.stdout.decode(errors="replace")
    if report and (result.returncode or not quiet):
        print(report.rstrip(), file=sys.stderr if quiet else sys.stdout, flush=True)
    if result.returncode:
        raise SystemExit(toolkit_advice(report, env))


def toolkit_advice(report, env):
    """What to do when the toolkit check fails, from the problems its report lists."""
    problems = [line for line in report.splitlines() if line.startswith("toolkit: MIXED: ")]
    if any(" prints build " in line or line.endswith(": not found") for line in problems):
        advice = (f"CUDA Explorer needs CUDA {CUDA_BUILD}: nvcc, ptxas, cuobjdump and nvdisasm from "
                  "that one build. Its instruction tables and verified schedules were recorded with "
                  "it, so it refuses other releases, including 13.4 and later 13.5 updates such as "
                  f"13.5.79. Install {CUDA_BUILD} beside your toolkit, without root if you like, and "
                  "set CUDA_HOME to it. ")
        if env.get("KG_CUDA_ROOTS") and not env.get("KG_TOOLKIT_EPOCH"):
            advice += ("If you set KG_CUDA_ROOTS, its 13.5 entry must name that toolkit too, as the "
                       "root on the first line above shows. ")
        return advice + "See docs/local.md#install-cuda-13537."
    if problems:
        return ("Fix the problem each MIXED line above names, for example by unsetting the variable "
                "it names, then start again. See docs/local.md#troubleshooting.")
    return "The toolkit check failed. See the message above and docs/local.md#troubleshooting."


def check_build_tools(env):
    """Catch missing headers and unsupported host compilers before downloading a toolchain."""
    if sys.platform == "darwin":
        # Rust links with Apple's compiler. Without the command line tools, cc only offers to install them.
        if subprocess.run(["xcode-select", "-p"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            raise SystemExit("The native build needs Apple's command line tools. Run xcode-select --install, "
                             "then start again.")
        return
    missing = [c for c in ("bash", "curl", "tar", "xz", "cc", "readelf") if not shutil.which(c)]
    if missing:
        raise SystemExit("Install the missing Linux build tools first. Missing " +
                         ", ".join(missing) + ". See docs/local.md.")
    # Let nvcc select its own host compiler, including an explicit override.
    result = subprocess.run(["nvcc", "--preprocess", "--x", "cu", "-"], cwd=ROOT, env=env,
                            input="#include <cuda_runtime.h>\n", text=True, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    if result.returncode:
        raise SystemExit(result.stderr.rstrip() + "\nnvcc could not preprocess cuda_runtime.h. "
                         "Install the CUDA development headers and a supported C++ host compiler. "
                         "See docs/local.md, or run uv run local.py --viewer without CUDA.")


def query(env, action, *args):
    """Use the same Python and environment as the services. Bound a stalled driver probe."""
    try:
        result = subprocess.run([sys.executable, __file__, action, *args], cwd=ROOT, env=env,
                                stdout=subprocess.PIPE, check=True, timeout=45)
        return json.loads(result.stdout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
        raise SystemExit(f"The local GPU {action} check failed. Check the NVIDIA driver and "
                         "the messages above, or use --cpu.") from None


def device(env, manifest, *, report=True):
    info = query(env, "driver")
    if info.get("error"):
        raise SystemExit(f"Cannot use the local GPU. {info['error']}. Check nvidia-smi and "
                         "CUDA_VISIBLE_DEVICES, or use --cpu to compile without a GPU.")
    arch = info.get("sm_arch") or "unknown"
    if arch not in manifest["architectures"]:
        name = info.get("device_name") or "The local GPU"
        sys.path.insert(0, str(ROOT / "core"))
        from rsi_core.distribution import CUDA_ONLY_REASON, cuda_only
        if cuda_only(arch):         # any spelling: a driver can return sm_107 for the sm_107a target
            raise SystemExit(f"{name} ({arch}) cannot run experiments here. {CUDA_ONLY_REASON} "
                             "Use --cpu to compile for it, or choose another GPU with CUDA_VISIBLE_DEVICES.")
        raise SystemExit(f"{name} ({arch}) has no assembler tables in this release. "
                         "Choose a supported GPU with CUDA_VISIBLE_DEVICES or use --cpu.")
    if report:
        free = f" with {info['free_mib']} MiB free" if info.get("free_mib") is not None else ""
        print(f"Local GPU 0 is {info['device_name']} ({arch}){free}.", flush=True)
    return info


def landlock_abi():
    """Same VERSION query as the worker. The launcher checks x86-64 Linux first."""
    import ctypes

    # __NR_landlock_create_ruleset on Linux x86-64 and LANDLOCK_CREATE_RULESET_VERSION.
    # The version query reads a number and never creates or installs a ruleset.
    libc = ctypes.CDLL(None)
    libc.syscall.restype = ctypes.c_long
    return libc.syscall(ctypes.c_long(444), None, ctypes.c_size_t(0), ctypes.c_uint(1))


def check_host():
    """Catch unsupported hosts before we build or download the GPU dependencies."""
    abi = landlock_abi()
    if abi < 8:
        found = f"version {abi}" if abi >= 0 else "no accessible Landlock support"
        raise SystemExit(f"The GPU worker confines every kernel it runs with Landlock ABI 8 or newer, "
                         f"and this host reports {found}. If /sys/kernel/security/lsm does not list "
                         "landlock, add it to the kernel's lsm= boot parameter or update the kernel. "
                         "In a container, the host kernel needs it and the runtime must allow the "
                         "landlock system calls. Meanwhile, compile with --cpu or send GPU work to "
                         "Modal with --modal. See docs/local.md#landlock.")


def build(env, *, rebuild, verbose):
    """Build the shipped C worker and seed library using the system CUDA headers."""
    missing = [cmd for cmd in ("gcc", "make") if not shutil.which(cmd)]
    if missing:
        raise SystemExit("Install the build tools for KernelBox. Missing " + ", ".join(missing))
    cmd = ["make", "-j2", *(["-B"] if rebuild else []), "tools"]
    print("Checking the local KernelBox worker…", flush=True)
    proc = subprocess.run(cmd, env=env, cwd=WORKER, text=True,
                          stdout=None if verbose else subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode:
        if proc.stdout:
            print(proc.stdout, file=sys.stderr)
        raise SystemExit("Could not build KernelBox. Check CUDA_HOME, the CUDA headers "
                         "(including cudaProfiler.h from cuda-profiler-api-13-5), "
                         "libnvrtc and the host compiler. See docs/local.md.")


def select(info, catalog):
    """A Modal default can appear even when the local driver probe failed."""
    local = catalog.get("gpu_backend") == "local"
    gpu = catalog.get("omitted_gpu_type_runs_on")
    if info is None:
        if (local and catalog.get("local_probe_error") and gpu is None and catalog.get("gpus")
                and all(row.get("selectable") is False for row in catalog["gpus"])):
            return None
        raise SystemExit("KernelBox did not confirm that GPU access is disabled. Stopping.")
    if not local or catalog.get("local_probe_error") or not gpu:
        raise SystemExit("KernelBox could not confirm the local GPU. Check the NVIDIA driver "
                         "and CUDA_VISIBLE_DEVICES, or use --cpu.")
    name = catalog.get("default_gpu_type")
    for row in catalog.get("gpus", []):
        if name and row.get("gpu_type") == name and row.get("selectable") is True:
            board = (row.get("facts") or {}).get("device_name")
            if row.get("sm_arch") == info["sm_arch"] and (not board or board == info["device_name"]):
                return name
    raise SystemExit("KernelBox did not offer the device detected at startup. Check "
                     "CUDA_VISIBLE_DEVICES and restart the server.")


def launch(env, port, tokens, *, gpu, verbose=False):
    if not gpu:
        # A user can run this mode on a host with a GPU too. Hide every
        # device before the server loads CUDA and skip the worker warmup.
        env = dict(env, CUDA_VISIBLE_DEVICES="", KBOX_LOCAL_PREWARM="0")
    return subprocess.Popen([
        sys.executable, "-m", "kernelbox.mcp", "--gpu-backend", "local",
        "--transport", "streamable-http", "--host", HOST, "--port", str(port),
        "--gpu-concurrency", "1", "--tokens-file", str(tokens), "--storeless",
        # Each request of the studio is a log line. Keep the warnings unless asked.
        "--log-level", "INFO" if verbose else "WARNING",
    ], cwd=WORKER, env=env)


def wait_worker(proc, port, client_env, info):
    """Wait for a real MCP round trip before giving the studio a GPU target."""
    deadline = time.monotonic() + 120
    while proc.poll() is None:
        if time.monotonic() > deadline:
            raise SystemExit(f"No response from KernelBox on port {port} after two minutes.")
        try:
            with socket.create_connection((HOST, port), timeout=2):
                break
        except OSError:
            time.sleep(0.25)
    else:
        raise SystemExit(f"KernelBox exited with code {proc.returncode}. See the message above.")
    return select(info, query(client_env, "catalog", str(port)))


def forward(destination, ports):
    """Serve the Linux studio's ports on this computer. Each connection runs a relay as your own
    account on the server, so the studio's same-account check passes through any SSH server,
    including those that forward ports as another account (Tailscale SSH, for one). That would let
    every account on this computer in as you, Linux included, since the relay is no studio and reads
    no caller's account, so the relay makes a launch key for each start on every platform and lets a
    connection on only when its first request carries it, or is one of the viewer's keyless GETs of
    the public tables, which then goes on alone (core/rsi_core/launch_key.py's admit)."""
    import contextlib
    import shlex
    import signal
    import socketserver
    import tempfile

    sys.path.insert(0, str(ROOT / "core"))
    from rsi_core import launch_key

    try:
        check_ports(ports)
    except SystemExit as exc:
        raise SystemExit(f"{exc} The relay serves each port here under the server's number, because "
                         "the studio links to the viewer by its port, so the server must use the same "
                         "--port and --viewer-port.") from None
    for stop in (signal.SIGTERM, signal.SIGHUP):    # stop the shared login on every signal
        signal.signal(stop, signal.default_int_handler)
    folder = tempfile.mkdtemp(prefix="cx-ssh-", dir="/tmp" if os.path.isdir("/tmp") else None)
    # One login, which may ask for a password, carries every relay. It ends ten minutes after
    # the last connection even if this process is killed, and the next connection logs in again.
    ssh = ["ssh", "-o", f"ControlPath={folder}/c", "-o", "ControlMaster=auto", "-o", "ControlPersist=600"]
    try:
        # Log in once, and list the ports where nothing answers on the server.
        # A login message may come first, so the silent ports are the marked lines.
        probe = (f"echo; for p in {' '.join(map(str, ports))}; do "
                 f"(exec 3<>/dev/tcp/{HOST}/$p) 2>/dev/null || echo silent-port $p; done")
        result = subprocess.run([*ssh, destination, "bash -c " + shlex.quote(probe)],
                                stdout=subprocess.PIPE, text=True)
        if result.returncode:
            raise SystemExit(f"Could not connect to {destination} with ssh.")
        if dead := re.findall(r"^silent-port (\d+)$", result.stdout, re.M):
            raise SystemExit(f"Nothing answers on port{'s' * (len(dead) > 1)} {' and '.join(dead)} of "
                             f"{destination}. Start "
                             f"the studio there first, for example with uv run local.py --cpu --port "
                             f"{ports[0]} --viewer-port {ports[1]}, and leave it running.")

        key = launch_key.make(Path(folder) / "launch-key")
        names = dict(zip(ports, ("IDE", "ISA viewer")))
        keyless = {ports[0]: frozenset(), ports[1]: launch_key.VIEWER_KEYLESS_GETS}

        class Relay(socketserver.BaseRequestHandler):
            def handle(self):
                port = self.server.server_address[1]
                verdict, head = launch_key.admit(self.request, key, names[port], keyless[port])
                if verdict is None:
                    return
                # Copy both ways until the studio closes its side, or for 30 s more once the
                # browser closes its side. stdin moves to fd 4 first, because bash gives a
                # background job /dev/null as its stdin.
                script = (f"exec 3<>/dev/tcp/{HOST}/{port} 4<&0 || exit 1; cat <&3 & r=$!; "
                          "cat <&4 >&3 & w=$!; wait -n; kill -0 $r 2>/dev/null && "
                          "{ sleep 30 & s=$!; wait -n; kill $s; }; kill $r $w 2>/dev/null")
                with subprocess.Popen([*ssh, "-T", destination, "bash -c " + shlex.quote(script)],
                                      stdin=self.request if head is None else subprocess.PIPE,
                                      stdout=self.request) as proc:
                    if head is not None:            # one keyless request, and nothing more of this connection
                        proc.stdin.write(head)
                        proc.stdin.close()
                    proc.wait()
                if head is not None:
                    # read off what the client sent after it, so the close sends no reset that could take the
                    # answer with it
                    self.request.settimeout(2)
                    with contextlib.suppress(OSError):
                        self.request.shutdown(socket.SHUT_WR)
                        while self.request.recv(65536):
                            pass

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = daemon_threads = True
            request_queue_size = 128            # a page opens many connections at once

        servers = [Server((HOST, port), Relay) for port in ports]
        for server in servers[1:]:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        ide = launch_key.keyed_url(f"http://{HOST}:{ports[0]}/", key)
        viewer = launch_key.keyed_url(f"http://{HOST}:{ports[1]}/", key)
        print(f"Open the studio at {ide} and the ISA viewer at {viewer} on this computer. "
              "Ctrl+C stops forwarding.", flush=True)
        print("Each start makes a new key, which keeps other accounts on this computer out. The browser keeps "
              f"it until it closes; another program sends it in the {launch_key.HEADER} header, from "
              f"{Path(folder) / 'launch-key'}.", flush=True)
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        subprocess.run([*ssh, "-O", "exit", destination], stderr=subprocess.DEVNULL)
        shutil.rmtree(folder, ignore_errors=True)


def free_mib():
    """Free memory on GPU 0 in MiB, from NVML by the device's UUID, or None. Opens no CUDA context."""
    import ctypes

    try:
        cuda, nvml = ctypes.CDLL("libcuda.so.1"), ctypes.CDLL("libnvidia-ml.so.1")
        dev, raw = ctypes.c_int(0), ctypes.create_string_buffer(16)
        if cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(dev), 0) or cuda.cuDeviceGetUuid(raw, dev):
            return None
        h = raw.raw.hex()
        uuid = f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}".encode()
        handle, memory = ctypes.c_void_p(), (ctypes.c_ulonglong * 3)()   # total, free, used
        if (nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByUUID(uuid, ctypes.byref(handle))
                or nvml.nvmlDeviceGetMemoryInfo(handle, memory)):
            return None
        return memory[1] // 2**20
    except (OSError, AttributeError):
        return None


def fit_workers(env, info):
    """Keep fewer idle workers on a GPU that others already fill. A setting of the person's wins."""
    free = info.get("free_mib")
    if free is None or env.get("KBOX_LOCAL_WORKER_RESERVE") or free >= IDLE_MIB + 6 * WORKER_MIB + SPARE_MIB:
        return
    reserve = max(0, min(6, (free - IDLE_MIB - SPARE_MIB) // WORKER_MIB))
    env["KBOX_LOCAL_WORKER_RESERVE"] = str(reserve)
    print(f"GPU 0 has {free} MiB free. Keeping {reserve} idle worker(s) of about {WORKER_MIB} MiB "
          "instead of 6. See docs/local.md#share-a-gpu.", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["driver"]:
        from rsi_core.target_arch import local_device
        info = local_device()
        if "error" not in info:
            info["free_mib"] = free_mib()
        print(json.dumps(info))
    elif len(sys.argv) == 3 and sys.argv[1] == "catalog" and sys.argv[2].isdecimal():
        from rsi_core import mcp
        try:
            config = mcp.resolve_config()
            if config[0] != f"http://{HOST}:{sys.argv[2]}/mcp":
                raise SystemExit("The KernelBox client does not point at this server's local worker.")
            print(json.dumps(mcp.call("gpu_catalog", {}, config=config, timeout_s=30, keep_open=False)))
        except mcp.KboxMcpError as exc:
            raise SystemExit(f"KernelBox could not report its GPU. {exc}") from None
    else:
        raise SystemExit("Start the dedicated server with uv run local.py --gpu.")
