# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "blake3==1.0.10", "libclang==18.1.1", "mpmath==1.3.0",
#   "mcp==1.30.0", "numpy==2.5.3", "h5py==3.16.0", "hdf5plugin==7.1.0",
#   "pyelftools==0.33", "pyyaml==6.0.3", "psutil==7.2.2", "zstandard==0.25.0",
#   "cuda-bindings==13.4.2", "cuda-pathfinder==1.6.0", "packaging==26.3", "typing-extensions==4.16.0"
# ]
# ///
"""Build and run CUDA Explorer, optionally with a local or Modal GPU worker."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import platform
import shlex
import signal
import subprocess
import sys
import tempfile
import time

import build_runtime as build
from dedicated import check_build_tools, check_ports, check_toolkit, local_environment
from worker_access import CATALOG, available_gpus, scoped_client, select_gpu, session_folder, studio_session

ROOT = build.ROOT
HOST = "127.0.0.1"
LIBS = ROOT / "scripts/native_libs.py"
PYTHON = sys.executable
ARCH = "sm_120a"
INCOMPLETE = 3      # install_examples.INCOMPLETE: the studio can start without the examples


def paths():
    return os.pathsep.join(str(ROOT / name) for name in (
        "core", "studio/kernelbox/python", "studio/kerneltools/python", "studio/kernelscope/src",
        "studio/kernelscope/capture", "studio/cloud", "studio", "torchgraph",
    ))


def runtime(viewer, *, cpu_only, verbose=False):
    env = local_environment()
    if not verbose:
        # The page polls every second. Log only the requests that fail.
        env["KSCOPE_ACCESS_LOG"] = "errors"
    env.update(PYTHONPATH=paths(), PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1",
               KERNELSCOPE_NO_PREWARM="1", VIEWER_SIBLING_CTX_MAX="1",
               # A personal loopback URL cannot serve a public link. Users
               # can still export the source or a bundle from the editor.
               KSCOPE_SHARE_DIR="off",
               SASS_SERVE_BIN=str(build.TOOLS / "sass"), CUDA_EDIT=str(build.TOOLS / "cuda-edit"),
               SASS_SCHED_DATA=str(ROOT / "scheduler"), KSCOPE_ISA_VIEWER_URL=f"http://{HOST}:{viewer}/")
    # Open the catalogue before paying for any architecture's first visit.
    env.setdefault("VIEWER_WARM_AT_BOOT", "0")
    # KG_CPU_ONLY is a verifier input. Build and serve in the same mode.
    # Only the studio receives a worker connection.
    if cpu_only:
        env["KG_CPU_ONLY"] = "1"
    return env


def run(env, *cmd, output=False):
    return subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE if output else None,
                          check=True, text=True).stdout


def check_storage():
    """Check the features used by the project store before downloading build tools."""
    import sqlite3
    from contextlib import closing

    try:
        with closing(sqlite3.connect(":memory:")) as db:
            if db.execute("SELECT json_valid('[NaN]', 2)").fetchone() == (1,):
                return
    except sqlite3.Error:
        pass
    raise SystemExit(f"Python uses SQLite {sqlite3.sqlite_version}. Saving projects needs SQLite 3.45 "
                     "or newer with JSON5 support. Update uv and run uv run local.py --cpu --prepare "
                     "online, then retry your command.")


def parallel_build(env):
    """Each of the two independent builds normally runs four Cargo jobs."""
    # Leave the explicit Cargo budget to a single build. Do the same on
    # smaller hosts and in containers with a tight memory limit.
    if env.get("CARGO_BUILD_JOBS"):
        return False
    try:
        if len(os.sched_getaffinity(0)) < 8:
            return False
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        limit = Path("/sys/fs/cgroup/memory.max")
        if limit.is_file():
            value = limit.read_text().strip()
            if value != "max":
                memory = min(memory, int(value))
        return memory >= 8 * 1024**3
    except (AttributeError, OSError, ValueError):
        return False


def native(env, rebuild, verbose, *, offline=False):
    targets = run(env, PYTHON, LIBS, "--list", output=True).splitlines()
    libraries = [(folder, "lib" + name + ".so", package)
                 for folder, name, package, _ in (row.split() for row in targets)]
    version = (ROOT / "DISTRIBUTION.json").read_bytes()
    tag = json.loads(version)["assembler_sha256"]
    binaries = [build.TOOLS / "sass", build.TOOLS / "cuda-edit"]
    outputs = binaries + [ROOT / folder / "target/release" / name for folder, name, _ in libraries]
    folders = {"sass-isa/regen-rs", "cudaparsers", *(folder for folder, _, _ in libraries)}
    scripts = ("build_runtime.py", "native_libs.py", "build_assembler.sh", "regen_build_static.sh")
    outputs.append(build.TOOLS / "cuda-edit.LICENSE")
    with build.local_build("native", folders, scripts, outputs, tag, rebuild) as required:
        if required:
            if offline:
                raise SystemExit("The native tools need a build. Connect once and run "
                                 "uv run local.py --cpu --prepare or uv run local.py --gpu --prepare "
                                 "before using --offline.")
            check_build_tools(env)
            print("Building the Linux tools. This downloads Rust and Zig and can take several minutes.", flush=True)
            with ExitStack() as stack:
                tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="cudaexplorer-"))
                pool = stack.enter_context(ThreadPoolExecutor(3)) if parallel_build(env) else None
                build.native(Path(tmp), installed=False, verbose=verbose, pool=pool, studio=True)
        # nvdisasm kept loaded between calls. Without it they only run slower.
        subprocess.run(["bash", ROOT / "core/native/nvdisasm_forkserver/build.sh"], env=env, check=False,
                       stdout=subprocess.DEVNULL)
        if build.sha(binaries[0]) != tag:
            raise SystemExit("The assembler differs from this release's verified build. " + build.REPIN)
        run(env, PYTHON, LIBS)


def prepare_examples(env, data, work, all_demos, arch):
    """Whether the examples are ready. The studio starts without them, and the next start retries."""
    code = subprocess.run([PYTHON, "scripts/install_examples.py", data, work, arch,
                           "gallery" if all_demos else "starter"], cwd=ROOT, env=env).returncode
    if code not in (0, INCOMPLETE):
        # Without its record, the next start would take the new store for a person's own.
        if not (Path(data) / ".starting_kernels.json").is_file():
            raise subprocess.CalledProcessError(code, "install_examples.py")
        print(f"The example installer stopped with code {code}. See the message above. CUDA Explorer "
              "starts without the examples and builds them again on the next start.",
              file=sys.stderr, flush=True)
    return code == 0


def prepare_cli(env):
    # Resolve the client script's own dependencies without opening a connection
    # or looking for an existing deployment.
    print("Caching the command-line client for offline use…", flush=True)
    run(env, "uv", "run", ROOT / "cx.py", "--help", output=True)


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def exit_message(code, *, setup=False):
    subject = "A setup step" if setup else "A service"
    if code in (-signal.SIGKILL, 128 + signal.SIGKILL):
        return (f"{subject} stopped with code {code}. Check the memory limit on your "
                "machine or container. See docs/local.md#troubleshooting.")
    if not setup and code in (0, -signal.SIGINT, -signal.SIGTERM):
        return f"{subject} stopped (code {code}), so CUDA Explorer stopped the others."
    verb = "failed" if setup else "exited"
    return f"{subject} {verb} with code {code}. See the message above."


def wait_ready(children, ports):
    """Print links only when both home pages have answered."""
    waiting = set(ports)
    deadline = time.monotonic() + 300
    while waiting:
        for child in children:
            code = child.poll()
            if code is not None:
                raise SystemExit(exit_message(code))
        if time.monotonic() > deadline:
            raise SystemExit(f"No response from port {min(waiting)} after five minutes. See the messages above.")
        for port in sorted(waiting):
            # A cold studio builds the first HTML page on demand. Abandoning it
            # after a few seconds caused broken pipes and duplicate requests.
            connection = HTTPConnection(HOST, port, timeout=60)
            try:
                connection.request("GET", "/")
                response = connection.getresponse()
                if response.status == 200 and response.read():
                    waiting.remove(port)
            except (OSError, HTTPException):
                pass
            finally:
                connection.close()
        if waiting:
            time.sleep(0.25)


def interrupted(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--viewer-port", type=int, required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--demos", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--offline", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--modal", type=Path)
    mode.add_argument("--gpu", action="store_true")
    parser.add_argument("--kbox-port", type=int)
    parser.add_argument("--gpu-type")
    args = parser.parse_args()
    if bool(args.modal) != bool(args.gpu_type):
        parser.error("use --modal FILE and --gpu-type GPU together")
    if args.offline and (args.modal or args.prepare or args.rebuild):
        parser.error("--offline cannot use --modal, --prepare or --rebuild")
    if args.modal and args.kbox_port is not None:
        parser.error("--kbox-port cannot use --modal")
    if args.gpu and args.kbox_port is None:
        args.kbox_port = 8766
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit("For the full UI on this machine, use uv run deploy.py. For offline edits use uv run local.py.")
    if not args.prepare:
        check_ports([args.port, args.viewer_port] + ([args.kbox_port] if args.kbox_port is not None else []))
    os.umask(0o077)
    signal.signal(signal.SIGTERM, interrupted)
    check_storage()
    env = runtime(args.viewer_port, cpu_only=not (args.modal or args.gpu), verbose=args.verbose)
    check_toolkit(env)
    info = None
    if args.kbox_port is not None:
        import dedicated
        from worker_access import local_clients

    if args.gpu:
        info = dedicated.device(env, json.loads((ROOT / "DISTRIBUTION.json").read_bytes()))
        dedicated.fit_workers(env, info)
    data, work = args.data / "data", args.data / "work"
    for folder in (data, work):
        folder.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        studio_env = env.copy()
        mode = ["--cpu-only"]
        arch = info["sm_arch"] if args.gpu else ARCH
        if args.modal:
            cards = available_gpus(json.loads((ROOT / "DISTRIBUTION.json").read_bytes()),
                                   json.loads((ROOT / CATALOG).read_bytes()))
            args.gpu_type = select_gpu(cards, args.gpu_type)
            arch = cards[args.gpu_type]
            studio_env.update(scoped_client(args.modal.absolute(), stack))
            studio_env.pop("KBOX_MCP_OFFLINE")
            mode = ["--gpu-type", args.gpu_type, "--keep-warm-s", "0"]
        native(env, args.rebuild, args.verbose, offline=args.offline)
        examples = prepare_examples(env, data, work, args.demos, arch)
        if args.prepare:
            prepare_cli(env)
            if not examples:
                raise SystemExit(f"Tools ready for {arch}, but not the examples. No services started.")
            print(f"Tools and examples ready for {arch}. No services started.", flush=True)
            return
        children = []
        record = None
        folder = session_folder(args.port, args.data, stack)
        if args.kbox_port is not None:
            tokens, record, settings = local_clients(args.kbox_port, folder, gpu=args.gpu)
            worker = dedicated.launch(env, args.kbox_port, tokens, gpu=args.gpu, verbose=args.verbose)
            stack.callback(stop, worker)
            children.append(worker)
            client_env = runtime(args.viewer_port, cpu_only=False, verbose=args.verbose) | settings
            client_env.pop("KBOX_MCP_OFFLINE")
            if args.gpu:
                card = dedicated.wait_worker(worker, args.kbox_port, client_env, info)
                studio_env = client_env
                # A local worker bills nothing, so it needs no keep-warm window or cost line.
                mode = ["--gpu-type", card]
        commands = (
            ("sass-isa/viewer/serve.py", "--port", str(args.viewer_port), "--corpus-expected", "0"),
            ("-m", "lineinfo_split.cli", "serve", "--port", str(args.port), "--arch", arch,
             *mode, "--data", data, "--workdir", work),
        )
        print("Starting CUDA Explorer and its ISA Viewer…", flush=True)
        for cmd, child_env in zip(commands, (env, studio_env), strict=True):
            proc = subprocess.Popen([PYTHON, *cmd, "--host", HOST], cwd=ROOT, env=child_env)
            stack.callback(stop, proc)
            children.append(proc)
        if args.kbox_port is not None and not args.gpu:
            # The CPU studio has no worker connection. Start its independent
            # services together, then confirm GPU access is off before advertising them.
            dedicated.wait_worker(worker, args.kbox_port, client_env, info)
        wait_ready(children, (args.port, args.viewer_port))
        print(f"Open CUDA Explorer at http://{HOST}:{args.port}/ and the ISA Viewer at "
              f"http://{HOST}:{args.viewer_port}/. Ctrl+C stops all services.", flush=True)
        provider = "modal" if args.modal else "local" if args.gpu else None
        record = studio_session(args.port, folder, worker=record, provider=provider)
        prefix = "uv run --offline" if args.offline else "uv run"
        cli = f'{prefix} cx.py --config "$CX_CONFIG"'
        lines = [f"  CX_CONFIG={shlex.quote(str(record))}"]
        if provider:
            lines.append(f"  CX_GPU={shlex.quote(card if args.gpu else args.gpu_type)}")
        lines.extend((f"  {cli} status", f"  {cli} --studio tools"))
        if args.kbox_port is not None:
            lines.append(f"  {cli} --kbox tools")
        print("Run these commands from this checkout in another terminal on this server. "
              "The private configuration is removed on exit and comes back at the same path "
              "when you start again with the same --port and --data.", *lines, sep="\n", flush=True)
        if args.modal:
            print("GPU requests to this studio run on Modal and are billable.", flush=True)
        pid, status = os.wait()
        for child in children:
            if child.pid == pid:
                child.returncode = os.waitstatus_to_exitcode(status)
                raise SystemExit(exit_message(child.returncode))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exit_message(exc.returncode, setup=True)) from None
    except OSError as exc:
        raise SystemExit(f"Could not start CUDA Explorer. {exc}") from None
