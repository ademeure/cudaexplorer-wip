# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "blake3==1.0.10", "libclang==18.1.1", "mpmath==1.3.0",
#   "mcp==1.30.0", "numpy==2.5.3", "h5py==3.16.0", "hdf5plugin==7.1.0",
#   "pyelftools==0.33", "pyyaml==6.0.3", "psutil==7.2.2", "zstandard==0.25.0",
#   "cuda-bindings==13.4.2; sys_platform == 'linux'", "cuda-pathfinder==1.6.0", "packaging==26.3",
#   "typing-extensions==4.16.0", "modal==1.5.5; sys_platform == 'darwin'"
# ]
# ///
"""Build and run CUDA Explorer, optionally with a local or Modal GPU worker. On a Mac, NVIDIA's
command-line tools run in a small container in the person's own Modal environment."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import build_runtime as build
from dedicated import CUDA_BUILD, check_build_tools, check_ports, check_toolkit, local_environment
from rsi_core import launch_key
from rsi_core.io import atomic_write_json
from worker_access import CATALOG, available_gpus, scoped_client, select_gpu, session_folder, studio_session

ROOT = build.ROOT
HOST = "127.0.0.1"
LIBS = ROOT / "scripts/native_libs.py"
PYTHON = sys.executable
ARCH = "sm_120a"
INCOMPLETE = 3      # install_examples.INCOMPLETE: the studio can start without the examples
# A Mac's CUDA home: shims for NVIDIA's tools, which run on Modal, and the toolkit's headers.
# Keep the path short, because the shims' relay socket lives inside it.
REMOTE_CUDA = ROOT / ".local/cuda"
# What the tools' container is made of: the packages it mounts and the settings its image reads. A change
# to any of them deploys it again on the next start.
REMOTE_SOURCES = ("studio/kernelbox/python/kernelbox", "studio/kerneltools/python/kerneltools", "core/rsi_core")
REMOTE_SETTINGS = ("KG_ORACLE_BUILD", "KG_TOOLKIT_EPOCH", "KG_REMOTE_CUDA_APP", "KG_REMOTE_CUDA_SCALEDOWN_S")
# The tools whose digests the shims must pin.
REMOTE_REQUIRED = ("nvcc", "ptxas", "nvdisasm", "cuobjdump")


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
               # A personal loopback URL cannot serve a public link. Users
               # can still export the source or a bundle from the editor.
               KSCOPE_SHARE_DIR="off",
               SASS_SERVE_BIN=str(build.TOOLS / "sass"), CUDA_EDIT=str(build.TOOLS / "cuda-edit"),
               SASS_SCHED_DATA=str(ROOT / "scheduler"), KSCOPE_ISA_VIEWER_URL=f"http://{HOST}:{viewer}/")
    # The resident nvdisasm processes outlive the studio that started them. Let them leave ten minutes after their last
    # request rather than an hour.
    env.setdefault("NVFS_IDLE_EXIT_S", "600")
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
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        if (cpus or 0) < 8:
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


#: crates beside the native ones that no native output is built from (cargo-fuzz targets, outside each workspace),
#: whose corpus and lock file a fuzz run rewrites
FEED_NOTHING = ("cudaparsers/fuzz/", "sass-isa/regen-rs/fuzz/")


def library_changes(libraries, outputs, sources):
    """The library files ("libtiming.so") whose loader must prove them before a stamp that differs by ``outputs``
    and ``sources`` (paths from the repo) may be refreshed without a build, or None when a difference is not a
    library's own: a binary, the build scripts, a Cargo manifest, lock file or build script, or a library's
    dependency outside its crate. A library's own is its file and the .rs files under its crate's src/ (each crate's
    src/ in a cargo workspace), which its loader's source digest covers (scripts/native_libs.py)."""
    need = set()
    for path in outputs:
        lib = next((name for folder, name, _ in libraries if path == f"{folder}/target/release/{name}"), None)
        if lib is None:
            return None
        need.add(lib)
    for path in sources:
        if path.startswith(FEED_NOTHING):
            continue
        owners = [(folder, name) for folder, name, package in libraries
                  if path.endswith(".rs") and path.startswith(folder + "/")
                  and (path[len(folder) + 1:].startswith("src/") if package in ("", "-")   # --list's "-": none
                       else re.fullmatch(r"crates/[^/]+/src/.+", path[len(folder) + 1:]))]
        if not owners:
            return None
        need.add(max(owners, key=lambda o: len(o[0]))[1])
    return need


def prove_libraries(env, libraries):
    """local_build's ``prove``: True when every difference is a library's own (library_changes) and each of those
    libraries loads with its stamps (native_libs.py, the check every route runs after a build)."""
    def prove(outputs, sources):
        need = library_changes(libraries, outputs, sources)
        if need is None:
            return False
        if not need:
            return True
        names = sorted(name.rsplit(".", 1)[0] for name in need)
        done = subprocess.run([PYTHON, str(LIBS), "--only", ",".join(names)], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if done.returncode == 0:
            print("Rebuilt here and loading with their stamps: " + ", ".join(names) + ". No native build needed.",
                  flush=True)
        else:
            print("A library rebuilt here does not load with its stamps, so the native tools are built again:\n"
                  + done.stdout.strip(), flush=True)
        return done.returncode == 0
    return prove


def native(env, rebuild, verbose, *, offline=False):
    targets = run(env, PYTHON, LIBS, "--list", output=True).splitlines()
    libraries = [(folder, "lib" + name + build.LIBRARY, package)
                 for folder, name, package, _ in (row.split() for row in targets)]
    version = (ROOT / "DISTRIBUTION.json").read_bytes()
    # A Mac builds its own assembler, which cannot have the pinned Linux build's digest.
    tag = None if build.MACOS else json.loads(version)["assembler_sha256"]
    binaries = [build.TOOLS / "sass", build.TOOLS / "cuda-edit"]
    outputs = binaries + [ROOT / folder / "target/release" / name for folder, name, _ in libraries]
    folders = {"sass-isa/regen-rs", "cudaparsers", *(folder for folder, _, _ in libraries)}
    scripts = ("build_runtime.py", "native_libs.py", "build_assembler.sh", "regen_build_static.sh")
    outputs.append(build.TOOLS / "cuda-edit.LICENSE")
    with build.local_build("native", folders, scripts, outputs, tag, rebuild,
                           prove=prove_libraries(env, libraries)) as required:
        if required:
            if offline:
                raise SystemExit("The native tools need a build. Connect once and run "
                                 "uv run local.py --cpu --prepare or uv run local.py --gpu --prepare "
                                 "before using --offline.")
            check_build_tools(env)
            print("Building the native tools. This downloads Rust and can take several minutes.", flush=True)
            with ExitStack() as stack:
                tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="cudaexplorer-"))
                pool = stack.enter_context(ThreadPoolExecutor(3)) if parallel_build(env) else None
                build.native(Path(tmp), installed=False, verbose=verbose, pool=pool, studio=True)
        if not build.MACOS:
            # nvdisasm kept loaded between calls. Without it they only run slower.
            subprocess.run(["bash", ROOT / "core/native/nvdisasm_forkserver/build.sh"], env=env, check=False,
                           stdout=subprocess.DEVNULL)
        if tag and build.sha(binaries[0]) != tag:
            raise SystemExit("The assembler differs from this release's verified build. " + build.REPIN)
        run(env, PYTHON, LIBS)


def mac_tools(args):
    """Point this process and its services at NVIDIA's tools in the person's Modal environment,
    and build the native tools meanwhile. Only the first start waits for both."""
    import modal_account as account

    if os.environ.get("MODAL_TOKEN_ID") or os.environ.get("MODAL_TOKEN_SECRET"):
        # A compiler runs with a filtered environment (rsi_core.proc.tool_env), which keeps no token.
        raise SystemExit("The compiler's shims cannot read MODAL_TOKEN_ID or MODAL_TOKEN_SECRET. Unset them and "
                         "sign in with uv run deploy.py login, which keeps the token in ~/.modal.toml.")
    try:
        account.check_token()
    except account.Refused:
        account.sign_in()
    # Every Modal lookup of this process and of the shims, and the container's nvdisasm.
    os.environ["MODAL_ENVIRONMENT"] = args.tools_env
    plan = remote_plan(args.tools_env)
    before = dict(os.environ)       # the build's Rust and Cargo settings are not the services'
    with ThreadPoolExecutor(1) as pool:
        built = pool.submit(native, runtime(args.viewer_port, cpu_only=True), args.rebuild, args.verbose)
        try:
            home = remote_tools(args.tools_env, plan, args.verbose)
        except SystemExit as exc:
            print(f"{exc}\nStopping once the native build ends. Ctrl+C stops it now.", file=sys.stderr, flush=True)
            raise
        built.result()
    os.environ.clear()
    os.environ.update(before)
    bindir = os.path.join(home, "bin")
    os.environ.update(CUDA_HOME=home, CUDA_PATH=home, KG_REMOTE_CUDA_HOME=home, LINEINFO_SPLIT_CUDA_PATH=home,
                      NVDISASM=os.path.join(bindir, "nvdisasm"), CUOBJDUMP=os.path.join(bindir, "cuobjdump"),
                      PATH=bindir + os.pathsep + os.environ["PATH"])


def remote_plan(environment):
    """What this start must do on Modal before the native build begins, so that a missing account,
    a refused environment or a deleted app shows at once: {"key", "saved"}, with "saved" empty when
    the tools' container must be deployed. Other starts only look the app up here, which starts no
    container, and remote_tools then asks the container for its digests during the native build."""
    import modal
    import modal_account as account

    sys.path[:0] = [str(ROOT / name) for name in ("core", "studio/kernelbox/python", "studio/kerneltools/python")]
    from kernelbox import modal_shared
    from kernelbox.remote_cuda import APP_NAME

    if APP_NAME == modal_shared.APP_NAME:
        raise SystemExit(f"KG_REMOTE_CUDA_APP={APP_NAME} would replace KernelBox's router. Unset it.")
    # The container runs these packages as they were at its deploy, with this nvdisasm and base image.
    digest = hashlib.sha256(repr([os.environ.get(name) for name in REMOTE_SETTINGS]).encode())
    for name in REMOTE_SOURCES:
        for file in sorted((ROOT / name).rglob("*.py")):
            digest.update(str(file.relative_to(ROOT)).encode() + b"\0" + file.read_bytes() + b"\0")
    account_id = hashlib.sha256(str(modal.config.config.get("token_id")).encode()).hexdigest()[:16]
    key = {"sources": digest.hexdigest(), "environment": environment, "account": account_id}
    try:
        saved = json.loads((ROOT / ".local/remote-tools.json").read_bytes())
    except (OSError, ValueError):
        saved = {}
    try:
        if saved.get("key") == key:
            try:
                modal.Function.from_name(APP_NAME, "ping", environment_name=environment).hydrate()
                return {"key": key, "saved": saved}
            except modal.exception.NotFoundError:       # removed since the last start
                pass
        workspace = account.workspace_name()
        if (account.conf_dir(workspace, environment) / "installation.json").exists():
            raise SystemExit(f"Modal environment {environment} holds an installation of uv run deploy.py. "
                             "Choose another --env for the compiler tools.")
        print(f"Deploying NVIDIA's compiler tools to Modal workspace {workspace}, environment {environment}. "
              "The first time takes a few minutes, and later starts reuse them.", flush=True)
        if environment not in account.env_names():
            account.create_environment(environment)
    except account.Refused as exc:
        raise SystemExit(f"{exc}.") from None
    except modal.exception.Error as exc:
        raise SystemExit(f"Modal refused the compiler tools ({type(exc).__name__}: {exc}). Check your "
                         "connection and Modal account, then start again.") from None
    return {"key": key, "saved": {}}


def remote_tools(environment, plan, verbose):
    """The CUDA home of shims for NVIDIA's tools in the person's Modal environment, after deploying
    their container if remote_plan said so. One start of this checkout at a time sets them up."""
    import fcntl
    import modal
    import modal_account as account
    from kernelbox.remote_cuda import APP_NAME, __main__ as tools, app

    home = str(REMOTE_CUDA)
    REMOTE_CUDA.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (REMOTE_CUDA / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        saved = plan["saved"]
        if saved:
            # The app may have been deployed again since, from another checkout or by hand, with other tools.
            # The shims must name the digests the container has now, or the container refuses every call while
            # the cached --version banners, which the digests key, still pass check_remote_toolkit. The ping
            # runs beside the native build and warms the container for the first compile.
            try:
                ping = modal.Function.from_name(APP_NAME, "ping", environment_name=environment)
                shas = account.call(ping)["sha256"]
            except modal.exception.Error as exc:
                raise SystemExit(f"Modal refused the compiler tools ({type(exc).__name__}: {exc}). Check your "
                                 "connection and Modal account, then start again.") from None
            if shas != saved.get("sha256"):
                print("The compiler tools in your Modal environment changed since the last start; "
                      "using the new ones.", flush=True)
                saved = {"key": plan["key"], "sha256": shas}
                atomic_write_json(ROOT / ".local/remote-tools.json", saved, sort_keys=True, newline=True, mode=0o600)
        else:
            start = time.monotonic()
            try:
                with modal.enable_output() if verbose else nullcontext():
                    app.app.deploy(environment_name=environment)
                ping = modal.Function.from_name(APP_NAME, "ping", environment_name=environment)
                shas = account.call(ping)["sha256"]
            except modal.exception.Error as exc:
                raise SystemExit(f"Modal refused the compiler tools ({type(exc).__name__}: {exc}). Check your "
                                 "connection and Modal account, then start again. --verbose shows the "
                                 "container's build.") from None
            saved = {"key": plan["key"], "sha256": shas}
            atomic_write_json(ROOT / ".local/remote-tools.json", saved, sort_keys=True, newline=True, mode=0o600)
            print(f"The compiler tools are ready, after {time.monotonic() - start:.0f} s.", flush=True)
        shas = saved.get("sha256") or {}
        if not all(re.fullmatch(r"[0-9a-f]{64}", shas.get(tool) or "") for tool in REMOTE_REQUIRED):
            (ROOT / ".local/remote-tools.json").unlink(missing_ok=True)
            raise SystemExit("The compiler tools' container did not name the digests of "
                             + ", ".join(REMOTE_REQUIRED) + ". Start again, with --verbose to see its build.")
        tools.install_shims(home, PYTHON, shas)
        try:
            version = json.loads((REMOTE_CUDA / "version.json").read_bytes())
            headers = ((version["cuda"], version["cccl"]) == (tools.TOOLKIT_VERSION, tools.CCCL_VERSION)
                       and (REMOTE_CUDA / "include/cuda_runtime.h").is_file())
        except (OSError, ValueError, KeyError):
            headers = False
        if not headers:
            print(f"Downloading the CUDA {tools.TOOLKIT_VERSION} headers, once…", flush=True)
            # install_headers writes version.json last, so an interrupted download is tried again.
            (REMOTE_CUDA / "version.json").unlink(missing_ok=True)
            shutil.rmtree(REMOTE_CUDA / "include", ignore_errors=True)
            tools.install_headers(home)
    return home


def check_remote_toolkit(env):
    """The tools the services call on a Mac, by the build their banners name. nvcc runs its other
    tools (cicc, ptxas and the rest) in the container, whose CUDA 13.5.0 base holds the same build
    (kernelbox.modal_shared.CUDA_BASE). The shims keep each banner under the tool's digest, so only a start with new
    tools asks Modal."""
    for tool in REMOTE_REQUIRED:
        result = subprocess.run([REMOTE_CUDA / "bin" / tool, "--version"], env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        banner = result.stdout
        if result.returncode:
            raise SystemExit(f"{banner.strip()}\nCould not run {tool} in your Modal environment. Check your "
                             "connection, then start again.")
        if f"V{CUDA_BUILD}" not in banner:
            raise SystemExit(f"{banner.strip()}\nThe {tool} in your Modal environment is not CUDA {CUDA_BUILD}. "
                             "Delete .local/remote-tools.json to deploy the tools again, then start again.")


def open_browser(url):
    """Show the IDE when the person started it at this computer's own screen."""
    if not sys.stdout.isatty() or os.environ.get("SSH_CONNECTION"):
        return
    if sys.platform == "darwin":
        opener = shutil.which("open")
    elif os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        opener = shutil.which("xdg-open")
    else:
        return
    if opener:
        subprocess.Popen([opener, url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)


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


def prepare_courses(env, data, work, arch):
    """Add the lessons and case studies, built offline through a serve of their own. A course
    the store already holds is kept, so later starts skip it without starting that serve."""
    code = subprocess.run([PYTHON, "-m", "lineinfo_split.cli", "presets", "install", "--data", data,
                           "--workdir", work, "--arch", arch], cwd=ROOT, env=env).returncode
    if code:
        print(f"The course installer stopped with code {code}. See {work / 'course_install.log'}. "
              "CUDA Explorer starts without the courses and installs them again on the next start "
              "with --courses.", file=sys.stderr, flush=True)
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


def wait_ready(children, ports, key=None):
    """Print links only when both home pages have answered, asked with the launch key when there is one."""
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
                connection.request("GET", "/", headers={launch_key.HEADER: key} if key else {})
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
    parser.add_argument("--courses", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--offline", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--modal", type=Path)
    mode.add_argument("--gpu", action="store_true")
    parser.add_argument("--kbox-port", type=int)
    parser.add_argument("--gpu-type")
    parser.add_argument("--tools-env", help="the Modal environment of NVIDIA's tools on a Mac")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if bool(args.modal) != bool(args.gpu_type):
        parser.error("use --modal FILE and --gpu-type GPU together")
    if args.offline and (args.modal or args.prepare or args.rebuild):
        parser.error("--offline cannot use --modal, --prepare or --rebuild")
    if args.modal and args.kbox_port is not None:
        parser.error("--kbox-port cannot use --modal")
    if args.gpu and args.kbox_port is None:
        args.kbox_port = 8766
    if (platform.system(), platform.machine()) == ("Darwin", "arm64"):
        if not args.tools_env or args.gpu or args.offline or args.kbox_port is not None:
            parser.error("on a Mac, the IDE compiles on Modal and takes no --gpu, --offline or --kbox-port")
    elif (platform.system(), platform.machine()) != ("Linux", "x86_64") or args.tools_env:
        raise SystemExit("The IDE runs on x86-64 Linux or an Apple silicon Mac. Elsewhere, use uv run deploy.py.")
    if not args.prepare:
        check_ports([args.port, args.viewer_port] + ([args.kbox_port] if args.kbox_port is not None else []))
    os.umask(0o077)
    signal.signal(signal.SIGTERM, interrupted)
    check_storage()
    if args.tools_env:
        mac_tools(args)
    env = runtime(args.viewer_port, cpu_only=not (args.modal or args.gpu), verbose=args.verbose)
    if args.tools_env:
        check_remote_toolkit(env)
    else:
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
        if not args.tools_env:
            native(env, args.rebuild, args.verbose, offline=args.offline)
        examples = prepare_examples(env, data, work, args.demos, arch)
        courses = prepare_courses(env, data, work, arch) if args.courses else True
        if args.prepare:
            prepare_cli(env)
            if not examples:
                raise SystemExit(f"Tools ready for {arch}, but not the examples. No services started.")
            if not courses:
                raise SystemExit(f"Tools and examples ready for {arch}, but not the courses. No services started.")
            print(f"Tools and examples ready for {arch}. No services started.", flush=True)
            return
        children = []
        record = None
        folder = session_folder(args.port, args.data, stack)
        # Where the studio cannot tell which account a loopback caller runs as (a Mac), every request to it and to
        # the viewer must carry a key made for this start (rsi_core.launch_key), which goes away with the folder.
        key = launch_key.make(folder / "launch-key") if launch_key.wanted() else None
        keyed = {launch_key.ENV: str(folder / "launch-key")} if key else {}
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
            proc = subprocess.Popen([PYTHON, *cmd, "--host", HOST], cwd=ROOT, env=child_env | keyed)
            stack.callback(stop, proc)
            children.append(proc)
        if args.kbox_port is not None and not args.gpu:
            # The CPU studio has no worker connection. Start its independent
            # services together, then confirm GPU access is off before advertising them.
            dedicated.wait_worker(worker, args.kbox_port, client_env, info)
        wait_ready(children, (args.port, args.viewer_port), key)
        ide, viewer = f"http://{HOST}:{args.port}/", f"http://{HOST}:{args.viewer_port}/"
        if key:
            ide, viewer = launch_key.keyed_url(ide, key), launch_key.keyed_url(viewer, key)
        print(f"Open CUDA Explorer at {ide} and the ISA Viewer at {viewer}. Ctrl+C stops all services.", flush=True)
        if key:
            print("Each start makes a new key, which keeps other accounts on this computer out. The browser keeps it "
                  "until it closes.", flush=True)
        if not args.no_browser:
            open_browser(str(launch_key.opener_page(folder / "open.html", ide)) if key else ide)
        provider = "modal" if args.modal else "local" if args.gpu else None
        record = studio_session(args.port, folder, worker=record, provider=provider, launch_key=key)
        prefix = "uv run --offline" if args.offline else "uv run"
        cli = f'{prefix} cx.py --config "$CX_CONFIG"'
        lines = [f"  CX_CONFIG={shlex.quote(str(record))}"]
        if provider:
            lines.append(f"  CX_GPU={shlex.quote(card if args.gpu else args.gpu_type)}")
        lines.extend((f"  {cli} status", f"  {cli} --studio tools"))
        if args.kbox_port is not None:
            lines.append(f"  {cli} --kbox tools")
        print("Run these commands from this checkout in another terminal on this computer. "
              "The private configuration is removed on exit and comes back at the same path "
              "when you start again with the same --port and --data.", *lines, sep="\n", flush=True)
        if args.tools_env:
            print(f"Builds run NVIDIA's tools in your Modal environment {args.tools_env}, which bills "
                  "their CPU time.", flush=True)
        if args.modal:
            print("GPU requests to this studio run on Modal and are billable.", flush=True)
        while True:
            # The browser's opener is a child too. Only a service's exit stops the others.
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
