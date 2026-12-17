# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Start CUDA Explorer's IDE and ISA Viewer on this computer, or just the viewer, or a small offline editor."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
# A Mac runs both servers itself and NVIDIA's command-line tools in a small container in this
# Modal environment, which the first start deploys (scripts/serve.py remote_tools).
MAC = (platform.system(), platform.machine()) == ("Darwin", "arm64")
TOOLS_ENV = "cudaexplorer-local"
DEFAULT_GPU = "L4"          # what uv run deploy.py installs

# The local worker imports torch to materialize plans and collect profiles. Pin
# its official CUDA wheel for this launcher's one Python ABI and platform.
# A second package index would also change how the studio resolves dependencies.
GPU_TORCH = (
    "torch @ https://download-r2.pytorch.org/whl/cu132/"
    "torch-2.12.1%2Bcu132-cp312-cp312-manylinux_2_28_x86_64.whl"
    "#sha256=b18be7b089e85324b18d26aba82d0e6de896d884568349e1d6832498fbdffdb3"
)

# Keep each kernel next to its plans, whose filenames often use the function name.
# Only these examples are readable. An unrelated file saved in demos stays local.
EXAMPLES = (
    ("Rounding in SAXPY", "starting/saxpy_fma", "saxpy_fma.cu", "saxpy.toml"),
    ("Manual scoreboards", "starting/scoreboards", "scoreboards.cu", "weighted_sum.toml"),
    ("Register allocation", "starting/registers", "registers.cu", "mix_pairs.toml"),
    ("Scheduling", "tutorial/scheduling", "scheduling.cu", "chain_clock.toml", "rnn_steps.toml"),
    ("Launch plans and timing", "tutorial/plans_timing", "plans_timing.cu", "rmsnorm.toml", "rmsnorm_vec4.toml"),
    ("Inline SASS", "tutorial/inline_sass_tour", "inline_sass_tour.cu", "sgemm_sass.toml"),
    ("Short examples", "inline_sass", *(stem + ext for stem in (
        "demo1_alias", "demo2_desc_auto", "demo3_vregs", "demo4_unroll",
        "demo5_multiblock", "demo6_kitchen_sink", "demo7_else", "demo8_branch",
        "demo9_release", "demo10_pred", "demo11_width", "demo12_desc_zero",
        "demo13_sched", "demo14_fast_div", "demo15_conservative", "demo16_trace",
        "demo17_trace_diff", "demo18_clk") for ext in (".cu", ".toml"))),
    ("Raw instruction words", "tutorial/raw_sass", "raw_sass.cu", "quantize_int8.toml"),
    ("SASS editing", "tutorial/sass_editing", "sass_editing.cu", "row_sum.toml"),
    ("Read a loop trace", "starting/loopy", "loopy.cu", "loopy.toml"),
    ("Compare CUDA and SASS traces", "tutorial/cuda_sass_trace", "cuda_sass_trace.cu", "xent_loss.toml"),
    ("Warp timeline", "tutorial/warp_timeline", "warp_timeline.cu", "decode_attention.toml",
     "decode_attention_2keys.toml"),
    ("Reference comparisons", "tutorial/ref_twins_diffs", "ref_twins_diffs.cu", "gelu_tanh.toml", "gelu_tanh_vec4.toml"),
    ("Source lines and instructions", "starting/complex_math", "complex_math.cu", "complex_math.toml"),
    ("Matrix multiplication", "starting/gemm", "gemm.cu", "sgemm_tiled.toml"),
    ("B200 decode in CUDA", "starting/llama1b_b200_ref", "llama1b_b200_ref.cu", "llama1b_b200_mk.toml"),
    ("B200 decode in SASS", "starting/llama1b_b200_sass", "llama1b_b200_sass.cu", "llama1b_b200_mk.toml"),
    ("Tensor cores", "tutorial/mma_tile", "mma_tile.cu", "mma_tile.toml"),
    ("Pipeline throughput", "tutorial/pipes", "pipes.cu", "exp2_mixed.toml", "exp2_mufu.toml", "exp2_poly.toml"),
    ("Shared memory banks", "tutorial/transpose_banks", "transpose_banks.cu", "transpose_conflicted.toml",
     "transpose_padded.toml"),
    ("TMA pipeline", "tutorial/tma_ring", "tma_ring.cu", "tma_ring.toml"),
    ("Row softmax", "tutorial/softmax_rows", "softmax_rows.cu", "softmax_rows.toml"),
    ("Find a bug", "tutorial/bug_hunt", "bug_hunt.cu", "flag_hang.toml", "histogram_crash.toml"),
    ("Debug a hang", "tutorial/crash_hang_debug", "crash_hang_debug.cu", "expert_counts.toml", "tensor_variance.toml"),
)


def require_files(*names):
    """Catch partial checkouts before resolving packages or announcing offline readiness."""
    for name in names:
        path = ROOT / name
        if not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise SystemExit(f"This checkout needs {path.relative_to(ROOT)}. "
                             "For a sparse clone, run git sparse-checkout disable while online. "
                             "Otherwise, use a complete clone. See docs/local.md.")


def viewer_files():
    require_files("DISTRIBUTION.json", "core/rsi_core/__init__.py", "scripts/dedicated.py",
                  "sass-isa/viewer/serve.py", "sass-isa/viewer/app/core.js",
                  "sass-isa/viewer/gallery/meta.json", "sass-isa/schemas/MANIFEST.json")
    manifest = json.loads((ROOT / "DISTRIBUTION.json").read_bytes())
    require_files(*(f"sass-isa/schemas/{arch}/schema.json" for arch in manifest["architectures"]))
    return manifest


def editor_name(directory, name):
    # The two B200 projects use the same launch plan filename. Keep each
    # download beside its source without overwriting the other project's plan.
    if name == "llama1b_b200_mk.toml":
        return Path(directory).name + "_mk.toml"
    return name


def files():
    editor = ROOT / "scripts/editor"
    scope = ROOT / "studio/kernelscope"
    base = scope / "webui/vendor/monaco"
    require_files(base / "MANIFEST.json")
    manifest = json.loads((base / "MANIFEST.json").read_bytes())
    result = {"/": editor / "index.html", "/editor.css": editor / "editor.css", "/editor.js": editor / "editor.js"}
    result.update({"/vendor/monaco/" + name: base / name for name in manifest["files"]})
    for name in ("vreg_names.js", "sasslang.js", "notices.txt"):
        result["/" + name] = scope / "webui" / name
    for _, directory, *names in EXAMPLES:
        for name in names:
            key = "/examples/" + editor_name(directory, name)
            if key in result:
                raise ValueError(f"Duplicate editor example {name}.")
            result[key] = scope / "demos" / directory / name
    require_files(*result.values())
    return result


class EditorServer(ThreadingHTTPServer):
    # A browser opens several connections at once. The default backlog of 5 resets some on macOS.
    request_queue_size = 128


class Editor(BaseHTTPRequestHandler):
    """Only fixed, read-only assets. All edits remain in the browser."""
    def do_GET(self):
        host = f"{HOST}:{self.server.server_port}"
        asked = (self.headers.get("Host") or "").lower()
        if asked != host:
            # Revisions live in browser storage for one exact address, so send
            # localhost to the address the launcher printed.
            if asked == f"localhost:{self.server.server_port}":
                path, query = urlsplit(self.path)[2:4]
                self.send_response(307)
                self.send_header("Location", f"http://{host}{path or '/'}" + (f"?{query}" if query else ""))
                self.send_header("Content-Length", "0")
                return self.end_headers()
            return self.send_error(403, f"Open http://{host}/ instead",
                                   "The editor answers only at the address its launcher printed")
        key = urlsplit(self.path).path
        if key == "/examples":
            groups = [(title, [editor_name(directory, name) for name in names])
                      for title, directory, *names in EXAMPLES]
            data, mime = json.dumps(groups).encode(), "application/json"
        elif path := self.server.assets.get(key):
            data = path.read_bytes()
            mime = mimetypes.guess_type(path.name)[0] or "text/plain"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data:; font-src 'self' data:; worker-src 'self' blob:; frame-ancestors 'none'; object-src 'none'")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def reference(args, parser):
    """Browse without CUDA. An explicit local Rust executable adds assembly and decode."""
    if args.data or args.demos or args.courses or args.rebuild or args.verbose:
        parser.error("--viewer needs no studio data, examples or native build settings")
    uv = shutil.which("uv")
    if not uv:
        parser.error("install uv to open the ISA Viewer. See docs/local.md.")
    if args.port is not None and args.viewer_port is not None:
        parser.error("use one port for --viewer")
    viewer_files()
    if args.sass:
        sass = args.sass.expanduser().resolve()
        hint = "Build with make sass-native and pass --sass sass-isa/regen-rs/target/release/sass. See docs/assembler.md."
        try:
            probe = subprocess.run([sass, "serve", "--help"], timeout=10, stdin=subprocess.DEVNULL, capture_output=True)
        except (OSError, subprocess.TimeoutExpired) as exc:
            parser.error(f"Could not run the --sass executable ({exc}). {hint}")
        if probe.returncode or b"--schema" not in probe.stdout:
            parser.error(f"--sass needs this project's Rust assembler. {hint}")
    port = args.port or args.viewer_port or 8765
    if not args.prepare:
        from scripts import dedicated
        dedicated.check_ports([port])
    # serve.py declares its Python and packages inline. uv caches that script
    # environment, so a prepared checkout starts with the network off.
    serve = str(ROOT / "sass-isa/viewer/serve.py")
    cmd = [uv, "sync" if args.prepare else "run", "--script", serve]
    if args.offline:
        cmd[2:2] = ["--offline", "--no-python-downloads"]
        print("Using cached viewer packages. If any are missing, run "
              "uv run local.py --viewer --prepare while online.", flush=True)
    keyed = None if args.prepare else viewer_key(port)
    if not args.prepare:
        cmd.extend(["--host", HOST, "--port", str(port), "--local", "--corpus", "auto", "--corpus-expected", "0"])
        cmd.extend(["--reference-sass", str(sass)] if args.sass else ["--reference-only"])
        if args.sass:
            print("Offline assembly and decoding use local instruction tables. NVIDIA validation is off.", flush=True)
        url = keyed[1] if keyed else f"http://{HOST}:{port}/"
        print(f"Open the ISA Viewer at {url} when it is ready. Ctrl+C stops it.", flush=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SASS_", "SYNTH_", "VIEWER_", "CORPUS_", "KSCOPE_", "KBOX_", "SRC_CORPUS_"))
           and k not in {"NV_SCHEMA", "VIRTUAL_ENV", "PYTHONPATH"}}
    env.setdefault("PYTHONPYCACHEPREFIX", str(ROOT / ".local/pycache"))
    env.update(PYTHONPATH=str(ROOT / "core"),
               SASS_SCHED_DATA=str(ROOT / "scheduler"), VIEWER_NATIVE_STORE="0",
               VIEWER_SIBLING_CTX_MAX="1", KBOX_MCP_OFFLINE="1", OPENBLAS_NUM_THREADS="1")
    if keyed:
        env[keyed[0]] = keyed[2]
    if args.prepare:
        if subprocess.call(cmd, env=env):
            raise SystemExit("Could not prepare the ISA Viewer. Connect to the internet and try again.")
        print("The offline ISA Viewer is ready. Start it with uv run local.py --viewer.", flush=True)
        return
    os.execve(uv, cmd, env)


def viewer_key(port):
    """On a computer where nothing tells which account a loopback caller runs as (a Mac), a new launch key for a
    viewer started alone (core/rsi_core/launch_key.py): (its setting's name, the address to open, the key's file).
    None elsewhere."""
    import sys
    sys.path.insert(0, str(ROOT / "core"))
    from rsi_core import launch_key
    if not launch_key.wanted():
        return None
    path = Path.home() / f".config/cudaexplorer/viewer-{port}/launch-key"
    key = launch_key.make(path)
    return launch_key.ENV, launch_key.keyed_url(f"http://{HOST}:{port}/", key), str(path)


def linux_gpu(dedicated, manifest):
    """Why this Linux computer's GPU cannot run kernels for the IDE, or None when it can, as --gpu checks."""
    env = dedicated.local_environment()
    env["PYTHONPATH"] = str(ROOT / "core")
    try:
        info = dedicated.query(env, "driver")
    except SystemExit:
        return "the NVIDIA driver did not answer"
    if info.get("error"):
        return "no NVIDIA GPU answered"
    if info.get("sm_arch") not in manifest["architectures"]:
        return f"{info.get('device_name') or 'the GPU'} ({info.get('sm_arch')}) has no assembler tables here"
    if dedicated.landlock_abi() < 8:
        return "the kernel lacks Landlock ABI 8, which sandboxes every kernel the GPU runs"
    return None


def choose(args, parser):
    """The mode for this computer when none is named, and the one line that says so."""
    from scripts import dedicated

    if MAC:
        if args.gpu or args.kbox_port or args.offline:
            parser.error("a Mac has no NVIDIA GPU and compiles on Modal, so it takes no --gpu, --kbox-port or "
                         "--offline. Plain uv run local.py runs kernels on your KernelBox on Modal")
        unclear = None
        if not (args.cpu or args.modal):
            from scripts import modal_account, worker_access
            try:
                workspace = modal_account.workspace_name()      # the active profile's, which compiles too
            except modal_account.Refused:
                workspace = None
            args.modal, unclear = worker_access.find_kernelbox(modal_account.config_root(), workspace)
            if args.modal:
                args.gpu_type = args.gpu_type or DEFAULT_GPU
            elif args.gpu_type:
                parser.error("--gpu-type needs a KernelBox on Modal. Run uv run deploy.py --kernelbox-only first")
        compiler = f"Compiling with NVIDIA's tools in your Modal environment {args.env}"
        if unclear:
            print(f"{compiler}, without running kernels, because ~/.config/cudaexplorer holds {unclear}. "
                  "Choose one with --modal FILE --gpu-type L4.", flush=True)
        elif args.modal:
            print(f"{compiler}, and running kernels on an {args.gpu_type} with the KernelBox in {args.modal}. "
                  "Use --cpu to compile only, or --gpu-type to choose another card.", flush=True)
        elif args.cpu:
            print(f"{compiler}, without running kernels, as --cpu asks.", flush=True)
        else:
            print(f"{compiler}, without running kernels. uv run deploy.py --kernelbox-only adds a KernelBox "
                  "for that, and uv run local.py --viewer starts just the ISA Viewer.", flush=True)
        return
    if args.env != TOOLS_ENV:
        parser.error("--env names the Modal environment of a Mac's compiler tools")
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit("The IDE runs on x86-64 Linux and Apple silicon Macs. Here, uv run local.py --viewer "
                         "starts the ISA Viewer, and uv run deploy.py runs everything on Modal.")
    # CUDA_HOME/bin comes before PATH when it holds nvcc, as in the services.
    path = dedicated.cuda_path(os.environ)
    missing = [cmd for cmd in ("nvcc", "ptxas", "nvdisasm", "cuobjdump") if not shutil.which(cmd, path=path)]
    if missing:
        raise SystemExit("Set CUDA_HOME to a CUDA 13.5.37 install or add its bin directory to PATH. Missing "
                         + ", ".join(missing)
                         + ". See docs/local.md for setup. Without CUDA, use uv run local.py --viewer for the "
                         "ISA Viewer and Corpus Search, or uv run deploy.py to run everything on Modal.")
    if args.cpu or args.gpu or args.modal:
        return
    if args.gpu_type:
        parser.error("use --gpu-type with --modal")
    why = linux_gpu(dedicated, viewer_files())
    args.gpu, args.cpu = why is None, why is not None
    if args.gpu:
        print("Running kernels on this computer's GPU, as --gpu does. Use --cpu to compile only, or --viewer "
              "for just the ISA Viewer.", flush=True)
    else:
        print(f"Compiling without a GPU, as --cpu does, because {why}. Use --gpu to see the full check, or "
              "--viewer for just the ISA Viewer.", flush=True)


def serve(args, parser):
    require_files("scripts/dedicated.py")
    choose(args, parser)
    ports = [args.port, args.viewer_port]
    if args.gpu or args.kbox_port:
        ports.append(args.kbox_port or 8766)
    if len(ports) != len(set(ports)):
        parser.error("choose different --port, --viewer-port and --kbox-port values")
    from scripts import dedicated
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("Install uv to run the IDE. See docs/local.md.")
    manifest = viewer_files()
    require_files("scripts/serve.py", "scripts/rsi_core/__init__.py",
                  "studio/kernelscope/src/lineinfo_split/cli.py", "sass-isa/regen-rs/Cargo.toml")
    # Compiling with an attached GPU and compiling with --cpu produce different
    # verification records. Give a local GPU its own project store by default.
    folder = (args.data or ROOT / (".local/gpu" if args.gpu else ".local")).expanduser().resolve()
    if folder.exists() and not folder.is_dir():
        raise SystemExit(f"--data needs a directory for projects and builds. {folder} is a file.")
    cmd = [uv, "run"]
    first_build = not (ROOT / ".local/native.json").is_file()
    if args.offline:
        if first_build:
            options = ["--gpu" if args.gpu else "--cpu"]
            if args.kbox_port:
                options.extend(["--kbox-port", str(args.kbox_port)])
            if args.data:
                options.extend(["--data", str(folder)])
            if args.demos:
                options.append("--demos")
            if args.courses:
                options.append("--courses")
            raise SystemExit(f"The Linux tools need a first build. Run uv run local.py {shlex.join(options)} --prepare "
                             "while online in this checkout, then repeat your offline command.")
        cmd.extend(["--offline", "--no-python-downloads"])
    # An OS Python with the right Python version can still link to an old
    # SQLite. Use the same managed runtime for builds and offline restarts.
    cmd.extend(["--managed-python", "--python", ">=3.12.13,<3.13"])
    if not args.prepare:
        dedicated.check_ports(ports)
    if MAC:
        if first_build or args.rebuild:
            dedicated.check_build_tools(os.environ)
    elif args.gpu or first_build or args.rebuild:
        # Catch unsupported hosts with the standard library before fetching
        # packages. The managed runtime checks again before accepting jobs.
        env = dedicated.local_environment()
        env["PYTHONPATH"] = str(ROOT / "core")
        if args.gpu:
            dedicated.device(env, manifest, report=False)
            dedicated.check_host()
        dedicated.check_toolkit(env, quiet=True)
        if first_build or args.rebuild:
            dedicated.check_build_tools(env)
    if args.gpu:
        # The worker is plain C. Catch missing headers and link libraries
        # before downloading the Python GPU stack.
        dedicated.build(env, rebuild=args.rebuild, verbose=args.verbose)
        if not args.offline:
            print("Checking GPU dependencies. The first PyTorch install can download several gigabytes.",
                  flush=True)
        cmd.extend(["--with", GPU_TORCH, "--with", "nvidia-ml-py==13.610.43"])
    cmd.extend([str(ROOT / "scripts/serve.py"), "--port", str(args.port),
                "--viewer-port", str(args.viewer_port), "--data", str(folder)])
    for name in ("gpu", "demos", "courses", "prepare", "offline", "rebuild", "verbose", "no_browser"):
        if getattr(args, name):
            cmd.append("--" + name.replace("_", "-"))
    if args.gpu or args.kbox_port:
        cmd.extend(["--kbox-port", str(ports[-1])])
    if args.modal:
        cmd.extend(["--modal", str(args.modal.expanduser().absolute()), "--gpu-type", args.gpu_type])
    if MAC:
        cmd.extend(["--tools-env", args.env])
    os.execv(uv, cmd)


def editor(port):
    """The small offline editor: fixed, read-only assets, with every edit kept in the browser."""
    try:
        with EditorServer((HOST, port), Editor) as server:
            server.assets = files()
            print(f"Open http://{HOST}:{server.server_port}/ to edit and compare files. Ctrl+C stops the editor.",
                  flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        other = port + 1 if port < 65535 else port - 1
        raise SystemExit(f"Could not start the editor on {HOST} port {port}. {exc}. Try --port {other}.")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Without a mode, the IDE runs kernels on this computer's GPU on Linux, compiles without one "
               "when there is none, and on a Mac compiles on Modal and runs kernels on your KernelBox there.")
    parser.add_argument("--port", type=int, help="IDE or editor port (8764), or standalone viewer port (8765)")
    parser.add_argument("--viewer-port", type=int, help="ISA Viewer port (8765)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--viewer", action="store_true",
                      help="just the ISA Viewer and Corpus Search, without CUDA or a native build")
    parser.add_argument("--sass", type=Path, metavar="PATH",
                        help="add offline SASS Static Check and Decode to --viewer using a local sass executable")
    mode.add_argument("--editor", action="store_true",
                      help="a small offline editor that compares CUDA and SASS files, without compiling")
    mode.add_argument("--cpu", action="store_true", help="compile without running kernels")
    mode.add_argument("--gpu", action="store_true", help="Linux: run kernels on the first visible GPU, with KernelBox")
    mode.add_argument("--modal", type=Path, metavar="FILE",
                      help="run kernels on the KernelBox of the private cudaexplorer.json that uv run deploy.py wrote")
    mode.add_argument("--ssh", metavar="DESTINATION",
                      help="open the IDE and viewer of a Linux server running local.py from this computer")
    parser.add_argument("--gpu-type", help=f"GPU type on Modal, such as L4 or RTX-PRO-6000 ({DEFAULT_GPU})")
    parser.add_argument("--env", default=TOOLS_ENV,
                        help=f"Mac: the Modal environment of NVIDIA's compiler tools ({TOOLS_ENV})")
    parser.add_argument("--kbox-port", type=int,
                        help="Linux: KernelBox's port with a GPU (8766), or start it for CPU tools without one")
    parser.add_argument("--data", type=Path, help="directory for projects and builds")
    parser.add_argument("--demos", action="store_true", help="build the full gallery of examples")
    parser.add_argument("--courses", action="store_true",
                        help="add the lessons and case studies projects once, before the studio starts")
    parser.add_argument("--prepare", action="store_true",
                        help="install tools and examples, then exit without starting servers")
    parser.add_argument("--offline", action="store_true",
                        help="Linux: use cached dependencies and refuse downloads after --prepare")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the native tools")
    parser.add_argument("--verbose", action="store_true", help="show full build logs")
    parser.add_argument("--no-browser", action="store_true", help="do not open the IDE in a browser")
    args = parser.parse_args()
    if not all(0 < p < 65536 for p in (args.port, args.viewer_port, args.kbox_port) if p is not None):
        parser.error("use ports between 1 and 65535")
    if args.gpu_type and not (args.modal or not (args.viewer or args.editor or args.ssh or args.cpu or args.gpu)):
        parser.error("use --gpu-type with --modal, or with a plain start on a Mac")
    if args.modal and not args.gpu_type:
        parser.error("use --modal FILE and --gpu-type GPU together")
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,39}", args.env) or args.env in ("main", "default", "production"):
        parser.error("use a dedicated lower-case Modal environment name for --env")
    if args.kbox_port is not None and (args.modal or args.viewer or args.editor or args.ssh):
        parser.error("--kbox-port goes with the IDE on Linux, and not with --modal")
    if args.sass and not args.viewer:
        parser.error("--sass needs --viewer")
    if args.offline and (args.modal or args.prepare or args.rebuild):
        parser.error("--offline needs a prepared checkout and cannot use --modal, --prepare or --rebuild")
    if args.viewer:
        return reference(args, parser)
    if args.ssh:
        if args.data or args.demos or args.courses or args.prepare or args.offline or args.rebuild or args.kbox_port:
            parser.error("--ssh takes only --port and --viewer-port")
        from scripts import dedicated
        return dedicated.forward(args.ssh, [args.port or 8764, args.viewer_port or 8765])
    if args.editor:
        if (args.viewer_port or args.data or args.demos or args.courses or args.prepare or args.offline or args.rebuild
                or args.verbose or args.no_browser or args.env != TOOLS_ENV):
            parser.error("--editor takes only --port")
        return editor(args.port or 8764)
    args.port = args.port or 8764
    args.viewer_port = args.viewer_port or 8765
    return serve(args, parser)


if __name__ == "__main__":
    main()
