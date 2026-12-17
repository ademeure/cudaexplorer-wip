# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["modal==1.5.5", "zstandard==0.25.0"]
# ///
"""Deploy CUDA Explorer or KernelBox MCP alone. Modal supplies Linux, compilers and GPUs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gzip
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import uuid

import modal

# The release is built and tested with this image builder. A workspace set to a newer one needs a newer SDK.
os.environ["MODAL_IMAGE_BUILDER_VERSION"] = BUILDER = "2025.06"

# Image.run_function imports this file before the Python dependencies and
# application sources have been added. Only the local CLI needs these modules.
if modal.is_local():
    import zstandard
    from scripts import modal_account as account
    from scripts.rsi_core.release_records import stays_local, tree_digest
    from scripts.worker_access import CATALOG, available_gpus, select_gpu


ROOT = Path(__file__).resolve().parent
APP = "cudaexplorer"
BOX_ENV = "cudaexplorer-kbox"
UV_VERSION = "0.13.5"
DEPS = ("modal==1.5.5", "mcp==1.30.0", "numpy==2.5.3", "zstandard==0.25.0", "pyyaml==6.0.3",
        "requests==2.34.2")
NATIVE = ("sass-isa/regen-rs/", "sass-isa/native/", "sass-isa/sched_rs/", "cudaparsers/",
          "scripts/native_libs.py",
          "core/native/idwalk/", "studio/kernelscope/native/tracedec/", "scripts/build_assembler.sh",
          "scripts/build_runtime.py", "scripts/regen_build_static.sh", "scripts/rsi_core",
          "core/rsi_core/__init__.py", "core/rsi_core/_import_watch.py",
          "core/rsi_core/forksafe.py", "core/rsi_core/io.py")
REMOTE = "/opt/kernelgod"
BUNDLE = "/opt/kernelgod-data/kbox_bundle"
SOURCES = "/opt/cudaexplorer-sources"   # the archives the installer unpacks when it starts
# A source build on a new Modal workspace: (first build, rebuild after an edit), in minutes. An
# install of published images took 108 s and 171 s for CUDA Explorer.
SOURCE_MINUTES = {"KernelBox MCP": (7, "1 to 3"), "CUDA Explorer": (9, "2 to 4")}
# Said when a checkout builds from source although the user did not ask for it.
RELEASE_HINT = ("To install the published images instead, check out the newest release: a v* tag that holds "
                "its release records, or the branch origin/release/<tag> (docs/releasing.md).")
MIXED_LAYERS = ("scheduler", "app")
BOOTSTRAP = ("studio/cloud/bootstrap.py", "studio/cloud/box_install.py",
             "studio/cloud/deploy.py", "studio/cloud/guard_policy.py", "studio/cloud/versioned.py")
# How long a printed sign-in link works, in seconds. The studio allows at most ten minutes.
SIGN_IN_S = 600
MAX_IDLE_MIN = 360          # the studio's own limit (studio/cloud/app.py MAX_WARM_MIN)
# Beside the installation record while a token rotation has not handed its tokens back.
ROTATING = "rotation-pending"
# What a published release adds to its source tree: the digests of its images, and the digest of the tree
# without them (scripts/rsi_core/release_records.py). A commit whose server files match that digest installs those
# images instead of building any, whatever its history (docs/releasing.md).
RELEASE_RECORDS = ("studio/kernelbox/release/kbox-images.json", "studio/cloud/release/studio-image.json")
# A release run's export settings (scripts/publish_images.py), passed to the image builds.
PUBLISH_ENV = "CX_PUBLISH_EXPORT"
RECORD_HELPERS = (*BOOTSTRAP, "core/rsi_core/__init__.py", "core/rsi_core/_import_watch.py",
                  "core/rsi_core/forksafe.py", "core/rsi_core/io.py", "core/rsi_core/deploy_guard.py")


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.PIPE)
    except FileNotFoundError:
        raise SystemExit("Install Git, then use a Git clone of CUDA Explorer to deploy.") from None
    except subprocess.CalledProcessError:
        raise SystemExit("Cannot read the committed release. Use a Git clone of CUDA Explorer "
                         "and check git status in its root. A downloaded ZIP has no commit.") from None


# The pinned static assembler is built from these. scripts/repin_assembler.py records their Git ids.
ASSEMBLER_INPUTS = ("sass-isa/regen-rs", "scripts/build_assembler.sh", "scripts/regen_build_static.sh")


def assembler_source(tree):
    """The mode, type and Git id of each input. A change anywhere inside regen-rs changes its tree id."""
    return hashlib.sha256(git("ls-tree", "--full-tree", tree, "--", *ASSEMBLER_INPUTS)).hexdigest()


def snapshot():
    if not (ROOT / "DISTRIBUTION.json").is_file() or (ROOT / "scripts/oss_release.py").exists():
        raise SystemExit("Use a release checkout of CUDA Explorer.")
    head, epoch = git("show", "-s", "--format=%H %ct", "HEAD").decode().split()
    info = json.loads(git("show", head + ":DISTRIBUTION.json"))
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Commit your tracked changes before deploying. The installer takes a snapshot of HEAD.")
    items = {}
    for row in git("ls-tree", "-rz", head).split(b"\0"):
        if not row:
            continue
        meta, bname = row.split(b"\t", 1)
        mode, kind, oid = meta.decode().split()
        name = bname.decode()
        if (kind != "blob" or mode not in ("120000", "100644", "100755")
                or name.startswith("/") or posixpath.normpath(name) != name or "\\" in name):
            raise SystemExit("The checkout contains an unsupported Git entry.")
        items[name] = (mode, oid)
    if info.get("format") != "cudaexplorer/distribution@1":
        raise SystemExit("This version of DISTRIBUTION.json is unsupported.")
    if info.get("assembler_source_sha256") != assembler_source(head):
        # On GitHub Actions the prefix turns the message into a warning on the pull request.
        print(("::warning::" if os.environ.get("GITHUB_ACTIONS") == "true" else "")
              + "The assembler source changed since its build was pinned. If the change alters the binary, "
              "an installation stops after building it. On Linux x86-64, run uv run scripts/repin_assembler.py "
              "and commit what it updates. See docs/development.md#pin-a-changed-assembler.", file=sys.stderr)
    return head, epoch, items


def layer(name):
    if name.startswith(NATIVE):
        return "native"
    if name.startswith("scheduler/"):
        return "scheduler"
    if name.startswith("sass-isa/schemas/"):
        return "schemas"
    return "app"


def kernelbox_file(name):
    """Keep the compiler, scheduler and tracing libraries. No web assets or search corpus."""
    if name.startswith("sass-isa/viewer/"):
        # The scheduler consumes these two types of lookup table.
        return name == "sass-isa/viewer/pipes.json" or name.startswith("sass-isa/viewer/db/f2fp_index.")
    return (name in (*BOOTSTRAP, *RELEASE_RECORDS, "DISTRIBUTION.json", "LICENSE", "THIRD_PARTY_NOTICES.md",
                      "scripts/native_libs.py", "torchgraph/LICENSE", "studio/kernelscope/LICENSE",
                      "studio/kernelscope/pyproject.toml")
            or name.startswith((*NATIVE, "scheduler/", "sass-isa/", "core/", "licenses/",
                                "studio/kernelbox/", "studio/kerneltools/", "studio/numscope/",
                                "studio/kernelscope/src/", "studio/kernelscope/capture/",
                                "torchgraph/torch_graph/cuda_ref_kernels/")))


def deployment_files(items, *, kernelbox_only):
    """A checkout guide or CLI edit should change only the commit stamp on Modal."""
    if kernelbox_only:
        return {name: entry for name, entry in items.items() if kernelbox_file(name)}
    # The site serves the guides and examples under studio/, which count as part of it.
    return {name: entry for name, entry in items.items() if not stays_local(name)}


def compressed_asset(name):
    """Stage precompressed tables at their final paths relative to /opt.

    Modal can reuse the individual hashes in the app images and on updates.
    """
    if re.fullmatch(r"scheduler/slim/[\w.-]+\.zst", name):
        return Path(BUNDLE).relative_to("/opt") / name.removeprefix("scheduler/")
    if re.fullmatch(r"sass-isa/viewer/gallery/[\w.-]+\.zst", name):
        return Path(REMOTE).relative_to("/opt") / name
    return None


def write_asset(stream, dest, size, mode):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        while size:
            block = stream.read(min(size, 1 << 20))
            if not block:
                raise SystemExit("Git returned an incomplete asset.")
            f.write(block)
            size -= len(block)
    dest.chmod(mode)


def archive_layer(work, items, key, files):
    """Read a whole layer in one Git batch. A file for the input avoids pipe deadlocks."""
    # Keep the original deterministic native archive for Modal's cached Rust build.
    native = key == "native"
    if key in MIXED_LAYERS:
        work = work / key
        work.mkdir()
    path = work / (key + (".tar.gz" if native else ".tar.zst"))
    with contextlib.ExitStack() as ctx:
        batch = ctx.enter_context(tempfile.TemporaryFile(dir=work))
        batch.writelines(oid.encode() + b"\n" for _, _, oid in files)
        batch.seek(0)
        cat = ctx.enter_context(subprocess.Popen(["git", "cat-file", "--batch", "--buffer"],
                                                  cwd=ROOT, stdin=batch, stdout=subprocess.PIPE))
        ctx.callback(cat.stdout.close)
        out = ctx.enter_context(path.open("xb"))
        if native:
            stream = ctx.enter_context(gzip.GzipFile(filename="", mode="wb", mtime=0, compresslevel=1,
                                                     fileobj=out))
        else:
            # Compress the frequently uploaded app while the larger data layers
            # are still packing. Keep their byte streams stable across updates.
            level = 5 if key == "app" else 1
            stream = ctx.enter_context(zstandard.ZstdCompressor(level=level).stream_writer(out, closefd=False))
        archive = ctx.enter_context(tarfile.open(fileobj=stream, mode="w|", bufsize=1 << 20, copybufsize=1 << 18))
        for name, mode, oid in files:
            header = cat.stdout.readline().decode().split()
            if header[:2] != [oid, "blob"]:
                raise SystemExit("A tracked file was not readable from Git.")
            record = tarfile.TarInfo(name)
            record.mode = int(mode, 8) & 0o777
            size = int(header[2])
            if mode == "120000":
                value = cat.stdout.read(size).decode()
                target = posixpath.normpath(posixpath.join(posixpath.dirname(name), value))
                if (value.startswith("/") or target.startswith("../") or "\\" in value or
                        (target not in items and not any(f.startswith(target + "/") for f in items))):
                    raise SystemExit(f"Invalid internal link at {name}")
                record.type = tarfile.SYMTYPE
                record.linkname = value
                archive.addfile(record)
            elif key in MIXED_LAYERS and (direct := compressed_asset(name)):
                write_asset(cat.stdout, work / direct, size, record.mode)
            else:
                record.size = size
                archive.addfile(record, cat.stdout)
            if cat.stdout.read(1) != b"\n":
                raise SystemExit("Git returned an incomplete file.")
        if cat.wait():
            raise SystemExit("Could not read the source snapshot.")
    return work if key in MIXED_LAYERS else path


def snapshot_archives(work, items):
    """Pack only committed blobs. Stable headers and layer order allow cache reuse."""
    groups = {key: [] for key in ("native", "scheduler", "schemas", "app")}
    for name, (mode, oid) in sorted(items.items()):
        groups[layer(name)].append((name, mode, oid))
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {key: pool.submit(archive_layer, work, items, key, files) for key, files in groups.items()}
        return {key: job.result() for key, job in jobs.items()}


def record_installer(work, commit):
    """Restoring local credentials needs no worker builds or data layers."""
    for name in RECORD_HELPERS:
        dest = work / name
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        dest.write_bytes(git("show", commit + ":" + name))
    return (modal.Image.debian_slim(python_version="3.12").uv_pip_install(DEPS[0], uv_version=UV_VERSION)
            .workdir(REMOTE).add_local_dir(work, REMOTE))


def build_native(archive, root, studio, jobs):
    """Build in the installer image. No compiler cache or build toolchain ships to workers."""
    import os
    import subprocess
    import sys

    os.makedirs(root, exist_ok=True)
    subprocess.run(["tar", "xzf", archive, "-C", root], check=True)
    command = [sys.executable, "scripts/build_runtime.py", "--native", "--parallel"]
    if studio:
        command.append("--studio")
    # Each concurrent Cargo build may use every requested core. The job count
    # does not change the pinned binaries.
    subprocess.run(command, cwd=root, check=True, env=dict(os.environ, CARGO_BUILD_JOBS=str(jobs)))


def installer(archives, *, studio=True):
    """Build only the slow, rarely changing parts into the image: Rust tools and Python packages.

    The data and application archives are mounted when the installer starts, so they upload
    while the native build runs and a source change rebuilds no image layer.
    """
    native = "/opt/" + archives["native"].name
    # The assembler and worker crates build in separate directories.
    # Everything also builds the scheduler and the other studio tools.
    cpu = 16 if studio else 8
    img = (modal.Image.debian_slim(python_version="3.12")
           .apt_install("ca-certificates", "build-essential", "binutils", "curl", "xz-utils",
                        "git", "zstd", "rsync", "pkg-config")
           .workdir(REMOTE)
           .add_local_file(archives["native"], native, copy=True)
           .run_function(build_native, args=(native, REMOTE, studio, 8), cpu=cpu,
                         memory=1024 * cpu, timeout=900)
           .uv_pip_install(*DEPS, uv_version=UV_VERSION))
    for key, path in archives.items():
        if key != "native":
            img = (img.add_local_dir(path, f"{SOURCES}/{key}") if path.is_dir()
                   else img.add_local_file(path, f"{SOURCES}/{path.name}"))
    return img


def unpack_release(commit, epoch, published=None):
    """Place the mounted archives, then stamp and check the release before anything changes.

    Runs inside the installer. Returns the seconds each step took. An install of a published
    release (``published`` holds its records' commit and tree digest, which HEAD's tree matched)
    has only the application archive and no native build, so it marks the tree as that release's
    and leaves the checks to the release.
    """
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import sys
    import time

    start = time.monotonic()
    root, bundle = Path(REMOTE), Path(BUNDLE)
    if published:
        import datetime
        import tarfile

        import zstandard
        app = Path(SOURCES) / "app"
        shutil.copytree(app, root.parent, dirs_exist_ok=True,
                        ignore=lambda folder, names: ["app.tar.zst"] if folder == str(app) else [])
        for archive in sorted(Path(SOURCES).rglob("*.tar.*")):
            with archive.open("rb") as raw:
                stream = zstandard.ZstdDecompressor().stream_reader(raw) if archive.suffix == ".zst" else raw
                with tarfile.open(fileobj=stream, mode="r|*") as tar:
                    tar.extractall(root, filter="tar")
        info = json.loads((root / "DISTRIBUTION.json").read_text())
        built = datetime.datetime.fromtimestamp(int(epoch), datetime.timezone.utc).isoformat()
        (root / "INSTALLER.json").write_text(json.dumps(
            {"commit": commit, "built": built, "arches": info["architectures"], "release_grade": True,
             "release_commit": published["commit"], "release_tree": published["tree_sha256"]}, indent=2) + "\n")
        print("[installer] Installing the published images of this checkout's release.", flush=True)
        return {"unpack_s": time.monotonic() - start}
    for item in sorted(Path(SOURCES).iterdir()):
        archive = item / (item.name + ".tar.zst") if item.is_dir() else item
        if item.is_dir():
            # Precompressed tables sit at their final paths below /opt beside the archive.
            shutil.copytree(item, root.parent, dirs_exist_ok=True,
                            ignore=lambda folder, names: [archive.name] if folder == str(item) else [])
        dest, strip = (bundle, "1") if item.name == "scheduler" else (root, "0")
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "--zstd", "-xf", archive, f"--strip-components={strip}", "-C", dest], check=True)
    unpacked = time.monotonic()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=f"{root}/core:{root}/studio/kernelbox/python:{root}/studio/kerneltools/python")
    subprocess.run([sys.executable, "scripts/build_runtime.py", "--stamp", commit, str(epoch)],
                   cwd=root, env=env, check=True)
    check = subprocess.run([sys.executable, "-c", "from kernelbox import deploy; "
                            "raise SystemExit(deploy.verify_image_sources())"], cwd=root,
                           env=dict(env, SASS_SCHED_DATA=str(bundle), KBOX_PACKAGE="full",
                                    KBOX_SWEEP_SCHEDULE="off"))
    if check.returncode:
        raise RuntimeError("The release check failed. See the [deploy] messages above.")
    print("[installer] The release passed its checks.", flush=True)
    return {"unpack_s": unpacked - start, "check_s": time.monotonic() - unpacked}


# Said when an install of the published images fails. The log lines above it name the cause.
SOURCE_HINT = ("This install pulls the published images and fetches NVIDIA's files from NVIDIA. If the registry, "
               "NVIDIA's downloads or a package are unavailable, build every image from source instead with")


def source_command():
    """The command the user ran, building from source."""
    import shlex
    return shlex.join(["uv", "run", "deploy.py", *(arg for arg in sys.argv[1:] if arg != "--source"), "--source"])


# The archives a published installer unpacks: the deploy code, and the core modules and schema
# links it needs.
PUBLISHED_LAYERS = ("native", "schemas", "app")


def published_installer(archives):
    """The installer for a published release: the deploy code and its Python packages. The
    images are pulled, so nothing is compiled and the scheduler tables are not uploaded."""
    img = (modal.Image.debian_slim(python_version="3.12").uv_pip_install(*DEPS, uv_version=UV_VERSION)
           .workdir(REMOTE))
    for key in PUBLISHED_LAYERS:     # the sources of a few core modules are in native
        path = archives[key]
        img = (img.add_local_dir(path, f"{SOURCES}/{key}") if path.is_dir()
               else img.add_local_file(path, f"{SOURCES}/{path.name}"))
    return img


def published_release(commit, items, args):
    """(the release's commit and tree digest, None) when this install can pull its images, else
    (None, why it builds from source instead). A release is recognised by its files, not its
    history: HEAD's tree digest must equal the one both records name, so a squashed or shallow
    clone qualifies and any other change does not."""
    if args.source:
        return None, "--source asks for it"
    if not all(name in items for name in RELEASE_RECORDS):
        return None, "this commit is not a published release"
    try:
        records = [json.loads(git("show", f"{commit}:{name}")) for name in RELEASE_RECORDS]
    except ValueError:
        return None, "its release records cannot be read"
    if not all(isinstance(record, dict) for record in records):
        return None, "its release records cannot be read"
    release = {key: records[0].get(key) for key in ("commit", "tree_sha256")}
    if (not re.fullmatch(r"[0-9a-f]{40}", str(release["commit"]))
            or not re.fullmatch(r"[0-9a-f]{64}", str(release["tree_sha256"]))
            or any(records[1].get(key) != value for key, value in release.items())):
        return None, "its two release records do not describe one release"
    if not records[0].get("images") or not records[1].get("image"):
        return None, "its release records name no images"
    if tree_digest(items) != release["tree_sha256"]:
        return None, "its server files differ from the published release's"
    return release, None


def seed_note(args, cards, seed):
    """One line when the published studio's examples were built for another card than --gpu."""
    if args.kernelbox_only or args.cpu_only or not args.gpu or not cards or not seed or cards.get(args.gpu) == seed:
        return None
    built = "the L4" if cards.get("L4") == seed else seed
    return (f"The examples in the published studio were built for {built}. "
            f"Open one and press Build to rebuild it for the {args.gpu}.")


def bootstrap(env_name, command, options, kernelbox_only=False, release=None, settings=None):
    """Run inside the selected environment. The token document travels only as a return value."""
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    import time

    if os.environ.get("MODAL_ENVIRONMENT") != env_name or os.environ.get("MODAL_IS_REMOTE") != "1":
        raise RuntimeError("Modal did not run the installer in the requested environment.")
    root = Path("/opt/kernelgod")
    # The installer image holds only the native build. A recovery call may get a new container.
    checks = unpack_release(*release) if release and not (root / "INSTALLER.json").exists() else {}
    if command == "build":
        return {"built": json.loads((root / "INSTALLER.json").read_bytes())["commit"],
                "_timing": checks}
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        env = dict(os.environ, KG_TOKENS_JSON_OUT=str(out), KG_TOKENS_READY=f"{tmp}/ready",
                   KG_TOKENS_OUT=f"{tmp}/result.txt", PYTHONUNBUFFERED="1",
                   PYTHONDONTWRITEBYTECODE="1", **(settings or {}))
        script = "box_install.py" if kernelbox_only else "bootstrap.py"
        start = time.monotonic()
        proc = subprocess.run([sys.executable, str(root / "studio/cloud" / script), command,
                               *options], cwd=root, env=env)
        if proc.returncode:
            raise RuntimeError(f"Installer stopped with exit code {proc.returncode}. See its last message.")
        elapsed = time.monotonic() - start
        try:
            times = json.loads(out.with_suffix(".times.json").read_bytes())
        except (OSError, ValueError):
            times = {}
        result = json.loads(out.read_bytes())
        result["_timing"] = {"bootstrap_s": elapsed, "apps": times, **checks}
        return result


def dedicated_environment(args):
    """Only create a new environment, or return to this installer’s dedicated environment."""
    workspace = account.workspace_name()
    if args.command == "install":
        print(f"Modal workspace {workspace}, environment {args.env}.", flush=True)
    directory = account.conf_dir(workspace, args.env)
    marker = directory / "installation.json"
    binding = {"app": APP, "workspace": workspace, "environment": args.env}
    if args.kernelbox_only:
        binding["kernelbox_only"] = True
    if args.env in account.env_names():
        try:
            previous = json.loads(marker.read_bytes())
        except (OSError, ValueError):
            previous = None
        if isinstance(previous, dict) and previous.get("kernelbox_only", False) != args.kernelbox_only:
            raise SystemExit("This environment uses a different deployment mode. "
                             "Check --kernelbox-only or choose a new --env.")
        if previous is None and (args.command == "tokens" or args.restart and holds_installation(args)):
            # A stopped installation cannot hand back its addresses, so a new computer restarts it.
            # run_command writes the binding once the installation has answered.
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            return directory
        if previous != binding:
            suffix = (" --kernelbox-only" if args.kernelbox_only else "") + f" --env {args.env}"
            raise SystemExit("This Modal environment is already in use. If it holds your CUDA Explorer, restore "
                             f"its record on this machine with uv run deploy.py{suffix} tokens, or with "
                             "restart if it is stopped. "
                             "For a new install, choose another --env.")
        return directory
    if args.command in ("tokens", "verify", "info", "stop", "open", "idle") or args.restart or args.rotate_tokens:
        raise SystemExit(f"Modal environment {args.env!r} was not found in workspace {workspace}. "
                         "Check the workspace, --env and whether you used --kernelbox-only.")
    if (directory / (APP + ".json")).exists():
        # The environment was deleted, so its tokens open nothing. Keep them out of the new installation's way.
        old = directory.with_name(f"{args.env}.removed-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}")
        directory.rename(old)
        print(f"This environment was removed from Modal. Its old record is now in {old}.")
    # Write the binding first. A run that stops between the two steps can then be repeated.
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    account.write_private(marker, json.dumps(binding))
    account.create_environment(args.env)
    return directory


def holds_installation(args):
    """Whether the environment holds what this kind of installation keeps while it is stopped: the
    studio's Secret and Volume, or KernelBox's Secret without either of them."""
    def there(kind, name):
        try:
            kind.from_name(name, environment_name=args.env).hydrate()
            return True
        except modal.exception.NotFoundError:
            return False
    studio = [there(modal.Secret, APP), there(modal.Volume, APP + "-data")]
    return not any(studio) and there(modal.Secret, "kbox-mcp-tokens") if args.kernelbox_only else all(studio)


def request_id(conf):
    """Name this request, or the one that was interrupted, whose lock the installer then takes over."""
    path = conf / "request"
    try:
        return path, uuid.UUID(path.read_text().strip()).hex
    except (OSError, ValueError):
        name = uuid.uuid4().hex
        account.write_private(path, name)
        return path, name


def sign_in():
    """Open Modal's sign-in page, then start again so that the new account is loaded."""
    if not sys.stdin.isatty() or os.environ.get("CUDAEXPLORER_SIGNED_IN"):
        raise SystemExit("Sign in to Modal with uv run deploy.py login and try again.")
    print("Sign in to Modal to continue.", flush=True)
    login()
    os.execve(sys.executable, [sys.executable, *sys.argv], dict(os.environ, CUDAEXPLORER_SIGNED_IN="1"))


def login():
    if subprocess.run([sys.executable, "-I", "-m", "modal", "token", "new"]).returncode:
        raise SystemExit("Modal sign-in did not finish. Run uv run deploy.py login to try again.")


def to_clipboard(text):
    """Whether ``text`` is now on the clipboard. A server without a display has none."""
    for tool in (["pbcopy"], ["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-ib"]):
        if shutil.which(tool[0]):
            try:
                # xclip keeps running to serve the clipboard, so never wait for its output to close.
                return subprocess.run(tool, input=text, text=True, timeout=5, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                return False
    return False


def copy_owner(data):
    """Put the owner token on the clipboard without showing it."""
    if not to_clipboard(data["studio"]["owner"]):
        raise SystemExit("No clipboard found. Copy the value of studio.owner from the file above.")
    print("Copied the owner token. Paste it into the sign-in page.")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """The owner token goes to the studio's own address and nowhere else."""

    def redirect_request(self, *unused):
        return None


def ask_studio(data, path, body=None):
    """The answer of the studio's own API to its owner, or None when it does not answer."""
    web = re.search(r"^web\s+(https://[A-Za-z0-9.-]+)/", data["urls"], re.M)
    if not web:
        return None
    request = urllib.request.Request(web[1] + "/_kg/api/" + path, method="POST" if body else "GET",
                                     data=json.dumps(body).encode() if body else None,
                                     headers={"Authorization": "Bearer " + data["studio"]["owner"],
                                              "Content-Type": "application/json"})
    opener = urllib.request.build_opener(NoRedirect)
    for attempt in range(4):          # an idle studio needs a few seconds to wake up
        try:
            with opener.open(request, timeout=60) as reply:
                answer = json.loads(reply.read(1 << 20))
            if isinstance(answer, dict):
                return {**answer, "web": web[1]}
        except (OSError, ValueError, http.client.HTTPException):
            pass
        time.sleep(2 * attempt)
    return None


def sign_in_link(data):
    """A link that signs the owner in once, within SIGN_IN_S, or None when the studio does not answer.

    The studio makes the code for whoever holds the owner token. The link carries it after the #, which a
    browser never sends to a server or puts in a Referer, and the studio refuses a code it has seen before."""
    answer = ask_studio(data, "login-code", {"owner": True, "ttl_s": SIGN_IN_S}) or {}
    code = answer.get("code")
    if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9._~-]{16,512}", code):
        return f"{answer['web']}/_kg/login#code={code}"
    return None


def set_idle(data, minutes, suffix):
    """How long the IDE stays up after the last request. The studio keeps it across updates."""
    answer = ask_studio(data, "status")
    if answer and minutes:
        answer = ask_studio(data, "settings", {"warm_minutes": minutes, "if_rev": answer.get("settings_rev")})
    now = ((answer or {}).get("settings") or {}).get("warm_minutes")
    if now is None or minutes and now != minutes:
        raise SystemExit(f"The studio did not answer, so nothing changed. Try uv run deploy.py open{suffix} first.")
    print(f"The IDE stays up for {now} minute{'s' * (now != 1)} after your last request. "
          f"To change it, run uv run deploy.py idle MINUTES{suffix}.")


def show_sign_in(data, suffix):
    """Whether a link was printed."""
    link = sign_in_link(data)
    if not link:
        print(f"The studio did not answer yet. Run uv run deploy.py open{suffix} in a minute for your sign-in link. "
              f"If you stopped it, uv run deploy.py restart{suffix} starts it again.")
        return False
    copied = to_clipboard(link)
    print(f"\nOpen this link to sign in{' (it is on your clipboard)' if copied else ''}:\n\n  {link}\n\n"
          f"It works once, within {SIGN_IN_S // 60} minutes. Anyone who opens it first gets in, so don't share it.")
    return True


def show_commands(args, suffix):
    """What to do next, after an install or a restart."""
    rows = [] if args.kernelbox_only else [("open", "a new sign-in link, for next time or another browser")]
    rows += [("stop", "stop everything and keep your projects" if not args.kernelbox_only else "stop everything"),
             ("restart", "start it again, with fresh containers")]
    if not args.kernelbox_only:
        rows += [("idle 10", "keep the IDE up for 10 minutes after your last request, instead of 3")]
    rows += [("info", "every address, and where your private tokens are")]
    print()
    width = max(len(name) for name, _ in rows) + len(suffix)
    for name, what in rows:
        print(f"  uv run deploy.py {(name + suffix).ljust(width)}   {what}")
    flags = ("--kernelbox-only " if args.kernelbox_only else "") + (
        f"--env {args.env} " if args.env != (BOX_ENV if args.kernelbox_only else APP) else "")
    print(f"  uv run cx.py {flags}config".ljust(width + 19) + "   connect a terminal or an AI agent")


def stop_apps(args):
    """Stop the apps and their containers. Projects, tokens and the local record stay."""
    failed = []
    for app in ("kernelbox-gpu", "kernelbox") + (() if args.kernelbox_only else (APP,)):
        done = subprocess.run([sys.executable, "-I", "-m", "modal", "app", "stop", "--yes", "--env", args.env, app],
                              capture_output=True, text=True, env=dict(os.environ, COLUMNS="500"))
        lines = (line.strip(" │╭╮╰╯─") for line in (done.stderr or done.stdout).splitlines())     # Modal's box
        said = [line for line in lines if line] or [f"exit status {done.returncode}"]
        # An app that is not there, such as KernelBox in a CPU-only installation, is stopped already.
        gone = any(f"No App with name '{app}'" in line or "App is already stopped" in line for line in said)
        print(f"{app}: " + ("stopped" if not done.returncode else "not running" if gone else said[-1][:200]))
        if done.returncode and not gone:
            failed.append(app)
    if failed:
        raise SystemExit(f"{' and '.join(failed)} may still be running and cost money. Run the command again, or stop "
                         "them in the Modal dashboard.")


def prepare_storage(env_name):
    """Only specify a volume version on creation. Updates must keep the existing one."""
    volume = APP + "-data"
    try:
        modal.Volume.from_name(volume, environment_name=env_name).hydrate()
    except modal.exception.NotFoundError:
        modal.Volume.from_name(volume, environment_name=env_name, create_if_missing=True, version=2).hydrate()


def need_tokens(record, result):
    """An update may change modes and URLs while keeping the same studio credentials. A rotation that
    stopped after replacing the tokens leaves the saved ones out of date."""
    if not result.get("tokens_unchanged"):
        return False
    if (record.parent / ROTATING).exists():
        return True
    try:
        saved = json.loads(record.read_bytes())
    except (OSError, ValueError):
        return True
    return (not isinstance(saved, dict) or not account.complete(saved)
            or saved.get("cpu_only") != result.get("cpu_only") or saved.get("urls") != result.get("urls"))


def install_options(args):
    opts = ["--app", APP, "--package", "full", "--region", "", "--no-wake", "--no-sweep-schedule"]
    if args.cpu_only:
        opts += ["--cpu-only"]
    elif args.gpu:
        opts += ["--no-cpu-only", "--gpu", args.gpu]
    # Only the installer inside Modal can tell an update from a fresh install.
    if args.worker_snapshots is not None:
        opts += ["--gpu-snapshots" if args.worker_snapshots else "--no-gpu-snapshots"]
    if args.rotate_tokens:
        opts += ["--rotate-tokens", args.rotate_tokens]
    return opts


def show_links(dest, data):
    """Print service addresses and the record location. Never print the sign-in value."""
    if data.get("kernelbox_only"):
        print(f"Your private KernelBox record is in {dest}.")
        print(f"The agent header is in {account.header_file(dest.parent, APP, 'kernelbox')}.")
    else:
        print(f"The owner token is in {dest} under studio.owner. Keep it private.")
    for line in data["urls"].splitlines():
        address = re.match(r"^(web|console|mcp)\s+(https://[A-Za-z0-9.-]+/[A-Za-z0-9_./-]*)(?:\s|$)", line)
        if address:
            print(f"{address[1]:10}{address[2]}")
            if address[1] == "web":
                viewer = re.search(r"\(viewer (https://[A-Za-z0-9.-]+/isa/)\)", line)
                if viewer:
                    print(f"viewer    {viewer[1]}")


def take_times(result, timings):
    """Keep measurements out of installation records and records out of reports."""
    data = result.pop("_timing", None)
    if not isinstance(data, dict):
        return
    apps = data.get("apps") if isinstance(data.get("apps"), dict) else {}
    for key in ("unpack_s", "check_s", "bootstrap_s", "kernelbox_s", "router_s", "workers_s", "studio_s"):
        value = data.get(key) if key in ("unpack_s", "check_s", "bootstrap_s") else apps.get(key)
        if type(value) in (int, float) and 0 <= value < 86400:
            timings[key] = round(value, 4)


def redact(text):
    """Drop URL queries, which can hold short-lived signed upload credentials."""
    return re.sub(r"(https?://[^\s?'\"]+)\?[^\s'\"]*", r"\1?…", text)


@contextlib.contextmanager
def timed(label, timings, phase):
    print(label + "…", flush=True)
    start = time.monotonic()
    try:
        yield
    finally:
        timings[phase] = round(time.monotonic() - start, 4)
    print(f"{label} took {timings[phase]:.1f} s.", flush=True)


class ModalLog(io.TextIOBase):
    """Keep all of Modal's output in a private log file and show named stages with elapsed times.

    Modal writes image builds and the remote installer's output to stdout. Every line goes to the
    log, and --verbose also shows it. A stage appears the first time its line does, and a reminder
    follows each quiet minute. A failure shows the end of the log.
    """

    # (pattern, what the user sees, what a reminder says it is still doing)
    STAGES = (
        ("running function 'build_native'", "Compiling the assembler and native libraries", "compiling"),
        ("torch==", "Installing PyTorch and the CUDA toolkit for the GPU workers", "installing"),
        ("The release passed its checks", "Checked the release", "starting the deployment"),
        ("kernelbox.deploy deploy", "Building and deploying KernelBox's images", "building images"),
        ("studio/cloud/app.py", "Building and deploying the studio's image", "building images"),
        ("make -j 4 tools", "Building the GPU worker and checking CUDA extensions", "building the GPU worker"),
        ("KBOX_ROUTER_READY", "KernelBox's MCP router is deployed", "deploying the GPU workers"),
        ("both apps deployed in", "The studio is deployed", "deploying the GPU workers"),
        ("KBOX_GPU_READY", "KernelBox's GPU workers are deployed", "finishing"),
        ("KernelBox's GPU app deployed", "KernelBox's GPU workers are deployed", "finishing"),
    )
    PROBLEM = re.compile(r"Error\b|error:|[Ff]ailed|refused|Traceback|exit status [1-9]|E: ")
    NOISE = re.compile(r"\s*$|\s*[│├└┌]|Building image im-|=> Step 0: FROM base|Image saved|Built image|Saving image")

    def __init__(self, path, start, verbose):
        self.file = path.open("w", encoding="utf-8")
        self.path, self.start, self.verbose = path, start, verbose
        self.terminal = sys.stdout
        self.lock = threading.Lock()
        self.partial = ""
        self.tail = []
        self.problems = []
        self.seen = set()
        self.doing = "working"
        self.quiet = threading.Event()
        self.last = time.monotonic()

    def isatty(self):
        return False

    @property
    def encoding(self):
        return "utf-8"

    def say(self, text):
        """Show a line with the time since the command started."""
        clock = int(time.monotonic() - self.start)
        self.terminal.write(f"  {clock // 60}:{clock % 60:02d}  {text}\n")
        self.terminal.flush()
        self.last = time.monotonic()

    def write(self, text):
        with self.lock:
            self.file.write(text)
            if self.verbose:
                self.terminal.write(text)
            lines = re.split(r"\r\n|\r|\n", self.partial + text)
            self.partial = lines.pop()
            for line in lines:
                self.line(line)
        return len(text)

    def line(self, line):
        if not self.NOISE.match(line):
            self.tail = self.tail[-40:] + [line]
            if self.PROBLEM.search(line) and not line.startswith("=> Step") and line not in self.problems:
                self.problems = self.problems[-7:] + [line]
        for pattern, label, doing in self.STAGES:
            if pattern in line and label not in self.seen:
                self.seen.add(label)
                studio = "Building and deploying the studio's image"
                building = studio in self.seen and "The studio is deployed" not in self.seen
                self.doing = "building the studio's image" if building and doing == "finishing" else doing
                self.say(label)

    def flush(self):
        self.file.flush()
        if self.verbose:
            self.terminal.flush()

    def remind(self):
        while not self.quiet.wait(15):
            with self.lock:
                if time.monotonic() - self.last >= 60:
                    self.say(f"Still {self.doing}")

    def __enter__(self):
        self.reminder = threading.Thread(target=self.remind, daemon=True)
        self.reminder.start()
        self.redirect = contextlib.redirect_stdout(self)
        self.redirect.__enter__()
        # Modal picks plain text without colours for a stream that is not a terminal.
        self.output = modal.enable_output()
        self.output.__enter__()
        return self

    def __exit__(self, kind, error, trace):
        self.output.__exit__(kind, error, trace)
        self.redirect.__exit__(kind, error, trace)
        self.quiet.set()
        self.reminder.join()
        with self.lock:
            if self.partial:
                self.line(self.partial)
            self.file.close()
        if error is not None and not self.verbose and isinstance(error, Exception):
            # A failed deploy can stop long before the other app's deploy ends, so show its
            # error lines too, not only the end of the log.
            problems = [line for line in self.problems if line not in self.tail[-15:]]
            if problems:
                print("Lines in Modal's log that report a problem:", *(f"    {redact(line)}" for line in problems),
                      sep="\n")
            print("The last lines of Modal's log:", *(f"    {redact(line)}" for line in self.tail[-15:]), sep="\n")
            print(f"The whole log is in {self.path}.", flush=True)


def call(run, *request):
    """Run the installer. Modal can refuse the first calls in an environment that is only seconds old."""
    for wait in (3, 6, 12):
        try:
            return run.remote(*request)
        except modal.exception.PermissionDeniedError:
            time.sleep(wait)
    return run.remote(*request)


def submit(app, run, args, conf, timings, start, release):
    record = conf / (APP + ".json")
    with ModalLog(conf / f"{args.command}.log", start, args.verbose) as log, contextlib.ExitStack() as stack:
        log.say("Uploading the sources and building the installer")
        then = time.monotonic()
        stack.enter_context(app.run(environment_name=args.env))
        timings["image_s"] = round(time.monotonic() - then, 4)
        log.say({"tokens": "Retrieving the installation record", "build": "Checking the release"}.get(
            args.command, "Starting the installer"))
        then = time.monotonic()
        options = ["--app", APP] if args.command == "tokens" else install_options(args)
        pending = None
        # Modal replays the original input after preemption. Create the
        # request identity here, outside the preemptible container.
        if args.command in ("install", "tokens"):
            pending, request = request_id(conf)
            options.extend(("--installer-request", request))
        # A forced rebuild also rebuilds the images that the installer deploys.
        settings = {"MODAL_IMAGE_BUILDER_VERSION": BUILDER}
        for name in ("MODAL_FORCE_BUILD", PUBLISH_ENV):
            if os.environ.get(name):
                settings[name] = os.environ[name]
        try:
            result = call(run, args.env, args.command, options, args.kernelbox_only, release, settings)
        except RuntimeError:
            # The installer itself ended, and released its lock. An interrupted one is resumed by its name.
            if pending:
                pending.unlink(missing_ok=True)
            raise
        if pending:
            pending.unlink(missing_ok=True)
        take_times(result, timings)
        # An interrupted first install can leave the apps deployed without a local record.
        if need_tokens(record, result):
            recovery = ["--app", APP, "--installer-request", uuid.uuid4().hex]
            result = call(run, args.env, "tokens", recovery, args.kernelbox_only, release)
            result.pop("_timing", None)
        timings["request_s"] = round(time.monotonic() - then, 4)
        return result


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__,
        epilog="Without a command, install or update everything and print a link that signs you in. "
               "open prints a new link. stop keeps your projects, and restart brings everything back. "
               "info lists the addresses, verify checks the services without a GPU, and tokens recovers a lost "
               "record. check and gpus run locally. build creates an installer image on Modal and can incur charges.")
    parser.add_argument("command", nargs="?", default="install", help="default action is to install or update",
                        choices=("install", "open", "stop", "restart", "info", "verify", "check", "gpus", "tokens",
                                 "build", "login", "idle"))
    parser.add_argument("minutes", nargs="?", type=int, help=f"idle only. How many minutes, 1 to {MAX_IDLE_MIN}")
    parser.add_argument("--verbose", action="store_true", help="show all Modal image and deployment logs")
    parser.add_argument("--copy-owner", action="store_true", help="info only. Copy the owner token to the clipboard")
    parser.add_argument("--timing", action="store_true", help="print a JSON timing report on stderr")
    parser.add_argument("--kernelbox-only", action="store_true",
                        help="install just KernelBox MCP and its on-demand GPU workers")
    parser.add_argument("--source", action="store_true",
                        help="build every image from this checkout even when it is a published release")
    parser.add_argument("--env", help=f"dedicated Modal environment ({APP}, or {BOX_ENV} for --kernelbox-only)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gpu", help="GPU type for runs, such as L4 or RTX-PRO-6000")
    group.add_argument("--cpu-only", action="store_true", help="omit GPU workers")
    parser.add_argument("--worker-snapshots", action=argparse.BooleanOptionalAction, default=None,
                        help="reuse GPU workers' CPU imports on cold starts (default on for new installations)")
    parser.add_argument("--rotate-tokens", choices=("all", "owner", "agents"),
                        help="replace these tokens of an installation as it updates, see SECURITY.md")
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "idle" and args.kernelbox_only:
        parser.error("idle sets how long the IDE stays up. KernelBox alone has none.")
    if args.minutes is not None and (args.command != "idle" or not 1 <= args.minutes <= MAX_IDLE_MIN):
        parser.error(f"give idle a number of minutes from 1 to {MAX_IDLE_MIN}, such as idle 10")
    if args.rotate_tokens and args.command != "install":
        parser.error("--rotate-tokens replaces tokens as an installation updates. Omit the command.")
    if args.cpu_only and args.kernelbox_only:
        parser.error("--kernelbox-only requires GPU workers. Omit --cpu-only.")
    default = BOX_ENV if args.kernelbox_only else APP
    if args.env is None:
        args.env = default
    suffix = (" --kernelbox-only" if args.kernelbox_only else "") + (
        f" --env {args.env}" if args.env != default else "")
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,39}", args.env) or args.env in ("main", "default", "production"):
        parser.error("use a dedicated lower-case environment name")
    if args.copy_owner and (args.command != "info" or args.kernelbox_only):
        parser.error("--copy-owner goes with info, for an installation with the studio.")
    if args.command not in ("install", "check") and (args.gpu is not None or args.cpu_only
                                      or args.worker_snapshots is not None):
        parser.error("Worker options configure an installation. Omit them for other commands.")
    if args.rotate_tokens == "owner" and args.kernelbox_only:
        parser.error("A KernelBox-only installation has no owner token. Use --rotate-tokens agents.")
    timings = {}
    ok = False
    try:
        run_command(args, suffix, start, timings)
        ok = True
    except SystemExit as exc:
        ok = exc.code in (None, 0)
        raise
    finally:
        if args.timing:
            report = dict(command=args.command, kernelbox_only=args.kernelbox_only, ok=ok,
                          total_s=round(time.monotonic() - start, 4), **timings)
            print(json.dumps(report, sort_keys=True, allow_nan=False), file=sys.stderr)


def run_command(args, suffix, start, timings):
    args.restart = args.command == "restart"
    if args.restart:                 # an update, whose deploy replaces the running containers
        args.command = "install"
    os.environ["MODAL_ENVIRONMENT"] = args.env
    if args.command == "login":
        return login()
    if args.command not in ("info", "verify", "stop", "open", "idle"):
        then = time.monotonic()
        commit, epoch, items = snapshot()
        timings["checkout_s"] = round(time.monotonic() - then, 4)
        cards = None
        if args.command == "gpus" or args.gpu is not None:
            catalog = json.loads(git("show", commit + ":" + CATALOG))
            cards = available_gpus(json.loads(git("show", commit + ":DISTRIBUTION.json")), catalog)
            if args.command == "gpus":
                rates = {row["gpu_type"]: row["price_per_hour_usd"] for row in catalog["gpus"]}
                print(f"GPU-only estimates in USD from modal.com/pricing on {catalog['rates_as_of']}.")
                print("Availability depends on your workspace. CPU, memory and storage cost extra.")
                print(f"{'GPU':16}{'Target':12}{'Per hour':>10}{'Per minute':>14}")
                for name, arch in cards.items():
                    print(f"{name:16}{arch:12}{rates[name]:>10.4f}{rates[name] / 60:>14.5f}")
                return
            args.gpu = select_gpu(cards, args.gpu)
    if args.command not in ("gpus", "check"):
        try:
            account.check_token()
        except account.Refused:
            sign_in()
    if args.command == "stop":
        dedicated_environment(args)
        stop_apps(args)
        print(f"Your projects and tokens are kept. To start again, run uv run deploy.py{suffix}. To delete everything "
              f"for good, download your work first, then delete the Modal environment {args.env}.")
        return
    if args.command in ("info", "verify", "open", "idle"):
        # A copied record may describe an entirely different service. Check
        # its mode before handing any endpoint to the verification client.
        record = dedicated_environment(args) / (APP + ".json")
        try:
            data = json.loads(record.read_bytes())
            if (not isinstance(data, dict) or data.get("app") != APP or not account.complete(data)
                    or data.get("kernelbox_only", False) is not args.kernelbox_only):
                raise ValueError
        except (ValueError, OSError):
            raise SystemExit("Missing, incomplete or mismatched installation record. "
                             f"Restore it with uv run deploy.py{suffix} tokens.") from None
        if args.command == "open":
            if args.kernelbox_only:
                raise SystemExit("KernelBox alone has no web page to open. Connect your agent with "
                                 f"uv run cx.py{suffix} config.")
            raise SystemExit(0 if show_sign_in(data, suffix) else 1)
        if args.command == "idle":
            return set_idle(data, args.minutes, suffix)
        if args.command == "info":
            show_links(record, data)
            if args.copy_owner:
                copy_owner(data)
            return
        uv = shutil.which("uv")
        if not uv:
            raise SystemExit(f"Run uv run deploy.py{suffix} verify to load the client dependencies.")
        then = time.monotonic()
        result = subprocess.run([uv, "run", ROOT / "scripts/check_install.py", record], cwd=ROOT)
        timings["verify_s"] = round(time.monotonic() - then, 4)
        raise SystemExit(result.returncode)
    with tempfile.TemporaryDirectory(prefix="cudaexplorer-") as tmp:
        published = None
        if args.command == "tokens":
            image = record_installer(Path(tmp) / "helpers", commit)
        else:
            published, why = published_release(commit, items, args)
            items = deployment_files(items, kernelbox_only=args.kernelbox_only)
            if args.command in ("check", "install"):
                name = "KernelBox MCP" if args.kernelbox_only else "CUDA Explorer"
                first, again = SOURCE_MINUTES[name]
                if published:
                    print("This checkout installs the published images of its release." if args.command == "check"
                          else "Installing the published images of this checkout's release, which usually takes 2 to 3 minutes.")
                else:
                    print(f"{'This checkout builds' if args.command == 'check' else 'Building'} every image from "
                          f"source in your Modal workspace: {why}. The first build there usually takes about "
                          f"{first} minutes, and a rebuild after an edit {again} minutes.")
                    if not args.source:
                        print(RELEASE_HINT)
                note = published and seed_note(args, cards, json.loads(git("show", f"{commit}:{RELEASE_RECORDS[1]}")).get("seed_arch"))
                if note:
                    print(note)
            if published and args.command != "check":
                # The images are pulled: the scheduler tables travel in them, not in the installer.
                items = {name: entry for name, entry in items.items() if layer(name) in PUBLISHED_LAYERS}
            with timed(f"Packing {len(items):,} tracked files at {commit[:12]}", timings, "pack_s"):
                archives = snapshot_archives(Path(tmp), items)
            if args.verbose or args.timing or args.command == "check":
                layers = timings["layers"] = {}
                for key, path in archives.items():
                    files = path.rglob("*") if path.is_dir() else [path]
                    sizes = [p.stat().st_size for p in files if p.is_file()]
                    layers[key] = dict(source_files=sum(layer(name) == key for name in items),
                                       payload_bytes=sum(sizes), payload_files=len(sizes))
                    if args.verbose:
                        detail = f" across {len(sizes)} files" if len(sizes) > 1 else ""
                        print(f"  {key:<12}{sum(sizes) / 2**20:8.2f} MiB{detail}")
            if args.command == "check":
                size = sum(entry["payload_bytes"] for entry in layers.values()) / 2**20
                print(f"Packed {size:.1f} MiB before any upload reuse. No Modal resources were created.")
                return
            image = (published_installer(archives) if published
                     else installer(archives, studio=not args.kernelbox_only))
        then = time.monotonic()
        conf = dedicated_environment(args)
        timings["environment_s"] = round(time.monotonic() - then, 4)
        if args.command == "install":
            name = "KernelBox MCP" if args.kernelbox_only else "CUDA Explorer"
            print(f"{'Updating' if (conf / (APP + '.json')).exists() else 'Installing'} {name} "
                  f"in Modal environment {args.env}.")
        app = modal.App("cudaexplorer-installer", include_source=False)
        run = app.function(image=image, timeout=3600, cpu=2, memory=4096, serialized=True)(bootstrap)
        if args.cpu_only:
            print("CPU-only mode leaves any existing worker apps in this environment unchanged.", flush=True)
        if args.rotate_tokens:
            (conf / ROTATING).touch()
        release = None if args.command == "tokens" else (commit, epoch, published)
        try:
            if args.command == "install" and not args.kernelbox_only:
                then = time.monotonic()
                prepare_storage(args.env)
                timings["storage_s"] = round(time.monotonic() - then, 4)
            result = submit(app, run, args, conf, timings, start, release)
        except KeyboardInterrupt:
            raise SystemExit("\nStopped. Run the same command again to resume.") from None
        except Exception as exc:
            if args.verbose:
                if published:
                    print(f"{SOURCE_HINT} {source_command()}", file=sys.stderr, flush=True)
                raise
            detail = redact((str(exc).strip().splitlines() or [""])[0])[:300]
            raise SystemExit(
                f"Modal could not complete the request ({type(exc).__name__}"
                + (f": {detail}" if detail else "") + "). Fix the cause and run the same command again."
                + (f" The tokens may be replaced already: fetch them with uv run deploy.py{suffix} tokens."
                   if args.rotate_tokens else "")
                + (f" If the installation is stopped, uv run deploy.py restart{suffix} starts it and fetches the tokens."
                   if args.command == "tokens" else "")
                + (f"\n{SOURCE_HINT} {source_command()}" if published else "")
            ) from None
        if args.command == "build":
            if result.get("built") != commit:
                raise SystemExit("Modal built a different commit.")
            print("The installer image built successfully. No application was deployed.")
            return
        path = Path(tmp) / "result.json"
        path.write_text(json.dumps(result))
        try:
            dest, data = account.keep_tokens(path, APP, conf)
        except account.Refused as exc:
            raise SystemExit(f"{exc}. If the installation is stopped, uv run deploy.py restart{suffix} starts it "
                             "and fetches them.") from None
        data = json.loads(dest.read_bytes())         # an update answers without the tokens it kept
        (conf / ROTATING).unlink(missing_ok=True)
        if args.command == "tokens" or args.restart:
            binding = {"app": APP, "workspace": account.workspace_name(), "environment": args.env}
            account.write_private(conf / "installation.json", json.dumps(
                binding | ({"kernelbox_only": True} if args.kernelbox_only else {})))
        if args.rotate_tokens:
            print(f"Replaced the {args.rotate_tokens} tokens. Update other computers as SECURITY.md describes.")
        name = "KernelBox MCP" if args.kernelbox_only else "CUDA Explorer"
        if args.command == "tokens":
            show_links(dest, data)
            return
        print(f"\n{name} is ready, after {time.monotonic() - start:.0f} s.")
        if not args.kernelbox_only:
            show_sign_in(data, suffix)
        show_commands(args, suffix)


if __name__ == "__main__":
    try:
        main()
    except account.Refused as exc:
        raise SystemExit(str(exc)) from None
