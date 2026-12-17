"""Build the native tools of a CUDA Explorer installation, on Linux x86-64 or an Apple silicon Mac."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tempfile

from rsi_core.io import atomic_path, atomic_write_json


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "studio/kernelbox/build/modal-bins"
RUST = "1.93.1"
MUSL = "x86_64-unknown-linux-musl"
GNU = "x86_64-unknown-linux-gnu"
ZIG = "0.13.0"
# xz_url and xz_hash from https://static.rust-lang.org/dist/channel-rust-1.93.1.toml
# The standalone components omit the full distribution's docs and other tools.
RUST_DIST = "https://static.rust-lang.org/dist/2026-02-12"
# Zig's release as the Zig project publishes it on PyPI. Every file of the wheel's ziglang/ is
# byte-identical to zig-linux-x86_64-0.13.0.tar.xz from ziglang.org, which lacks only
# doc/langref.html here. ziglang.org often took minutes from Modal; PyPI takes seconds.
ZIG_WHEEL = ("https://files.pythonhosted.org/packages/0c/b7/ecfdce6368cc3664d301f7f52db4fe1004aa7da7a12c4a9bf1de534ff6ab/"
             f"ziglang-{ZIG}-py3-none-manylinux_2_12_x86_64.manylinux2010_x86_64.musllinux_1_1_x86_64.whl")
DOWNLOADS = (
    (f"rustc-{RUST}-{GNU}", f"{RUST_DIST}/rustc-{RUST}-{GNU}.tar.xz",
     "b9db2636f5a101c4cdaf46a26f8a0c8e4b5767ecdb02ae9c7ccc3ead577732bc"),
    (f"zig-{ZIG}", ZIG_WHEEL,
     "3ce0c9f16547e5d61b32e0d226926e9a2552ef4b91fccf7ab5ea1a623a77824b"),
    (f"rust-std-{RUST}-{MUSL}", f"{RUST_DIST}/rust-std-{RUST}-{MUSL}.tar.xz",
     "24a9592c81c3def623f9e33e90f8f5bacefbffdd59d87f52da542fd6f4b252df"),
    (f"rust-std-{RUST}-{GNU}", f"{RUST_DIST}/rust-std-{RUST}-{GNU}.tar.xz",
     "82c4e41268f1741e4eb68796aeb6ca5042406ae858dd56144155c4ef8d87d8b6"),
    (f"cargo-{RUST}-{GNU}", f"{RUST_DIST}/cargo-{RUST}-{GNU}.tar.xz",
     "dbf12e8fd2a245a6bdd9f6c8df267cb2c25b0c56866ee91d8321337df0a00ddb"),
)
# A Mac builds the same sources for itself with the same Rust release, from the same channel file.
# Its assembler cannot be the pinned Linux build, so it needs no Zig.
MAC = "aarch64-apple-darwin"
MAC_DOWNLOADS = (
    (f"rustc-{RUST}-{MAC}", f"{RUST_DIST}/rustc-{RUST}-{MAC}.tar.xz",
     "d103a0ee04c121b30cf061c7ad1456daaebd7ff0a7ea5fdb64acf92d86cb25fd"),
    (f"rust-std-{RUST}-{MAC}", f"{RUST_DIST}/rust-std-{RUST}-{MAC}.tar.xz",
     "dd278e6eb993ddffb190442ca11ed1e118c1edaf04114910e3c8c652f6423f65"),
    (f"cargo-{RUST}-{MAC}", f"{RUST_DIST}/cargo-{RUST}-{MAC}.tar.xz",
     "ecd50b093656061366c5af1184af10d883f21bddb482a9c2142fe860c0f671b2"),
)
MACOS = (platform.system(), platform.machine()) == ("Darwin", "arm64")
LIBRARY = ".dylib" if MACOS else ".so"
REPIN = ("If you changed the assembler, run uv run scripts/repin_assembler.py on Linux x86-64 and commit what "
         "it updates. See docs/development.md#pin-a-changed-assembler.")
# Both deployment modes build KernelBox. Its CPU router also needs libsassrw.
# The studio reuses these libraries and builds the rest of native_libs.py.
WORKER = ("core/native/idwalk", "studio/kernelscope/native/tracedec", "sass-isa/native/regflow",
          "sass-isa/native/sassrw")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def command(*cmd, cwd=ROOT, verbose=False):
    output = {} if verbose else {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}
    proc = subprocess.run(cmd, cwd=cwd, **output)
    if proc.returncode:
        if proc.stdout:
            print(proc.stdout.decode(errors="replace").rstrip(), file=sys.stderr)
        raise SystemExit(f"{Path(cmd[0]).name} stopped with exit code {proc.returncode}. See the messages above.")


def toolchain(tmp, run, pool=None):
    def unpack(download):
        import time
        import zipfile
        stem, url, expected = download
        print(f"Fetching {stem}…", flush=True)
        file = tmp / url.rsplit("/", 1)[1]
        start = time.monotonic()
        run("curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3",
            "--proto", "=https", "--output", file, url)
        fetched = time.monotonic()
        if sha(file) != expected:
            raise SystemExit(f"Wrong SHA-256 digest for {file.name}")
        if file.suffix == ".whl":
            with zipfile.ZipFile(file) as wheel:
                for member in wheel.infolist():
                    if member.filename.startswith("ziglang/"):
                        Path(wheel.extract(member, tmp)).chmod((member.external_attr >> 16) & 0o777 or 0o644)
        else:
            run("tar", "xJf", file, "-C", tmp)
        print(f"Fetched {stem} ({file.stat().st_size / 2**20:.0f} MiB) in {fetched - start:.1f} s "
              f"and unpacked it in {time.monotonic() - fetched:.1f} s.", flush=True)
        file.unlink()
        if stem.startswith("zig-"):
            return "zig", tmp / "ziglang"
        root = tmp / stem
        component = (root / "components").read_text().strip()
        return component, root / component

    # These archives each contain one component. Build a temporary sysroot
    # after all hashes pass. Renames avoid copying the compiler and libraries
    # a second time or installing anything on the host.
    downloads, targets = (MAC_DOWNLOADS, (MAC,)) if MACOS else (DOWNLOADS, (GNU, MUSL))
    parts = dict(pool.map(unpack, downloads) if pool else map(unpack, downloads))
    path = tmp / "rust"
    parts["rustc"].rename(path)
    (parts["cargo"] / "bin/cargo").rename(path / "bin/cargo")
    for target in targets:
        folder = path / "lib/rustlib" / target
        folder.mkdir(exist_ok=True)
        (parts["rust-std-" + target] / "lib/rustlib" / target / "lib").rename(folder / "lib")
    os.environ.update(PATH=str(path / "bin") + os.pathsep + os.environ["PATH"],
                      CARGO_HOME=str(tmp / "cargo"), RUSTUP_HOME=str(tmp / "rustup"))
    if "zig" in parts:
        os.environ.update(ZIG=str(parts["zig"] / "zig"), ZIG_GLOBAL_CACHE_DIR=str(tmp / "zig-cache"))


def install(src, dest):
    """Use a fresh inode so another local serve can keep its current libraries mapped."""
    with atomic_path(dest, mkdir=True, mode=stat.S_IMODE(src.stat().st_mode)) as staged:
        shutil.copyfile(src, staged)


def assembler(tmp, target, run):
    print("Building the SASS assembler…", flush=True)
    if MACOS:
        # The pinned static build is Linux only. A Mac builds the same sources with Cargo's
        # release profile, as make sass-native does, so its digest is not the pinned one.
        run("cargo", "build", "--release", "--locked", "--bin", "sass", "--target-dir", target,
            cwd=ROOT / "sass-isa/regen-rs")
        return install(target / "release/sass", TOOLS / "sass")
    run(ROOT / "scripts/build_assembler.sh", ROOT / "scripts/regen_build_static.sh",
        ROOT / "sass-isa/regen-rs", tmp / "sass", target, tmp / "stripped")
    install(tmp / "stripped", TOOLS / "sass")


def library(tmp, folder, name, package="-", *, verbose=False):
    print(f"Building {name}…", flush=True)
    flags = ["-p", package] if package != "-" else []
    # This directory belongs to one build. Serialized library builds can
    # share the compiled dependencies of their independent Cargo workspaces.
    target = tmp / "libs"
    command("cargo", "build", "--release", "--locked", "--target-dir", target, *flags,
            cwd=ROOT / folder, verbose=verbose)
    install(target / "release" / name, ROOT / folder / "target/release" / name)


def studio_libraries(tmp, *, verbose=False, pool=None):
    """Keep the long scheduler build independent on the larger image builder."""
    manifest = subprocess.check_output([sys.executable, ROOT / "scripts/native_libs.py", "--list"],
                                       cwd=ROOT, text=True)
    groups = {}
    for line in manifest.splitlines():
        folder, stem, package, _ = line.split()
        if folder not in WORKER:
            # Cargo locks an entire target directory. Group small crates to
            # reuse dependencies and give the scheduler a separate target.
            group = ("scheduler" if package == "sass-sched-ffi" else "studio") if pool else ""
            groups.setdefault(group, []).append((folder, "lib" + stem + LIBRARY, package))

    def build(group, targets):
        for target in targets:
            library(tmp / group, *target, verbose=verbose)

    if pool:
        return [pool.submit(build, group, targets) for group, targets in groups.items()]
    if groups:
        build("", groups[""])
    return []


def source_files(folders, scripts):
    """{path from the repo: sha256} of the source tree on disk, including uncommitted changes and Cargo inputs."""
    inputs = {ROOT / "scripts" / name for name in scripts}
    for folder in folders:
        base = ROOT / folder
        if not (base / "Cargo.toml").is_file():
            raise SystemExit(f"Missing Cargo manifest in {folder}.")
        for parent, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in ("target", ".git", "__pycache__")]
            # The parser guides share a directory with Cargo.toml. They are
            # never embedded by the native crates, and can change separately.
            inputs.update(Path(parent) / f for f in files if not f.startswith(".") and not f.endswith(".md"))
    return {str(p.relative_to(ROOT)): sha(p) for p in inputs}


def source_key(folders, scripts):
    """Hash the source tree on disk, including uncommitted changes and Cargo inputs."""
    return hashlib.sha256(json.dumps(source_files(folders, scripts), sort_keys=True).encode()).hexdigest()


def _changes(stored, files, outs):
    """(outputs, sources) that differ from a stamp ``stored`` of an earlier verified build: each a set of paths from
    the repo, or None when the stamp cannot say (another set of outputs, or changed sources in a stamp that kept
    only their key)."""
    if not isinstance(stored, dict) or not isinstance(stored.get("outputs"), dict) \
            or set(stored["outputs"]) != set(outs):
        return None
    changed_outputs = {p for p, digest in outs.items() if stored["outputs"][p] != digest}
    before = stored.get("files")
    if stored.get("inputs") == hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest():
        return changed_outputs, set()
    if not isinstance(before, dict):
        return None
    return changed_outputs, {p for p in set(files) | set(before) if files.get(p) != before.get(p)}


@contextmanager
def local_build(name, folders, scripts, outputs, tag, force=False, prove=None):
    """Serialize first starts. Remember a verified set only if its inputs stayed unchanged.
    ``tag`` is the pinned assembler's digest, or None on a Mac, whose assembler has no pin.

    A developer's own build (make timing-native, or the test runner's cargo test --release) replaces a library
    and leaves the stamp behind. ``prove(outputs, sources)``, given the outputs and the sources that differ from the
    stamp, answers True only when each difference is a library's own, rebuilt from the sources on disk and proven so
    as its loader proves it (scripts/serve.py prove_libraries). Then nothing is built and the stamp is refreshed,
    so the stamp is a cache of that proof; any other difference, or a proof that fails, builds as before."""
    import fcntl

    folder = ROOT / ".local"
    folder.mkdir(mode=0o700, exist_ok=True)
    stamp = folder / f"{name}.json"

    def generation(files):
        return {"inputs": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                "files": files, "outputs": {str(p.relative_to(ROOT)): sha(p) for p in outputs}}

    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        files = source_files(folders, scripts)
        now, valid = None, False
        try:
            now = generation(files)
            stored = json.loads(stamp.read_bytes())
            pinned = tag in (None, sha(TOOLS / "sass"))
            valid = not force and pinned and stored.get("inputs") == now["inputs"] \
                and stored.get("outputs") == now["outputs"]
            if valid and stored.get("files") != files:
                # a stamp written before the files were kept: keep them now, so a later edit can be proven
                atomic_write_json(stamp, now, sort_keys=True, newline=True, mode=0o600)
            if not valid and not force and pinned and prove is not None:
                changes = _changes(stored, files, now["outputs"])
                if changes is not None and prove(*changes):
                    atomic_write_json(stamp, now, sort_keys=True, newline=True, mode=0o600)
                    valid = True
        except (OSError, ValueError):
            valid = False
        yield not valid
        if not valid:
            if tag not in (None, sha(TOOLS / "sass")):
                raise SystemExit("The assembler differs from this release's verified build. " + REPIN)
            if files != source_files(folders, scripts):
                raise SystemExit("The sources changed during the build. Run the command again.")
            atomic_write_json(stamp, generation(files), sort_keys=True, newline=True, mode=0o600)


def native(tmp, installed, *, verbose=False, pool=None, studio=False, parallel_studio=False):
    run = partial(command, verbose=verbose)
    if not MACOS and (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit("Use the Modal installer to build the Linux tools on a remote CPU.")
    if not installed:
        toolchain(tmp, run, pool)
    os.environ.setdefault("CARGO_BUILD_JOBS", "4")
    if MACOS:
        # Cargo strips release builds with Apple's strip, which leaves some of these dylibs
        # unloadable on macOS 27 ("mis-aligned LINKEDIT string pool").
        os.environ.setdefault("CARGO_PROFILE_RELEASE_STRIP", "none")
    TOOLS.mkdir(parents=True, exist_ok=True)
    target = tmp / "build"
    # The assembler and the worker tools use independent Cargo targets.
    # The large image builder can run the studio groups at the same time.
    job = pool.submit(assembler, tmp, target, run) if pool else None
    if job is None:
        assembler(tmp, target, run)
    pending = studio_libraries(tmp, verbose=verbose, pool=pool) if parallel_studio and studio else []
    for folder in ("cudaparsers", *WORKER):
        if job and job.done():
            job.result()
        cuda = folder == "cudaparsers"
        label = "cuda-edit" if cuda else f"lib{Path(folder).name}{LIBRARY}"
        print(f"Building {label}…", flush=True)
        flags = ["--bin", "cuda-edit"] if cuda else []
        dest = tmp / "libs"
        run("cargo", "build", "--locked", "--release", "--target-dir", dest, *flags, cwd=ROOT / folder)
        if cuda:
            install(dest / "release/cuda-edit", TOOLS / "cuda-edit")
            install(ROOT / "cudaparsers/LICENSE", TOOLS / "cuda-edit.LICENSE")
        else:
            name = f"lib{Path(folder).name}{LIBRARY}"
            lib = ROOT / folder / "target/release"
            lib.mkdir(parents=True, exist_ok=True)
            install(dest / "release" / name, lib / name)
    for group in pending:
        group.result()
    if studio and not parallel_studio:
        studio_libraries(tmp, verbose=verbose)
    if job:
        job.result()
    print("Built the assembler, cubin editor and native libraries.", flush=True)


def stamp(commit, built):
    from kernelbox import modal_bins, release_bins

    info = json.loads((ROOT / "DISTRIBUTION.json").read_text())
    actual = sha(TOOLS / "sass")
    if actual != info["assembler_sha256"]:
        raise SystemExit(f"Assembler SHA-256 {actual} differs from the verified {info['assembler_sha256']}. "
                         + REPIN)
    binaries = {}
    for name in modal_bins.NAMES:
        digest = sha(TOOLS / name)
        record = (modal_bins.PIN["sass"] if name == "sass" else {"release": commit, "sha256": digest})
        binaries[name] = {"record": record, "sha256": digest, "size": (TOOLS / name).stat().st_size}
    manifest = {"schema": modal_bins.SCHEMA, "engine": modal_bins.PIN["sass"]["engine"],
                "commit": commit, "binaries": binaries}
    (TOOLS / modal_bins.MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    release_bins.load()
    stamp = {"commit": commit, "built": datetime.fromtimestamp(built, timezone.utc).isoformat(),
             "arches": info["architectures"], "release_grade": False,
             "cuda_edit_sha256": binaries["cuda-edit"]["sha256"]}
    (ROOT / "INSTALLER.json").write_text(json.dumps(stamp, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--parallel", action="store_true", help="overlap independent downloads and builds")
    parser.add_argument("--studio", action="store_true", help="include the studio libraries in a native build")
    parser.add_argument("--installed-toolchain", action="store_true")
    parser.add_argument("--stamp", nargs=2, metavar=("COMMIT", "TIMESTAMP"))
    args = parser.parse_args()
    if not (args.native or args.stamp):
        parser.error("choose --native or --stamp")
    if args.studio and not args.native:
        parser.error("--studio needs --native")
    if args.native:
        from concurrent.futures import ThreadPoolExecutor

        with tempfile.TemporaryDirectory(prefix="cudaexplorer-") as tmp, ThreadPoolExecutor(3) as pool:
            native(Path(tmp), args.installed_toolchain, verbose=True, pool=pool if args.parallel else None,
                   studio=args.studio, parallel_studio=args.parallel)
    if args.stamp:
        stamp(args.stamp[0], int(args.stamp[1]))


if __name__ == "__main__":
    main()
