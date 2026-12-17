#!/usr/bin/env python3
"""Build the self-host bundle, the OCI image `install.sh` installs (docs/self-hosting.md, "Build a bundle").

The image holds our own code and data, and the open-source natives and libraries that THIRD_PARTY_NOTICES.md
names (zstd among them), one gzip layer per part, so an upgrade downloads only
the parts that changed. Each layer's descriptor names its part (annotation LAYER_KEY):

  tree    repo/: one commit's files, filtered by the studio image's own rules (app.py
          _repo_ignore), as bundle_tree.py exports them, all but the schemas and the scheduler; and the list of
          the commit's page files, which the preview's builder checks replies against on a
          release, whose tree has no .git (stage_page_list)
  schemas repo/sass-isa/schemas/: two thirds of the tree's bytes, which rarely change, so an
          upgrade fetches them only when they did
  bin     bin/sass (the static assembler that scripts/build_runtime.py --native builds, checked against
          kernelbox.modal_bins.PIN), and the natives built for old glibc (natives.py):
          bin/ for the programs, repo/<their build path> for the libraries and the worker, and
          bin/cuda-edit.LICENSE, cudaparsers' Apache 2.0 text
  sched   sched/: the tree's scheduler tables (scheduler/), checked and stamped by bundle_pins.py
          --check --stamp
  stubs   stubs/: KernelBox's prebuilt torch stubs (_torch_stubs export), for GPU installs only
  lock    lock/: the hashed Python sets for the studio and NVIDIA's wheel pins, conda-forge's gcc
          for hosts without one (gcc.lock), and BUNDLE.json

No NVIDIA tool ships: the installer fetches nvcc, nvdisasm and the rest from NVIDIA's wheels.

    studio/cloud/selfhost/build_bundle.py --rev HEAD --out DIR [--natives TAR | --host-natives]
        [--stubs DIR] [--push ghcr.io/<owner>/cudaexplorer-bundle]

--out gets an OCI image layout (oci-layout, index.json, blobs/), which `crane push DIR REF` pushes
and the installer also reads straight from a directory. --host-natives takes this checkout's own
native builds instead of natives.py's, which only a box with a new glibc can run (a test only;
BUNDLE.json says so).
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLOUD = HERE.parent
sys.path.insert(0, str(CLOUD))
import bundle_tree as bt                         # noqa: E402  (the same unit)
import preview_build                             # noqa: E402  (the list of a release's page files)

REPO = bt.REPO
if str(REPO / "core") not in sys.path:
    sys.path.insert(0, str(REPO / "core"))
from rsi_core.io import atomic_path, atomic_write_text, is_temp_name, sweep_temps  # noqa: E402

LAYER_KEY = "org.kernelgod.layer"
FORMAT = "kernelgod-bundle@2"              # installer.py:FORMATS; @2 has the schemas layer
FORMAT_V1 = "kernelgod-bundle@1"           # the schemas in the tree layer, for a --rev tree that reads only it
PART_AGE_S = 3600                          # a cache .part this old is a crashed build's, not one in progress
ARCHES = "sm_75,sm_80,sm_89,sm_90a,sm_100a,sm_103a,sm_120a"
# Every layer entry carries this one time, never the commit's, so a part that did not change keeps
# its digest from one commit to the next: the push sends only new blobs, and the installer's
# digest-keyed cache fetches only the layers that changed. The sched files get it before they are
# stamped, because the stamp binds each file's size and mtime: an install then extracts them with
# the stamped times, and a serve reads the stamp instead of hashing the slices at every start.
LAYER_MTIME = 1767225600                         # 2026-01-01T00:00:00Z
# where each native lands in a release: programs in bin/, the rest where the tree looks for them.
# The KernelBox worker sits in bin/ too: its DT_RPATH is $ORIGIN/../cuda/lib64, which finds the
# release's NVRTC only from there, and kernelbox/_runtime_paths.py:_find_worker_daemon finds it
# on PATH (rel/bin is on the children's PATH) when the build path holds none
NATIVES = {
    "cuda-edit": "bin/cuda-edit",
    "zstd": "bin/zstd",
    "libcfgwalk.so": "repo/sass-isa/native/cfgwalk/target/release/libcfgwalk.so",
    "libstallwalk.so": "repo/sass-isa/native/stallwalk/target/release/libstallwalk.so",
    "libtracedec.so": "repo/studio/kernelscope/native/tracedec/target/release/libtracedec.so",
    "libidwalk.so": "repo/core/native/idwalk/target/release/libidwalk.so",
    "libregflow.so": "repo/sass-isa/native/regflow/target/release/libregflow.so",
    "libcudaparsers_ffi.so": "repo/cudaparsers/ffi/target/release/libcudaparsers_ffi.so",
    "libsassrw.so": "repo/sass-isa/native/sassrw/target/release/libsassrw.so",
    "libviewerstore.so": "repo/sass-isa/native/viewerstore/target/release/libviewerstore.so",
    "libtiming.so": "repo/sass-isa/native/timing/target/release/libtiming.so",
    "libsass_sched_rs.so": "repo/sass-isa/sched_rs/target/release/libsass_sched_rs.so",
    "nvfs.so": "repo/core/native/nvdisasm_forkserver/nvfs.so",
    "nvdisasm_warm": "repo/core/native/nvdisasm_forkserver/nvdisasm_warm",
    "libkbox_seedmix.so": "repo/studio/kerneltools/build/lib/libkbox_seedmix.so",
    "kbox_worker_daemon": "bin/kbox_worker_daemon",
    "kbox": "repo/studio/kernelbox/build/tools/kbox",
    # the gateway in Rust (studio/gateway), which an operator can install beside proxy.py from a release's bin/
    "kg-edge": "bin/kg-edge",
}
# this checkout's own builds, for --host-natives
HOST_NATIVES = {
    "cuda-edit": "cudaparsers/target/release/cuda-edit",
    "libcfgwalk.so": "sass-isa/native/cfgwalk/target/release/libcfgwalk.so",
    "libstallwalk.so": "sass-isa/native/stallwalk/target/release/libstallwalk.so",
    "libtracedec.so": "studio/kernelscope/native/tracedec/target/release/libtracedec.so",
    "libidwalk.so": "core/native/idwalk/target/release/libidwalk.so",
    "libregflow.so": "sass-isa/native/regflow/target/release/libregflow.so",
    "libcudaparsers_ffi.so": "cudaparsers/ffi/target/release/libcudaparsers_ffi.so",
    "libsassrw.so": "sass-isa/native/sassrw/target/release/libsassrw.so",
    "libviewerstore.so": "sass-isa/native/viewerstore/target/release/libviewerstore.so",
    "libtiming.so": "sass-isa/native/timing/target/release/libtiming.so",
    "libsass_sched_rs.so": "sass-isa/sched_rs/target/release/libsass_sched_rs.so",
    "nvfs.so": "core/native/nvdisasm_forkserver/nvfs.so",
    "nvdisasm_warm": "core/native/nvdisasm_forkserver/nvdisasm_warm",
    "libkbox_seedmix.so": "studio/kerneltools/build/lib/libkbox_seedmix.so",
    "kbox_worker_daemon": "studio/kernelbox/build/tools/kbox_worker_daemon",
    "kbox": "studio/kernelbox/build/tools/kbox",
    "kg-edge": "studio/gateway/kg-edge/target/release/kg-edge",
}
# the natives a cpu-only install cannot do without
REQUIRED = ("cuda-edit",)
# the native libraries scripts/native_libs.py lists (--list), which a test holds this to. The Rust scheduler's is
# one of them: `make sched-rs-native` builds it, and the scheduler loads it while SASS_SCHED_RS is on.
# --host-natives refuses a checkout that has not built one, or whose build does not load with its stamp (host_natives),
# as natives_from_tar refuses a partial set
RUST_LIBS = ("libcfgwalk.so", "libstallwalk.so", "libtracedec.so", "libidwalk.so", "libregflow.so",
             "libcudaparsers_ffi.so", "libsassrw.so", "libviewerstore.so", "libtiming.so", "libsass_sched_rs.so")


def say(msg: str) -> None:
    print(f"[bundle] {msg}", flush=True)


def sha256(p: Path) -> str:
    return bt.sha256(p)


def glibc_needed(p: Path) -> "str | None":
    """The highest GLIBC_ symbol version an ELF file needs, or None (static, or not ELF)."""
    r = subprocess.run(["objdump", "-T", str(p)], capture_output=True, text=True)
    vers = set()
    for tok in r.stdout.split():
        tok = tok.strip("()")
        if tok.startswith("GLIBC_") and tok[6:7].isdigit():
            vers.add(tuple(int(x) for x in tok[6:].split(".") if x.isdigit()))
    return ".".join(map(str, max(vers))) if vers else None


def requirements(src: Path) -> list:
    """The studio's third-party set: scripts/venv_requirements.txt, which is the hosted studio's CPU image set
    (_app_image._requirements installs every line of it)."""
    out = []
    for line in (src / "scripts/venv_requirements.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def nvidia_pins(src: Path) -> list:
    """The shipped tree's NVIDIA pins (kerneltools.cuda_toolchain.pin_requirements): the compilers at
    rsi_core.toolkit.VERSION and nvdisasm, the ISA oracle, at its ORACLE_VERSION, as the hosted studio's images
    install them. A release's serve names the nvdisasm its lock installed as KG_ORACLE_BUILD (_kg_common.py:
    child_env). The child runs without the building shell's KG_ORACLE_BUILD and KG_TOOLKIT_EPOCH, so neither
    moves the lock off the tree's pins."""
    code = ("import json, sys; sys.path[:0] = sys.argv[1:]; from kerneltools import cuda_toolchain as t; "
            "print(json.dumps(t.pin_requirements()))")
    env = {k: v for k, v in os.environ.items() if k not in ("KG_ORACLE_BUILD", "KG_TOOLKIT_EPOCH")}
    return json.loads(bt.run([sys.executable, "-c", code, f"{src}/studio/kernelbox/python",
                              f"{src}/studio/kerneltools/python", f"{src}/core"], env=env).splitlines()[-1])


def lock(reqs: list, out: Path, *, no_deps: bool = False) -> None:
    """A hashed lock for glibc 2.28 hosts (manylinux_2_28), resolved by uv on this box."""
    inp = out.with_suffix(".in")
    inp.write_text("\n".join(reqs) + "\n")
    bt.run(["uv", "pip", "compile", str(inp), "--generate-hashes", "--quiet",
            "--python-version", bt.PY_MINOR, "--python-platform", "x86_64-manylinux_2_28",
            "--no-header", "--no-annotate", *(["--no-deps"] if no_deps else []), "-o", str(out)])
    inp.unlink()


# KernelBox's CUDA Python bindings and NVML, which a GPU install adds to the studio set. They are pinned here and
# not in scripts/venv_requirements.txt, because the hosted studio's CPU image installs every line of that file
# (_app_image._requirements) and needs none of them. cuda-python 13.4.1 requires cuda-bindings ~= 13.4.1 and
# cuda-core ~= 1.2.0, so it matches the studio set's cuda-bindings, and cuda.bindings 13.4 runs on every R580 or
# later driver, CUDA 13.5's included. nvidia-ml-py is the build the hosted GPU worker runs (modal_sandbox.py).
GPU_EXTRAS = {"cuda-python": "13.4.1", "cuda-core": "1.2.0", "nvidia-ml-py": "13.610.43"}
TORCH_INDEX = "https://download.pytorch.org/whl/{tag}/torch/"


def torch_wheel(pin: str) -> str:
    """``torch @ <url> --hash=sha256:<h>`` for a ``torch==X+cuNNN`` pin: the one cp312 manylinux
    x86_64 wheel on PyTorch's own index, so the rest of the lock still comes from PyPI alone."""
    import re
    import urllib.request
    ver = pin.split("==", 1)[1]
    tag = ver.split("+", 1)[1]
    with urllib.request.urlopen(TORCH_INDEX.format(tag=tag), timeout=60) as r:
        page = r.read().decode()
    name = re.escape(f"torch-{ver.replace('+', '%2B')}-cp{bt.PY_MINOR.replace('.', '')}-cp{bt.PY_MINOR.replace('.', '')}-manylinux")
    hits = re.findall(r'href="(https://[^"#]+/' + name + r'[^"#]*x86_64\.whl)#sha256=([0-9a-f]{64})"', page)
    if len(hits) != 1:
        sys.exit(f"[bundle] {len(hits)} wheels for {pin} on {TORCH_INDEX.format(tag=tag)}, not one")
    url, digest = hits[0]
    return f"torch @ {url} --hash=sha256:{digest}"


def gpu_lock(kept_file: Path, studio_txt: Path, out: Path) -> None:
    """The GPU install's set: the studio set, then the wheels torch keeps once its math libraries
    are stubbed (the stubs export's kept.txt) and KernelBox's GPU extras, each without its own
    dependencies, so nothing pulls the stripped wheels back in."""
    if not kept_file.is_file():
        sys.exit(f"[bundle] {kept_file} is missing: export the stubs with this tree's _torch_stubs.py")
    def norm(name: str) -> str:            # PEP 503: jinja2 and Jinja2, a_b and a-b are one name
        return name.strip().lower().replace("_", "-").replace(".", "-")
    have = {norm(line.split("==", 1)[0]): line.split("==", 1)[1].split()[0].rstrip("\\").strip()
            for line in studio_txt.read_text().splitlines()
            if "==" in line and not line.startswith((" ", "#"))}
    kept = [k.strip() for k in kept_file.read_text().splitlines() if k.strip()]
    torch = [k for k in kept if k.startswith("torch==")]
    if len(torch) != 1:
        sys.exit(f"[bundle] {kept_file} names {len(torch)} torch pins, not one")
    extra = [k for k in kept if k not in torch] + [f"{n}=={v}" for n, v in GPU_EXTRAS.items()]
    clash = [f"{k} (the studio set has {have[norm(k.split('==', 1)[0])]})" for k in extra
             if norm(k.split("==", 1)[0]) in have and have[norm(k.split("==", 1)[0])] != k.split("==", 1)[1]]
    if clash:
        sys.exit(f"[bundle] the kept wheels and the studio set pin different versions: {', '.join(clash)}")
    extra = [k for k in extra if norm(k.split("==", 1)[0]) not in have]
    tmp = out.with_name("gpu-extra.txt")
    lock(extra, tmp, no_deps=True)
    out.write_text(studio_txt.read_text().rstrip("\n") + "\n" + tmp.read_text().rstrip("\n") + "\n"
                   + torch_wheel(torch[0]) + "\n")
    tmp.unlink()


def tar_stream(stage: Path, sink, mtime: int) -> None:
    """One deterministic tar of ``stage``'s children into ``sink``: sorted, owned by root, one mtime."""
    def norm(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        if not (ti.isfile() or ti.isdir() or ti.issym()):
            sys.exit(f"[bundle] {ti.name}: a {'hard link' if ti.islnk() else 'special file'} cannot ship")
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = "root"
        ti.mtime = mtime
        ti.mode = 0o755 if ti.isdir() or (ti.isfile() and ti.mode & 0o111) else 0o644
        return ti
    with tarfile.open(fileobj=sink, mode="w|", format=tarfile.PAX_FORMAT) as tf:
        for p in sorted(stage.rglob("*")):
            tf.add(p, arcname=p.relative_to(stage).as_posix(), recursive=False, filter=norm)


class _Hasher(io.RawIOBase):
    def __init__(self, sink=None):
        self.h, self.sink = hashlib.sha256(), sink

    def writable(self):
        return True

    def write(self, b):
        self.h.update(b)
        return self.sink.write(b) if self.sink is not None else len(b)


def tar_digest(stage: Path, mtime: int) -> str:
    """The sha256 of tar_stream's bytes (a layer's diff id), with nothing written or compressed."""
    sink = _Hasher()
    tar_stream(stage, sink, mtime)
    return sink.h.hexdigest()


def tar_gz(stage: Path, out: Path, mtime: int) -> tuple:
    """One deterministic gzip tar of ``stage``'s children (tar_stream), no gzip timestamp or name.
    Returns (compressed sha256, size, uncompressed sha256)."""

    # no name in the gzip header either (GzipFile writes the output file's), so the blob is the content's
    with open(out, "wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=9) as gz:
        tee = _Hasher(gz)
        tar_stream(stage, tee, mtime)
    return sha256(out), out.stat().st_size, tee.h.hexdigest()


def blob_digests(blob: Path) -> tuple:
    """A gzip blob's sha256 and its uncompressed content's, in one read: a cache entry is its key's
    only when both match, its record's blob and the tar that key names."""
    whole, raw = hashlib.sha256(), hashlib.sha256()
    z = zlib.decompressobj(wbits=31)
    with open(blob, "rb") as f:
        while chunk := f.read(1 << 20):
            whole.update(chunk)
            raw.update(z.decompress(chunk))
    raw.update(z.flush())
    if not z.eof or z.unused_data:
        raise ValueError(f"{blob} is not one whole gzip stream")
    return whole.hexdigest(), raw.hexdigest()


class BlobCache:
    """Built layer blobs by the sha256 of their uncompressed tar, so a part that did not change since
    a build is not compressed again (the tree's schemas, the scheduler data, the natives). The key
    is the digest of every byte the blob is made from, names, modes and times included, so an entry
    holds exactly while its input does; an entry's blob is checked against its own digest before it
    is used. The newest KEEP entries stay (each use marks one), the rest go at every build."""
    KEEP = 24

    def __init__(self, root: Path):
        self.root = root
        (root / "blobs").mkdir(parents=True, exist_ok=True)

    def get(self, raw: str) -> "tuple | None":
        entry = self.root / f"{raw}.json"
        try:
            rec = json.loads(entry.read_text())
            blob = self.root / "blobs" / rec["digest"]
            if blob.stat().st_size != rec["size"] or blob_digests(blob) != (rec["digest"], raw):
                return None
            os.utime(entry)                          # used: the sweep keeps it
        except (OSError, ValueError, KeyError, TypeError, EOFError, zlib.error):
            return None                              # another build's sweep may take it at any time
        return blob, rec["digest"], rec["size"]

    def put(self, raw: str, blob: Path, digest: str, size: int) -> None:
        # Two builds putting one blob leave the same bytes, whichever comes first. A hard link puts
        # the whole blob in place at once; a copy, across filesystems, is renamed into place. Neither
        # is flushed, since a lost entry is only a miss.
        keep = self.root / "blobs" / digest
        if not keep.exists():
            try:
                os.link(blob, keep)
            except FileExistsError:
                pass
            except OSError:
                with atomic_path(keep, fsync=False) as tmp:
                    shutil.copyfile(blob, tmp)
        atomic_write_text(self.root / f"{raw}.json", json.dumps({"digest": digest, "size": size}) + "\n",
                          fsync=False)

    def sweep(self) -> None:
        dated = []
        for p in self.root.glob("*.json"):
            try:
                dated.append((p.stat().st_mtime, p))
            except OSError:
                pass                   # another build's sweep took it since the listing
        entries = [p for _t, p in sorted(dated, key=lambda tp: tp[0], reverse=True)]
        for p in entries[self.KEEP:]:
            p.unlink(missing_ok=True)
        used = set()
        for p in entries[:self.KEEP]:
            try:
                used.add(json.loads(p.read_text())["digest"])
            except (OSError, ValueError, KeyError, TypeError):
                p.unlink(missing_ok=True)
        now = time.time()
        # an older build's .part names, beside the blobs and its entries
        for b in [*(self.root / "blobs").iterdir(), *self.root.glob(".*.json.part")]:
            try:
                # a temp file is another build's put in progress, unless a crashed build left it long ago
                if b.name not in used and (not (b.name.endswith(".part") or is_temp_name(b.name))
                                           or now - b.lstat().st_mtime > PART_AGE_S):
                    b.unlink(missing_ok=True)
            except OSError:
                pass
        sweep_temps(self.root, older_than_s=PART_AGE_S)     # an entry's temp file a crashed build left


def layer_blob(name: str, stage: Path, work: Path, out: Path, cache: "BlobCache | None") -> tuple:
    """Stage ``name``'s gzip blob in the layout ``out``: the cache's when its uncompressed tar is one
    built before, else compressed now. Returns (compressed sha256, size, uncompressed sha256, how)."""
    dst_dir = out / "blobs/sha256"
    dst_dir.mkdir(parents=True, exist_ok=True)
    raw = tar_digest(stage, LAYER_MTIME) if cache is not None else None
    hit = cache.get(raw) if cache is not None else None
    if hit is not None:
        blob, dg, size = hit
        try:
            try:
                os.link(blob, dst_dir / dg)
            except FileExistsError:
                pass
            except OSError:
                shutil.copyfile(blob, dst_dir / dg)
            return dg, size, raw, "reused"
        except FileNotFoundError:
            pass                       # another build's sweep took it since the check: compress it here
    tgz = work / f"{name}.tar.gz"
    dg, size, got = tar_gz(stage, tgz, LAYER_MTIME)
    if raw is not None and got != raw:
        sys.exit(f"[bundle] the {name} layer changed while it was built ({raw[:12]}, then {got[:12]})")
    shutil.move(tgz, dst_dir / dg)
    if cache is not None:
        cache.put(got, dst_dir / dg, dg, size)
    return dg, size, got, "compressed"


def write_blob(layout: Path, data: bytes) -> tuple:
    dg = hashlib.sha256(data).hexdigest()
    p = layout / "blobs/sha256" / dg
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return f"sha256:{dg}", len(data)


def file_list(stage: Path) -> dict:
    out = {}
    for p in sorted(stage.rglob("*")):
        if p.is_file() and not p.is_symlink():
            out[p.relative_to(stage).as_posix()] = {"sha256": sha256(p), "size": p.stat().st_size}
    return out


SCHEMAS = "sass-isa/schemas/"                     # their own layer, which rarely changes


def bundle_format(src: Path) -> str:
    """The format to write ``src``'s bundle in: @2, with the schemas in their own layer, when the
    installer of ``src`` (the one write_script puts in its install.sh) reads @2, else @1, with the
    schemas in the tree layer, so an older --rev's own install.sh installs its bundle."""
    inst = src / "studio/cloud/selfhost/installer.py"
    if not inst.is_file():
        sys.exit(f"[bundle] {src} has no {inst.relative_to(src)}, which install.sh carries")
    reads = set()
    for node in ast.parse(inst.read_text()).body:
        target = (node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1
                  else node.target if isinstance(node, ast.AnnAssign) else None)
        if not isinstance(target, ast.Name) or node.value is None:
            continue
        if target.id == "FORMAT" and isinstance(node.value, ast.Constant):
            reads.add(node.value.value)
        elif target.id == "FORMATS" and isinstance(node.value, ast.Dict):
            reads |= {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
    return FORMAT if FORMAT in reads else FORMAT_V1


# the tree's scheduler tables, which ship in the sched layer (stage_sched) and not again in the tree
SCHEDULER = bt.SCHEDULER


def stage_tree(src: Path, stage: Path, schemas: Path) -> int:
    """The shipped files of ``src`` under ``stage``/repo, the schemas under ``schemas``/repo (which
    may be ``stage`` itself)."""
    ignore = bt.studio_filter(src)
    files = [rel for rel in bt.gather(src, ignore) if not str(rel).startswith(SCHEDULER)]
    for rel in files:
        s = src / rel
        d = (schemas if str(rel).startswith(SCHEMAS) else stage) / "repo" / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_symlink():
            os.symlink(os.readlink(s), d)
        else:
            shutil.copy2(s, d)
    return len(files)


def stage_page_list(sha: str, stage: Path, repo: Path = REPO) -> int:
    """The list of ``sha``'s page files at repo/<preview_build.PAGE_LIST> in the tree layer ``stage``, whose digest
    covers it as it covers every file of the tree: each file of the page (webui/ but data/) with the git blob id of
    its bytes, read from git here (preview_build.write_page_list), since a release has no .git. A release's preview
    builder takes a reply for a page file only when its blob id is the one this list names for its path. Returns how
    many files it names. Its path is the bundle's: a commit that tracks it is refused."""
    try:
        return preview_build.write_page_list(repo, sha, stage / "repo")
    except preview_build.Refused as e:
        sys.exit(f"[bundle] {e}")


_SHA = re.compile(r"[0-9a-f]{40}")
# git reads the repo named by -C, never one an inherited variable names, and paths only as paths
_GIT_ENV_DROP = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR",
                 "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE")


def _natives_constants(src: Path) -> tuple:
    """The shipped commit's own natives.SOURCE_PATHS, read from its tree, not from the natives.py this
    checkout runs, which may be another commit's."""
    path = src / "studio/cloud/selfhost/natives.py"
    want = {"SOURCE_PATHS": None}
    try:
        for node in ast.parse(path.read_text()).body:
            target, value = ((node.targets[0], node.value) if isinstance(node, ast.Assign)
                             and len(node.targets) == 1 else
                             (node.target, node.value) if isinstance(node, ast.AnnAssign) else (None, None))
            if getattr(target, "id", None) in want and value is not None:
                want[target.id] = ast.literal_eval(value)
    except (OSError, SyntaxError, ValueError) as e:
        sys.exit(f"[bundle] cannot read SOURCE_PATHS as a literal from the shipped "
                 f"commit's natives.py ({type(e).__name__}: {e}), so its natives cannot be checked")
    paths = want["SOURCE_PATHS"]
    if not (isinstance(paths, tuple) and paths and all(isinstance(p, str) for p in paths)):
        sys.exit("[bundle] the shipped commit's natives.py has no SOURCE_PATHS tuple of paths, "
                 "so its natives cannot be checked")
    return paths


def _recipe_sha256(src: Path) -> str:
    """The shipped commit's own recipe hash: its natives.py, run from its tree."""
    r = subprocess.run([sys.executable, str(src / "studio/cloud/selfhost/natives.py"), "recipe"],
                       cwd=src, capture_output=True, text=True, timeout=300)
    try:
        got = json.loads(r.stdout)["recipe_sha256"] if r.returncode == 0 else None
    except (ValueError, KeyError, TypeError):
        got = None
    if not (isinstance(got, str) and re.fullmatch(r"[0-9a-f]{64}", got)):
        sys.exit(f"[bundle] the shipped commit's natives.py recipe gave no recipe_sha256 "
                 f"(rc {r.returncode}): {(r.stderr or r.stdout).strip()[-300:]}")
    return got


def natives_match(man: dict, natives: Path, sha: str, src: Path, repo: Path = REPO) -> None:
    """Refuses a tarball built from other native sources or another recipe than the commit being
    shipped (natives_problem says why)."""
    why = natives_problem(man, natives, sha, src, repo)
    if why:
        sys.exit(f"[bundle] {why}")


def natives_problem(man: dict, natives: Path, sha: str, src: Path, repo: Path = REPO) -> "str | None":
    """Why a tarball does not hold ``sha``'s natives, or None: built from other native sources or
    another recipe than the commit being shipped, so a bundle never ships natives built from older
    native sources without saying so."""
    built = man.get("commit")
    if not (isinstance(built, str) and _SHA.fullmatch(built)):
        return (f"{natives}: its MANIFEST.json names no commit sha ({built!r}), so whether "
                f"it was built from {sha[:10]}'s native sources is unknown")
    paths = _natives_constants(src)
    extra = man.get("source_paths") or []
    if not (isinstance(extra, list) and all(isinstance(p, str) for p in extra)):
        return (f"{natives}: its MANIFEST.json source_paths is not a list of paths")
    env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_DROP}
    env["GIT_LITERAL_PATHSPECS"] = "1"
    r = subprocess.run(["git", "-C", str(repo), "diff", "--name-only", built, sha, "--",
                        *sorted(set(paths) | set(extra))], capture_output=True, text=True, env=env)
    if r.returncode:
        return (f"{natives}: cannot compare the commit it was built from, {built[:10]}, "
                f"with {sha[:10]}: {r.stderr.strip()[:300]}")
    changed = r.stdout.split()
    if changed:
        return (f"{natives} was built from {built[:10]}, and {len(changed)} native source "
                f"file(s) differ at {sha[:10]} ({', '.join(changed[:5])}"
                f"{', ...' if len(changed) > 5 else ''}): run natives.py build --sha {sha[:10]}")
    recipe = _recipe_sha256(src)
    if man.get("recipe_sha256") != recipe:
        return (f"{natives} was built by another recipe ({str(man.get('recipe_sha256'))[:12]}) "
                f"than {sha[:10]}'s natives.py, app.py pins and wheels give ({recipe[:12]}): "
                f"run natives.py build --sha {sha[:10]} from a checkout of {sha[:10]}")
    return None


def pick_natives(where: Path, sha: str, src: Path, repo: Path = REPO) -> Path:
    """The newest natives.py tarball under ``where`` (itself, or one directory down) that holds
    ``sha``'s natives (natives_problem), read by its own MANIFEST.json. With none, it refuses at once
    with the build to run, so a land builds natives only when their sources changed and never ships
    a stale set or waits on one."""
    found = sorted({*where.glob("natives-*.tar.gz"), *where.glob("*/natives-*.tar.gz")},
                   key=lambda p: p.stat().st_mtime, reverse=True)
    why = []
    for tgz in found:
        try:
            with tarfile.open(tgz) as tf:
                man = json.loads(tf.extractfile("MANIFEST.json").read())
        except (OSError, KeyError, ValueError, tarfile.TarError, AttributeError, EOFError, zlib.error) as e:
            why.append(f"{tgz}: unreadable ({e})")
            continue
        problem = natives_problem(man if isinstance(man, dict) else {}, tgz, sha, src, repo)
        if problem is None:
            return tgz
        why.append(problem)
    sys.exit(f"[bundle] no natives under {where} hold {sha[:10]}'s: run natives.py build --sha {sha[:10]} "
             f"(the newest {min(3, len(why))} of {len(found)} looked at: " + "; ".join(why[:3]) + ")")


def natives_from_tar(natives: Path, keep_dir: Path, sha: str, src: Path, repo: Path = REPO) -> dict:
    """Check the native sources and each file's hash against the manifest. Return the copies kept in
    ``keep_dir`` by name."""
    out = {}
    with tempfile.TemporaryDirectory(dir=keep_dir.parent) as t:
        with tarfile.open(natives) as tf:
            tf.extractall(t, filter="data")
        man = json.loads((Path(t) / "MANIFEST.json").read_text())
        natives_match(man, natives, sha, src, repo)
        files = man.get("files") or {}
        names = list(NATIVES)
        missing = [name for name in names if name not in files]
        if missing:
            sys.exit(f"[bundle] {natives} is a partial set: it has no {', '.join(missing)}")
        for name in names:
            p = Path(t) / files[name]["path"]
            if Path(t).resolve() not in p.resolve().parents:
                sys.exit(f"[bundle] {natives}: {name}'s path {files[name]['path']!r} leaves the tarball")
            if not p.is_file() or sha256(p) != files[name]["sha256"]:
                sys.exit(f"[bundle] {natives}: {name}'s sha256 is not its manifest's")
            keep = keep_dir / name
            keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, keep)
            out[name] = keep
    check_rust_libs(src, keep_dir, "--natives", f"rebuild them with natives.py build --sha {sha[:10]}, and fix the "
                    "crate of a stamp that still does not match")
    return out


def check_rust_libs(src: Path, lib_dir: Path, route: str, fix: str) -> None:
    """Refuse the bundle unless each native library in ``lib_dir`` (the copies the bundle ships) loads with its stamp
    against the exported tree ``src`` it ships with, through the tree's own scripts/native_libs.py --lib-dir. A file
    that is no library, another ABI or a stale port stamp (a ported Python function changed without its crate, which
    cargo still builds) is refused here rather than at its first use in the bundle. ``fix`` is the remedy to name."""
    tool = src / "scripts/native_libs.py"
    if not tool.is_file():
        sys.exit(f"[bundle] {route}: the commit to ship has no scripts/native_libs.py to check its native libraries "
                 "with, so nothing is bundled; ship a later commit")
    # by name: exactly the libraries this builder ships, the Rust scheduler's included
    only = ",".join(name.split(".")[0] for name in RUST_LIBS)
    r = subprocess.run([sys.executable, "-B", str(tool), "--lib-dir", str(lib_dir), "--only", only],
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"[bundle] {route}: a native library does not load with its stamp against the tree it would ship "
                 f"with, so nothing is bundled; {fix}:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")


def host_natives(src: Path, keep_dir: Path) -> dict:
    """This checkout's own builds (--host-natives), copied once into ``keep_dir``: {name: its copy}. Each native
    library must be built and load with its stamp against the exported tree ``src`` it ships with (check_rust_libs
    on the copies), and the bundle ships those same copies, so neither a stale build, nor a file that is no library,
    nor a rebuild in the checkout after the check reaches the bundle."""
    picked = {name: REPO / rel for name, rel in HOST_NATIVES.items() if (REPO / rel).is_file()}
    unbuilt = [f"{n} ({HOST_NATIVES[n]})" for n in RUST_LIBS if n not in picked]
    if unbuilt:
        sys.exit(f"[bundle] --host-natives: this checkout has not built {', '.join(unbuilt)}: "
                 "run make native-libs sched-rs-native")
    keep_dir.mkdir(parents=True, exist_ok=True)
    kept = {}
    for name, p in picked.items():
        kept[name] = keep_dir / name
        shutil.copyfile(p, kept[name])
    check_rust_libs(src, keep_dir, "--host-natives", "run make native-libs sched-rs-native")
    return kept


def pinned_sass(src: Path) -> Path:
    """This checkout's static assembler (scripts/build_runtime.py --native writes it), refused unless its sha256
    is the pin of the tree being shipped (kernelbox.modal_bins.PIN and the ENGINE record it names)."""
    sass = REPO / "studio/kernelbox/build/modal-bins/sass"
    if not sass.is_file():
        sys.exit(f"[bundle] no {sass.relative_to(REPO)}: build it with uv run scripts/build_runtime.py --native")
    env = dict(os.environ, PYTHONPATH=f"{src}/studio/kernelbox/python:{src}/studio/kerneltools/python:{src}/core")
    probe = "import sys; from kernelbox import modal_bins as m; print(m.record_problem('sass', sys.argv[1]) or '')"
    why = bt.run([sys.executable, "-c", probe, sha256(sass)], cwd=src, env=env).strip()
    if why:
        sys.exit(f"[bundle] {why}")
    return sass


def stage_bin(src: Path, stage: Path, natives: "Path | None", host: bool, sha: str) -> dict:
    """The bin layer, and what each native is: its sha256, size and glibc need."""
    picked: dict = {"sass": pinned_sass(src)}
    where = {"sass": "bin/sass"}
    origin = "natives.py"
    if natives:
        for name, keep in natives_from_tar(natives, stage.parent / "natives", sha, src).items():
            picked[name], where[name] = keep, NATIVES[name]
    elif host:
        origin = "this checkout's own builds (--host-natives, a test)"
        for name, p in host_natives(src, stage.parent / "host-natives").items():
            picked[name], where[name] = p, NATIVES[name]
    missing = [n for n in REQUIRED if n not in picked]
    if missing:
        sys.exit(f"[bundle] no {', '.join(missing)}: pass --natives (natives.py) or --host-natives")
    out = {}
    for name, p in sorted(picked.items()):
        d = stage / where[name]
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, d)
        d.chmod(0o755)
        out[name] = {"path": where[name], "sha256": sha256(d), "size": d.stat().st_size,
                     "glibc": glibc_needed(d)}
    # cuda-edit is built from cudaparsers, whose Apache 2.0 licence goes beside it; libcudaparsers_ffi.so sits
    # under repo/cudaparsers/, where the tree layer already carries the same LICENSE
    shutil.copyfile(src / "cudaparsers/LICENSE", stage / "bin/cuda-edit.LICENSE")
    say(f"natives from {origin}: " + ", ".join(f"{n} ({e['glibc'] or 'static'})" for n, e in out.items()))
    return {"origin": origin, "files": out}


def set_times(root: Path, mtime: int) -> None:
    """``root`` and everything under it to ``mtime``, links not followed. A file with a second
    link is refused: it could be the scheduler bundle's own copy, and tar_gz ships none anyway."""
    ns = mtime * 10**9
    for p in [root, *root.rglob("*")]:
        st = p.lstat()
        if not p.is_dir() and not p.is_symlink() and st.st_nlink > 1:
            sys.exit(f"[bundle] {p} has {st.st_nlink} links, so setting its time would change "
                     "another copy: refused")
        os.utime(p, ns=(ns, ns), follow_symlinks=False)


def stage_sched(src: Path, stage: Path) -> None:
    """The tree's scheduler tables under ``stage``/sched, with one mtime, then checked and stamped by the tree's
    own bundle_pins.py, so a serve reads the stamp instead of hashing the tables at every start."""
    d = stage / "sched"
    shutil.copytree(src / SCHEDULER, d, symlinks=True)
    set_times(d, LAYER_MTIME)
    bt.run([sys.executable, str(src / "sass-isa/tools/stall/bundle_pins.py"), "--check", "--stamp",
            "--data-dir", str(d)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", default="HEAD", help="the commit to ship (default HEAD)")
    ap.add_argument("--out", required=True, help="the OCI image layout to write (a new directory)")
    ap.add_argument("--arches", default=ARCHES)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--natives", type=Path, help="natives.py's tarball (portable builds)")
    g.add_argument("--natives-dir", type=Path,
                   help="a directory of natives.py tarballs: the newest that holds this commit's natives")
    g.add_argument("--host-natives", action="store_true", help="this checkout's builds (a test)")
    ap.add_argument("--stubs", type=Path, help="a _torch_stubs export directory (GPU installs)")
    ap.add_argument("--push", metavar="REPO", help="push REPO:test-<commit12> (a private package)")
    ap.add_argument("--blob-cache", type=Path,
                    help="built layer blobs by content, reused by later builds (default: .bundle-blob-cache "
                         "beside --out)")
    ap.add_argument("--no-blob-cache", action="store_true", help="compress every layer again")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"[bundle] {out} exists: give a new directory")
    out.mkdir(parents=True)
    work = Path(tempfile.mkdtemp(prefix="work.", dir=out.parent))
    try:
        src = work / "src"
        sha, _ = bt.export_tree(a.rev, src)
        say(f"commit {sha} ({a.rev})")
        stages = {name: work / f"stage-{name}"
                  for name in ("tree", "schemas", "bin", "sched", "stubs", "lock")}
        for d in stages.values():
            d.mkdir()
        fmt = bundle_format(src)
        nfiles = stage_tree(src, stages["tree"], stages["schemas"] if fmt == FORMAT else stages["tree"])
        if fmt == FORMAT and not any(stages["schemas"].iterdir()):
            sys.exit(f"[bundle] {sha[:10]}'s tree has no {SCHEMAS}, which a {FORMAT} bundle carries")
        npages = stage_page_list(sha, stages["tree"])
        say(f"tree: {nfiles} files and the list of {npages} page files, {fmt}"
            + ("" if fmt == FORMAT else " (this tree's installer reads no newer one)"))
        tgz = pick_natives(a.natives_dir, sha, src) if a.natives_dir else a.natives
        if a.natives_dir:
            say(f"natives: {tgz}")
        natives = stage_bin(src, stages["bin"], tgz, a.host_natives, sha)
        stage_sched(src, stages["sched"])
        say("sched: installed and checked")
        if a.stubs:
            shutil.copytree(a.stubs, stages["stubs"] / "stubs")
        lk = stages["lock"] / "lock"
        lk.mkdir()
        lock(requirements(src), lk / "studio.txt")
        lock(nvidia_pins(src), lk / "nvidia.txt", no_deps=True)
        if a.stubs:
            gpu_lock(a.stubs / "kept.txt", lk / "studio.txt", lk / "gpu.txt")
        shutil.copyfile(src / "studio/cloud/selfhost/gcc.lock", lk / "gcc.txt")
        # the import check's exact ptxas builds, which the installer fetches by these pins
        shutil.copyfile(src / "studio/kernelscope/src/lineinfo_split/import_ptxas.json",
                        lk / "import_ptxas.json")
        say("lock: the studio set and NVIDIA's wheels, hashed for manylinux_2_28")
        scan_layers(stages)
        info = {"format": fmt, "commit": sha, "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "python": bt.PY_MINOR, "arches": a.arches.split(","), "natives": natives,
                "glibc_needed": max((e["glibc"] for e in natives["files"].values() if e["glibc"]),
                                    key=lambda v: tuple(map(int, v.split("."))), default=None),
                "stubs": bool(a.stubs)}
        (lk / "BUNDLE.json").write_text(json.dumps(info, indent=1) + "\n")
        layers, diff_ids = [], []
        cache = None if a.no_blob_cache else BlobCache(Path(a.blob_cache or out.parent / ".bundle-blob-cache"))
        parts = [(name, stage) for name, stage in stages.items() if any(stage.iterdir())]
        t1 = time.time()
        # each part on its own thread: zlib and sha256 let go of the interpreter while they work
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(parts)) as ex:
            built = list(ex.map(lambda nt: layer_blob(nt[0], nt[1], work, out, cache), parts))
        for (name, _stage), (dg, size, raw, how) in zip(parts, built):
            layers.append({"mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                           "digest": f"sha256:{dg}", "size": size, "annotations": {LAYER_KEY: name}})
            diff_ids.append(f"sha256:{raw}")
            say(f"layer {name}: {size / 1e6:.1f} MB ({how})")
        say(f"layers in {time.time() - t1:.0f} s")
        if cache is not None:
            cache.sweep()
        config = {"architecture": "amd64", "os": "linux", "rootfs": {"type": "layers", "diff_ids": diff_ids},
                  "config": {"Labels": {"org.kernelgod.commit": sha, "org.kernelgod.format": fmt}}}
        cdg, csize = write_blob(out, json.dumps(config, sort_keys=True).encode())
        manifest = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "config": {"mediaType": "application/vnd.oci.image.config.v1+json", "digest": cdg, "size": csize},
                    "layers": layers, "annotations": {"org.kernelgod.commit": sha}}
        mdg, msize = write_blob(out, json.dumps(manifest, sort_keys=True).encode())
        (out / "oci-layout").write_text('{"imageLayoutVersion": "1.0.0"}')
        (out / "index.json").write_text(json.dumps({"schemaVersion": 2, "manifests": [{
            "mediaType": "application/vnd.oci.image.manifest.v1+json", "digest": mdg, "size": msize,
            "annotations": {"org.opencontainers.image.ref.name": f"test-{sha[:12]}"}}]}, indent=1) + "\n")
        total = sum(x["size"] for x in layers)
        say(f"image {mdg} ({total / 1e6:.1f} MB in {len(layers)} layers), {time.time() - t0:.0f} s")
        ref = ""
        if a.push:
            push(out, a.push, sha, mdg)
            ref = f"{a.push}@{mdg}"
        write_script(out / "install.sh", ref, src)
        say(f"install.sh written beside the layout" + (f", pinned to {ref}" if ref else
            " (no bundle pinned: pass --bundle or KG_BUNDLE)"))
        print(mdg, flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def scan_layers(stages: dict) -> float:
    """Refuse the bundle when any layer holds what looks like a secret (bundle_tree.py's scan, by
    name and by content). Returns the seconds it took."""
    t0 = time.time()
    files = sorted(((name, stage, p) for name, stage in stages.items() for p in stage.rglob("*")
                    if p.is_file() and not p.is_symlink()), key=lambda f: -f[2].stat().st_size)
    # the regex holds the interpreter, so the files go to processes, the largest first; spawned,
    # because the scan needs nothing of this process
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) // 2)),
                                                mp_context=multiprocessing.get_context("spawn")) as ex:
        found = list(ex.map(bt.scan_file, [f[1] for f in files], [f[2] for f in files], chunksize=8))
    hits = sorted(f"{name}: {h}" for (name, _s, _p), h in zip(files, found) if h)
    took = time.time() - t0
    if hits:
        sys.exit("[bundle] refused, these look like secrets:\n  " + "\n  ".join(hits))
    say(f"secret scan: {', '.join(stages)} clean in {took:.1f} s")
    return took


def write_script(out: Path, ref: str, src: Path) -> None:
    """The published install.sh: the template with the installer in it and the bundle pinned, both
    from ``src``, the tree of the commit the bundle ships (never this checkout's copy)."""
    tpl = (src / "studio/cloud/selfhost/install.sh").read_text()
    body = (src / "studio/cloud/selfhost/installer.py").read_text()
    if "\nKG_INSTALLER_PY\n" in f"\n{body}\n":
        sys.exit("[bundle] installer.py holds the heredoc's end marker")
    s = (tpl.replace("@BUNDLE@", ref, 1).replace("@EMBEDDED@", "1", 1)
         .replace("@INSTALLER_PY@", body.rstrip("\n"), 1))
    out.write_text(s)
    out.chmod(0o755)


def push(layout: Path, repo: str, sha: str, digest: str) -> None:
    """Push to a private package, and refuse a public one."""
    if "/" not in repo or ":" in repo.rsplit("/", 1)[-1]:
        sys.exit("[bundle] --push takes a repository without a tag")
    if "/kgimg-" in repo:
        sys.exit("[bundle] never into the studio images' own packages")
    pre = bt.anonymous(["ls", repo])
    if pre is not False:
        sys.exit(f"[bundle] refused: {repo} " + ("can be listed by anyone (a public package)" if pre
                 else "did not refuse an anonymous probe, so its privacy is unknown"))
    ref = f"{repo}:test-{sha[:12]}"
    bt.run(["crane", "push", str(layout), ref])
    got = bt.run(["crane", "digest", ref]).strip()
    if got != digest:
        sys.exit(f"[bundle] {ref} has digest {got}, not the layout's {digest}")
    post = bt.anonymous(["manifest", ref])
    if post is not False:
        sys.exit(f"[bundle] {ref} " + ("can be pulled WITHOUT credentials: the package is public. "
                 "Make it private now" if post else "was pushed, but its privacy is unverified"))
    say(f"pushed {ref}; an anonymous pull is refused, so the package is private")


if __name__ == "__main__":
    main()
