# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["modal==1.5.5", "zstandard==0.25.0"]
# ///
"""Publish a release's images, for maintainers. docs/releasing.md explains when and why.

A release builds every image exactly as a source install does, with NVIDIA's toolkit present so
the caches and the example gallery are baked, and publishes each image without any NVIDIA file.
An install pulls the images and fetches NVIDIA's parts from NVIDIA's own downloads.

  build   install from source into a release environment, exporting each image to a Volume
  fetch   download the exported layers
  check   fail on any NVIDIA file in the layers about to be pushed
  push    push each image by digest to <repo>-<label> and prove an anonymous pull is refused
  verify  pull each image into Modal, fetch NVIDIA's parts and compare it file by file with its build
  record  write the two release records that make a commit a published release

`release` runs all six on one machine that can reach Modal and push to the registry.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nvidia_parts  # noqa: E402

LABELS = ("studio", "mcp", "cpu-nvrtc", "gpu", "gpu-full")
KBOX_LABELS = ("mcp", "cpu-nvrtc", "gpu", "gpu-full")
VOLUME = "cudaexplorer-publish"
# The card a release builds the studio's example projects for, which deploy.py names on other cards.
SEED_CARD = "L4"
SECRET_KEYS = ("REGISTRY_USERNAME", "REGISTRY_PASSWORD")
# Files no published image carries and no install fetches, as path patterns relative to /, for
# every image ("*") or one label. A trimmed file is gone from the image, so only list what nothing
# reads. Each entry needs a reason beside it.
DROP = {
    "*": [],
    "studio": [],
    "mcp": [],
    "cpu-nvrtc": [],
    "gpu": [],
    "gpu-full": [],
}
RELEASE_RECORDS = {"kbox": "studio/kernelbox/release/kbox-images.json",
                   "studio": "studio/cloud/release/studio-image.json"}
# Paths a pulled image may differ in from its build: the restore's own files, the linker cache the
# restore rebuilds, and what Modal writes into every image it builds.
EXPECTED_EXTRA = (nvidia_parts.HOME.lstrip("/"), nvidia_parts.HOME.lstrip("/") + "/*",
                  nvidia_parts.NOTICES.lstrip("/"), nvidia_parts.NOTICES.lstrip("/") + "/*", "etc/ld.so.cache",
                  "var/cache/ldconfig/aux-cache")


def say(msg: str) -> None:
    print(f"[publish] {msg}", flush=True)


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def release_commit() -> str:
    """HEAD, refused unless the checkout is clean: the images must be this commit's."""
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Commit or set aside your changes first: a release publishes HEAD exactly.")
    return git("rev-parse", "HEAD")


def run_dir(a) -> Path:
    return Path(a.out) / a.run


def built(a) -> dict:
    """What build wrote for this run: the commit it built, that commit's tree digest and the card
    the studio's examples were built for. Later steps describe these images and no others."""
    path = run_dir(a) / "build.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        raise SystemExit(f"{path} is missing: run build for run {a.run} first") from None


# --- build ------------------------------------------------------------------------------------

def cmd_build(a) -> None:
    """A normal install from source with the export step on every image."""
    from rsi_core.release_records import git_tree, tree_digest
    sys.path.insert(0, str(ROOT / "studio/kerneltools/python"))
    from kerneltools.gpu_catalog import gpu_type_to_sm_arch
    commit = release_commit()
    if (run_dir(a) / "build.json").exists():
        raise SystemExit(f"run {a.run} has been built before: start a new run, so that no step mixes two builds")
    run_dir(a).mkdir(parents=True, exist_ok=True)
    (run_dir(a) / "build.json").write_text(json.dumps(
        {"commit": commit, "tree_sha256": tree_digest(git_tree(ROOT, commit)), "seed_card": SEED_CARD,
         "seed_arch": gpu_type_to_sm_arch(SEED_CARD)}, indent=1) + "\n")
    spec = {"run": a.run, "volume": VOLUME, "drop": DROP}
    env = dict(os.environ, CX_PUBLISH_EXPORT=json.dumps(spec), MODAL_ENVIRONMENT=a.env)
    say(f"building and exporting every image of {commit[:12]} in environment {a.env} (run {a.run})")
    t = time.time()
    subprocess.run([sys.executable, str(ROOT / "deploy.py"), "install", "--env", a.env, "--source", "--timing",
                    "--gpu", SEED_CARD], cwd=ROOT, env=env, check=True)
    say(f"built and exported in {time.time() - t:.0f} s")


# --- fetch ------------------------------------------------------------------------------------

def complete_export(vol, run: str, label: str) -> str:
    """The Volume folder of one complete export of ``label``: the newest that wrote COMPLETE."""
    done = sorted(e.path for e in vol.listdir(f"/{run}/{label}", recursive=True)
                  if e.path.endswith("/COMPLETE"))
    if not done:
        raise SystemExit(f"run {run} has no complete export of {label}")
    return done[-1].rsplit("/", 1)[0]


def cmd_fetch(a) -> None:
    """Download each label's complete export from the Volume into --out/<run>/<label>."""
    import modal
    vol = modal.Volume.from_name(VOLUME, environment_name=a.env)
    t, total = time.time(), 0
    for label in a.labels:
        folder = complete_export(vol, a.run, label)
        for entry in vol.listdir(folder, recursive=True):
            if entry.type.name != "FILE":
                continue
            dest = Path(a.out) / a.run / label / entry.path[len(folder):].lstrip("/")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                for chunk in vol.read_file(entry.path):
                    f.write(chunk)
            total += dest.stat().st_size
    say(f"fetched {total >> 20} MiB in {time.time() - t:.0f} s into {run_dir(a)}")


# --- check ------------------------------------------------------------------------------------

# Names that are NVIDIA's tools, libraries or headers wherever they appear. The Linux kernel's
# linux/cuda.h is a driver header of its own, which every image's C library headers carry.
NVIDIA_NAMES = re.compile(r"(?:^|/)(?:nvcc|ptxas[-\w]*|cicc|nvdisasm|cuobjdump|fatbinary|nvlink|cudafe\+\+|"
                          r"cu\+\+filt|nvprune|bin2c|ncu|nsys|cuda-gdb[^/]*|compute-sanitizer|"
                          r"lib(?:cudart|nvrtc|nvrtc-builtins|nvvm|nvJitLink|cublas|cublasLt|cufft|curand|"
                          r"cusolver|cusparse|cusparseLt|cudnn|nccl|nvToolsExt|cupti|nvperf|nvperf_\w+|npp\w*|"
                          r"nvjpeg|cufile|cuda|pcsamplingutil|checkpoint|nvshmem\w*|nvptxcompiler_static|"
                          r"nvidia-[\w-]+|sanitizer-public)(?:\.so[.\d]*|_static\.a|\.a)|libdevice\.\d+\.bc|"
                          r"(?<!linux/)cuda\.h|cuda_runtime\.h|cuda_runtime_api\.h|nvrtc\.h|cupti\w*\.h|"
                          r"NGC-DL-CONTAINER-LICENSE|EULA\.txt)$")
# Package folders that hold only NVIDIA's files: NVIDIA's Python packages and the NVIDIA tools that
# Triton's wheel bundles.
NVIDIA_PACKAGES = ("*-packages/nvidia", "*-packages/cuda", "*-packages/triton/backends/nvidia",
                   "triton/backends/nvidia")
# Package folders an install fetches whole. With NVIDIA_ROOTS and the folders above, a non-empty file here
# fails unless it is ours.
FETCHED_PACKAGES = ("*-packages/torch", "*-packages/triton")
# The packaging records of NVIDIA's .debs.
NVIDIA_DEB = re.compile(r"var/lib/dpkg/info/(?:cuda-|libcublas|libcufft|libcufile|libcurand|libcusolver|"
                        r"libcusparse|libcudnn|libnccl|libnpp|libnvjpeg|libnvidia-|nsight-)")
NVIDIA_TEXT = re.compile(rb"NVIDIA CORPORATION|NVIDIA Corporation|Copyright \(c\) \d{4}(?:-\d{4})?,? NVIDIA")
# A file this small that equals an archive member is generic (a WHEEL or top_level.txt, an empty
# module) unless it sits in NVIDIA's folders: it is listed for a look instead of failing the release.
GENERIC_BYTES = 512
# An image's own Python standard library, which nvidia_parts.classify keeps even where an NVIDIA
# archive bundles the same files: it is the Python project's, and the restore runs on it.
PYTHON_STDLIB = re.compile(r"(?:usr/(?:local/)?lib|opt/[^/]+/lib)/python3\.\d+/(?!site-packages/|dist-packages/)")
PYTORCH = re.compile(r"/(?:torch|triton)-[^/]*\.whl$")


FAILURES = ("nvidia_bytes", "nvidia_name", "nvidia_place", "nvidia_record")


def check_layers(layers, index_paths, allow=()) -> dict:
    """Scan published layer tarballs. A file fails the release when its bytes equal a member of
    an NVIDIA archive any image's build used, when its name is one of NVIDIA's tools, libraries or
    headers, when it is a non-empty file in NVIDIA's folders or packages that is not ours, or when it
    is a dist-info or dpkg record of an NVIDIA package. These rules do not trust the exporter's
    choices, so a file it wrongly keeps still fails. Equal bytes to a PyTorch wheel's member outside
    NVIDIA's folders (PyTorch is not NVIDIA's, and bundles third-party files such as packaging) and
    small generic files are listed for a person to look at, as are files that mention NVIDIA."""
    members = {}
    for p in index_paths:
        with gzip.open(p, "rt") as f:
            idx = json.load(f)
        for digest, (src, name) in idx["members"].items():
            url = idx["sources"][src]["url"]
            # Triton's wheel bundles NVIDIA's tools under backends/nvidia: those bytes are NVIDIA's.
            pytorch = bool(PYTORCH.search(url)) and not nvidia_parts._under(name, NVIDIA_PACKAGES)
            members.setdefault(digest, (url.rsplit("/", 1)[-1] + ":" + name, pytorch))
    allow = tuple(allow) + nvidia_parts.OURS_PATHS
    report = {"files": 0, "bytes": 0, "nvidia_bytes": [], "nvidia_name": [], "nvidia_place": [], "nvidia_record": [],
              "pytorch_bytes": [], "small_matches": [], "python_stdlib": [], "mentions_nvidia": [], "allowed": []}
    for layer in layers:
        with tarfile.open(layer, "r:gz") as tar:
            for info in tar:
                name = info.name.lstrip("./")
                if not info.isfile():
                    continue
                report["files"] += 1
                report["bytes"] += info.size
                data = tar.extractfile(info).read()
                if nvidia_parts._under(name, allow):
                    report["allowed"].append(name)
                    continue
                hit = members.get(hashlib.sha256(data).hexdigest()) if info.size else None
                nvidia_place = nvidia_parts._under(name, nvidia_parts.NVIDIA_ROOTS + NVIDIA_PACKAGES + FETCHED_PACKAGES)
                ours = any(m in data for m in nvidia_parts.OURS_MARKERS)
                if hit and hit[1] and not nvidia_place:
                    report["pytorch_bytes"].append(f"{name} = {hit[0]}")
                elif hit and PYTHON_STDLIB.match(name) and not nvidia_place:
                    report["python_stdlib"].append(f"{name} = {hit[0]}")
                elif hit and info.size <= GENERIC_BYTES and not nvidia_place:
                    report["small_matches"].append(f"{name} = {hit[0]}")
                elif hit:
                    report["nvidia_bytes"].append(f"{name} = {hit[0]}")
                if NVIDIA_NAMES.search(name) and not ours:
                    report["nvidia_name"].append(name)
                elif nvidia_place and info.size and not hit and not ours:
                    report["nvidia_place"].append(name)
                dist = re.search(r"/([^/]+)-[^/-]+\.dist-info/", "/" + name)
                if (dist and nvidia_parts.is_nvidia_dist(dist.group(1))) or NVIDIA_DEB.match(name):
                    report["nvidia_record"].append(name)
                if NVIDIA_TEXT.search(data[:1 << 24]):
                    report["mentions_nvidia"].append(name)
    report["failures"] = sum(len(report[key]) for key in FAILURES)
    return report


def layer_files(d: Path) -> list:
    return sorted(d.glob("layer-*.tar.gz")) + sorted((d / "extra").glob("layer-*.tar.gz"))


def layer_digests(d: Path) -> list:
    """The digests of one image's downloaded layers, refused unless they are exactly its export's."""
    meta = json.loads((d / "meta.json").read_text())
    found = ["sha256:" + nvidia_parts.sha256_file(str(p)) for p in layer_files(d)]
    if found != [info["digest"] for info in meta["layers"] + meta["extra_layers"]]:
        raise SystemExit(f"{d.name}: the downloaded layers are not the exported ones. Run fetch again in an empty folder.")
    return found


def cmd_check(a) -> None:
    """Every published layer against every NVIDIA and PyTorch archive any image's build used."""
    base = run_dir(a)
    indexes = [str(base / label / "index.json.gz") for label in a.labels]
    failed = 0
    for label in a.labels:
        digests = layer_digests(base / label)
        report = check_layers([str(p) for p in layer_files(base / label)], indexes) | {"layers": digests}
        (base / label / "nvidia-check.json").write_text(json.dumps(report, indent=1))
        failed += report["failures"]
        say(f"{label}: {report['files']} files, {report['bytes'] >> 20} MiB: {report['failures']} NVIDIA files, "
            f"{len(report['small_matches'])} small, {len(report['python_stdlib'])} Python standard library and "
            f"{len(report['pytorch_bytes'])} PyTorch matches and "
            f"{len(report['mentions_nvidia'])} files that mention NVIDIA to look at (nvidia-check.json)")
        for key in FAILURES:
            for line in report[key][:20]:
                say(f"  FAIL {key}: {line}")
    if failed:
        raise SystemExit(f"{failed} NVIDIA files would be published. Nothing was pushed.")


# --- push -------------------------------------------------------------------------------------

def oci_layout(d: Path, commit: str, out: Path) -> dict:
    """An OCI image layout of one exported image: its layers, then the restore layer, and a config
    with the build step's environment and the image's own Entrypoint and Cmd."""
    meta = json.loads((d / "meta.json").read_text())
    layers = meta["layers"] + meta["extra_layers"]
    files = layer_files(d)
    blobs = out / "blobs" / "sha256"
    blobs.mkdir(parents=True)
    for info, path in zip(layers, files):
        os.link(path, blobs / info["digest"].split(":")[1])
    config = {"architecture": "amd64", "os": "linux",
              "config": {"Env": [f"{k}={v}" for k, v in sorted(meta["env"].items())],
                         **{k: v for k, v in meta.get("exec", {}).items() if v},
                         "Labels": {"org.opencontainers.image.revision": commit,
                                    "org.opencontainers.image.title": f"cudaexplorer-{meta['label']}"}},
              "rootfs": {"type": "layers", "diff_ids": [info["diff_id"] for info in layers]}}

    def blob(data: bytes) -> dict:
        digest = hashlib.sha256(data).hexdigest()
        (blobs / digest).write_bytes(data)
        return {"digest": f"sha256:{digest}", "size": len(data)}

    manifest = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "config": {"mediaType": "application/vnd.oci.image.config.v1+json",
                           **blob(json.dumps(config, sort_keys=True).encode())},
                "layers": [{"mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                            "digest": info["digest"], "size": info["size"]} for info in layers]}
    entry = blob(json.dumps(manifest, sort_keys=True).encode())
    (out / "oci-layout").write_text('{"imageLayoutVersion": "1.0.0"}')
    (out / "index.json").write_text(json.dumps({"schemaVersion": 2, "manifests": [
        {"mediaType": "application/vnd.oci.image.manifest.v1+json", **entry}]}))
    return {"manifest_digest": entry["digest"], "gzip_bytes": sum(i["size"] for i in layers),
            "raw_bytes": sum(i["raw_size"] for i in layers), "layers": len(layers)}


def anonymous_refused(ref: str) -> str:
    """The registry's refusal of a pull without credentials, or SystemExit when it serves one."""
    with tempfile.TemporaryDirectory() as empty:
        r = subprocess.run(["crane", "manifest", ref], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, DOCKER_CONFIG=empty))
    if r.returncode == 0:
        raise SystemExit(f"{ref} can be pulled without credentials: make the package private before going on")
    text = (r.stderr or r.stdout).strip()
    why = re.search(r"\b(UNAUTHORIZED|DENIED|unauthorized|denied)\b[^\n]{0,80}", text)
    if not why:
        raise SystemExit(f"cannot tell whether {ref} is private: {text[-300:]}")
    return why.group(0)


def cmd_push(a) -> None:
    """Push each checked image and record its digest."""
    if not shutil.which("crane"):
        raise SystemExit("crane is missing (github.com/google/go-containerregistry)")
    base, commit = run_dir(a), built(a)["commit"]
    if a.commit and a.commit != commit:
        raise SystemExit(f"run {a.run} built {commit[:12]}, not {a.commit[:12]}")
    # One push per image can run as each export arrives: keep what earlier pushes recorded.
    pushed = json.loads((base / "pushed.json").read_text()) if (base / "pushed.json").is_file() else {}
    for label in a.labels:
        report = json.loads((base / label / "nvidia-check.json").read_text())
        if report["failures"]:
            raise SystemExit(f"{label} failed the NVIDIA check: run check again")
        if report.get("layers") != layer_digests(base / label):
            raise SystemExit(f"{label} was fetched again after check: run check again")
        layout = base / label / "oci"
        shutil.rmtree(layout, ignore_errors=True)
        info = oci_layout(base / label, commit, layout)
        repo = f"{a.repo}-{label}"
        t = time.time()
        r = subprocess.run(["crane", "push", str(layout), f"{repo}:{commit[:12]}-{a.run}"],
                           capture_output=True, text=True, timeout=3600)
        if r.returncode:
            raise SystemExit(f"crane push {repo} failed: {(r.stderr or r.stdout).strip()[-500:]}")
        ref = f"{repo}@{info['manifest_digest']}"
        info.update(ref=ref, push_s=round(time.time() - t, 1), anonymous=anonymous_refused(ref) if not a.public else "public")
        pushed[label] = info
        say(f"{label}: {ref} ({info['gzip_bytes'] / 1e9:.2f} GB gzip, {info['raw_bytes'] / 1e9:.2f} GB raw, "
            f"{info['layers']} layers, {info['push_s']} s); anonymous pull: {info['anonymous']}")
    (base / "pushed.json").write_text(json.dumps(pushed, indent=1, sort_keys=True))


# --- verify -----------------------------------------------------------------------------------

def probe(control: bool) -> bytes:
    """In a container of a pulled, restored image: its listing, environment and platform. With
    ``control``, one restored file is changed in a copy and listed with the copy's hash, so the
    comparison must report exactly that file."""
    import gzip
    import json
    import os
    import platform
    import shutil
    import sys
    sys.path.insert(0, "/opt/cudaexplorer-nvidia")
    import nvidia_parts as np
    skip = set(np.MODAL_PATHS) | set(np.RUNTIME_FILES)
    skip |= {mp for mp in np._mount_points() if mp.split("/", 1)[0] not in np.EMPTY_DIRS}
    files = np.listing("/", np.walk("/", skip))
    out = {"files": files, "env": dict(os.environ), "machine": platform.machine()}
    if control:
        spec = json.load(open("/opt/cudaexplorer-nvidia/restore.json"))
        victim = spec["files"][0]["path"] if spec["files"] else next(p for p, v in files.items() if v[0] == "f")
        copy = "/tmp/control"
        shutil.copyfile("/" + victim, copy)
        with open(copy, "r+b") as f:
            b = f.read(1)
            f.seek(0)
            f.write(bytes([(b[0] if b else 0) ^ 0xFF]))
        files[victim] = [files[victim][0], files[victim][1], np.sha256_file(copy), files[victim][3]]
        out["control"] = victim
    return gzip.compress(json.dumps(out).encode())


def compare(build: dict, pulled: dict, parts: dict) -> dict:
    """Differences between the build's listing and a pulled image's, after the ones a release expects."""
    gone = set(parts["dropped"]) | {path for path in parts["regenerated"] if path.endswith(".pyc")}
    missing, unexpected, changed = [], [], []
    for path in sorted(set(build) | set(pulled)):
        a, b = build.get(path), pulled.get(path)
        if a == b or nvidia_parts._under(path, EXPECTED_EXTRA):
            continue
        if b is None:
            if path not in gone and not any(path.startswith(d + "/") for d in gone):
                missing.append(path)
        elif a is None:
            if not path.endswith(".pyc"):
                unexpected.append(path)
        elif a[0] == b[0] == "d" and a[1] == b[1]:
            continue
        elif path in gone:
            continue                       # compiled again by the restore
        else:
            changed.append(f"{path}: build {a[:3]}, pulled {b[:3]}")
    return {"missing": missing, "unexpected": unexpected, "changed": changed}


def env_differences(build: dict, pulled: dict) -> list:
    runtime = re.compile(r"MODAL_.*|HOSTNAME|HOME|PWD|OLDPWD|SHLVL|_|TERM|PYTHONPATH|LD_LIBRARY_PATH|\w+_NUM_THREADS|"
                         r"SSL_CERT_.*|REQUESTS_CA_BUNDLE|CUDA_VISIBLE_DEVICES|NVIDIA_.*|TZ|LANG|LC_.*")
    out = []
    for k in sorted(set(build) | set(pulled)):
        if runtime.fullmatch(k) or build.get(k) == pulled.get(k):
            continue
        out.append(f"{k}: build {build.get(k)!r}, pulled {pulled.get(k)!r}")
    return out


def cmd_verify(a) -> None:
    """Pull every pushed image into Modal as an install does, then compare it with its build."""
    import modal
    base = run_dir(a)
    pushed = json.loads((base / "pushed.json").read_text())
    secret = modal.Secret.from_name(a.secret, required_keys=list(SECRET_KEYS)) if a.secret else None
    app = modal.App("cudaexplorer-publish-verify")
    fns = {}
    for label in a.labels:
        image = (modal.Image.from_registry(pushed[label]["ref"], secret=secret)
                 .run_commands("python3 /opt/cudaexplorer-nvidia/nvidia_parts.py restore"))
        fns[label] = app.function(image=image, cpu=4, memory=8192, timeout=1800, serialized=True,
                                  name=f"probe_{label.replace('-', '_')}")(probe)
    t = time.time()
    with modal.enable_output(), app.run(environment_name=a.env):
        say(f"pulled and restored {len(fns)} images in {time.time() - t:.0f} s")
        results = {}
        # Each probe hashes a whole image, so start them all at once, each in a container of its own.
        calls = {label: (fn.spawn(False), fn.spawn(True)) for label, fn in fns.items()}
        for label, pair in calls.items():
            results[label] = tuple(json.loads(gzip.decompress(call.get())) for call in pair)
    verified = {}
    for label, (got, ctl) in results.items():
        d = base / label
        with gzip.open(d / "listing.json.gz", "rt") as f:
            build = json.load(f)
        with gzip.open(d / "parts.json.gz", "rt") as f:
            parts = json.load(f)
        meta = json.loads((d / "meta.json").read_text())
        diff = compare(build, got["files"], parts)
        control = compare(got["files"], ctl["files"], {"dropped": [], "regenerated": []})
        control_ok = control["changed"] and len(control["changed"]) == 1 and \
            control["changed"][0].startswith(ctl["control"] + ":") and not control["missing"] + control["unexpected"]
        envd = env_differences(meta["env"], got["env"])
        checks = {"listing": sum(len(v) for v in diff.values()), "config_env": len(envd),
                  "platform": int(got["machine"] != "x86_64"), "control": 0 if control_ok else 1}
        verified[label] = {"ref": pushed[label]["ref"], "checks": checks, "differences": diff, "env": envd,
                           "manifest_sha256": hashlib.sha256((d / "listing.json.gz").read_bytes()).hexdigest()}
        (d / "verify.json").write_text(json.dumps(verified[label], indent=1))
        say(f"{label}: {checks}")
        for key, rows in (*diff.items(), ("env", envd)):
            for row in rows[:15]:
                say(f"  {key}: {row}")
    (base / "verified.json").write_text(json.dumps(verified, indent=1, sort_keys=True))
    bad = [label for label, v in verified.items() if any(v["checks"].values())]
    if bad:
        raise SystemExit(f"{', '.join(bad)} differ from their builds. No record was written.")


# --- record -----------------------------------------------------------------------------------

def cmd_record(a) -> None:
    """Write the release records into this checkout, from what was pushed and verified."""
    base = run_dir(a)
    commit, build = a.commit or release_commit(), built(a)
    if commit != build["commit"]:
        raise SystemExit(f"run {a.run} built {build['commit'][:12]}, not {commit[:12]}: "
                         "record from a checkout of the commit it built")
    pushed = json.loads((base / "pushed.json").read_text())
    verified = json.loads((base / "verified.json").read_text())
    for label in LABELS:          # a record names every image of both products
        if label not in verified or any(verified[label]["checks"].values()):
            raise SystemExit(f"{label} has not passed verify")
        if verified[label]["ref"] != pushed[label]["ref"]:
            raise SystemExit(f"{label} was pushed again after verify: run verify again")
    for path in (ROOT / "core", ROOT / "studio/kernelbox/python", ROOT / "studio/kerneltools/python"):
        sys.path.insert(0, str(path))
    from kernelbox import _modal_prebuilt, modal_bins, modal_shared
    from kerneltools import cuda_toolchain
    from rsi_core.release_records import git_tree, tree_digest
    # What an install compares: the commit may not exist in a user's clone, the files do.
    tree = tree_digest(git_tree(ROOT, commit))
    if tree != build["tree_sha256"]:
        raise SystemExit(f"run {a.run} built a tree whose digest is not {commit[:12]}'s")
    with gzip.open(base / "gpu" / "listing.json.gz", "rt") as f:
        gpu_files = json.load(f)
    bins = {}
    for name in modal_bins.NAMES:
        found = {v[2] for p, v in gpu_files.items() if p.endswith("/" + name) and v[0] == "f"}
        if len(found) != 1:
            raise SystemExit(f"the gpu image holds {len(found)} different {name} binaries")
        bins[name] = {"sha256": found.pop()}
    pins_sha = hashlib.sha256(subprocess.run(["git", "show", f"{commit}:{_modal_prebuilt.BUNDLE_PINS_REL}"],
                                             cwd=ROOT, check=True, capture_output=True).stdout).hexdigest()
    # A public release pulls without credentials; --secret then served only this run's verify.
    secret = None if a.public else a.secret
    kbox = {"schema": _modal_prebuilt.SCHEMA, "commit": commit, "tree_sha256": tree, "secret": secret,
            "pins": {"modal_bins": bins, "bundle_pins_sha256": pins_sha}, "images": {}}
    def bases(label):
        # The MCP image's base without importing its module, which stages the image's local files
        # and so needs this checkout's native build.
        if label != "mcp":
            return modal_shared.image_bases(_modal_prebuilt.BASE_OF.get(label, label), {})
        source = (ROOT / "studio/kernelbox/python/kernelbox/mcp/modal_image.py").read_text()
        base = re.search(r'^MCP_BASE_REGISTRY\s*=\s*(?:modal_shared\.)?(\w+|"[^"]+")', source, re.M).group(1)
        base = base.strip('"') if base.startswith('"') else getattr(modal_shared, base)
        return {"base": base, "switches": {n: modal_shared.switch_value(n, {})
                                           for n, _ in modal_shared.BASE_SWITCHES["mcp"]}}

    for label in KBOX_LABELS:
        kbox["images"][label] = {
            "ref": pushed[label]["ref"], "manifest_sha256": verified[label]["manifest_sha256"],
            "checks": verified[label]["checks"], "restore": True, "toolkit": cuda_toolchain.TOOLKIT_VERSION,
            "bases": bases(label)}
    _modal_prebuilt.parse_record(kbox)
    studio = {"format": "studio-image@1", "commit": commit, "tree_sha256": tree, "image": pushed["studio"]["ref"],
              "manifest_sha256": verified["studio"]["manifest_sha256"],
              "checks": {"listing": verified["studio"]["checks"]["listing"],
                         "env": verified["studio"]["checks"]["config_env"],
                         "platform": verified["studio"]["checks"]["platform"],
                         "control": verified["studio"]["checks"]["control"]},
              "package": "full", "secret": secret, "restore": True, "seed_arch": build["seed_arch"]}
    for key, data in (("kbox", kbox), ("studio", studio)):
        path = ROOT / RELEASE_RECORDS[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        say(f"wrote {path.relative_to(ROOT)}")
    say("Commit both records on top of the release commit. They leave its tree digest as it was, so any "
        f"commit with these files installs the images (docs/releasing.md): git add {' '.join(RELEASE_RECORDS.values())}")


def cmd_release(a) -> None:
    for step in (cmd_build, cmd_fetch, cmd_check, cmd_push, cmd_verify, cmd_record):
        step(a)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("command", choices=("build", "fetch", "check", "push", "verify", "record", "release"))
    parser.add_argument("--env", default=os.environ.get("MODAL_ENVIRONMENT"),
                        help="the Modal environment the release builds in (never one with users)")
    parser.add_argument("--run", default=time.strftime("r%Y%m%d%H%M%S", time.gmtime()),
                        help="the run's name, which build prints and the later steps need")
    parser.add_argument("--out", default=os.environ.get("CX_PUBLISH_OUT", str(ROOT.parent / "cudaexplorer-publish")),
                        help="where fetch puts the layers (several GB)")
    parser.add_argument("--labels", default=",".join(LABELS), help="the images to handle")
    parser.add_argument("--repo", help="push, release: the registry path. Each image goes to <repo>-<label>")
    parser.add_argument("--commit", help="the release commit, when this checkout is not at it (push, record)")
    parser.add_argument("--secret", default=None,
                        help="a Modal Secret with the registry's read credentials, for private images")
    parser.add_argument("--public", action="store_true",
                        help="the packages are or will be public: push skips proving they are private, "
                             "and the records pull without a Secret")
    a = parser.parse_args(argv)
    a.labels = [x for x in a.labels.split(",") if x]
    if not a.env or a.env in ("main", "default"):
        parser.error("name a release environment with --env")
    if a.command in ("push", "release") and not a.repo:
        parser.error("name the registry path to push to with --repo")
    {"build": cmd_build, "fetch": cmd_fetch, "check": cmd_check, "push": cmd_push, "verify": cmd_verify,
     "record": cmd_record, "release": cmd_release}[a.command](a)


if __name__ == "__main__":
    main()
