"""Offline image inventory using Modal's own context mount selection.
Read pinned private loader internals; changed internals refuse instead of yielding an empty
manifest. Later COPY files win. CLI emits layer/file inventory and optional hashes."""
from __future__ import annotations

import hashlib
import json
import sys

# The Modal builder version whose Dockerfile commands we print (it changes text, never files).
_BUILDER_VERSION = "2025.06"


class ManifestError(RuntimeError):
    """Modal's image internals are not what this reader expects."""


def _loader_vars(raw) -> dict:
    load = getattr(raw, "_load", None)
    code = getattr(load, "__code__", None)
    if code is None or "context_mount_function" not in code.co_freevars:
        raise ManifestError(
            f"modal {_modal_version()}: an Image's loader no longer closes over "
            "context_mount_function; update kernelbox.modal_manifest")
    return dict(zip(code.co_freevars,
                    (c.cell_contents for c in (load.__closure__ or ()))))


def _modal_version() -> str:
    import modal
    return getattr(modal, "__version__", "?")


def image_layers(image) -> list:
    """Base-first commands, selected files and hosted-mount identity per layer."""
    from modal._utils.async_utils import synchronizer
    from modal.mount import _select_files
    raw = synchronizer._translate_in(image)
    out = []
    while raw is not None:
        v = _loader_vars(raw)
        df = v["dockerfile_function"]
        commands = list(df(_BUILDER_VERSION).commands) if df is not None else []
        files, remote_mount = [], None
        cmf = v["context_mount_function"]
        mount = cmf() if cmf is not None else None
        if mount is not None and not mount.is_local():
            # a Modal-hosted mount (from_registry's add_python): no local bytes
            remote_mount = str(getattr(mount, "_rep", mount))
        elif mount is not None:
            entries = getattr(mount, "_entries", None)
            if entries is None:
                raise ManifestError(f"modal {_modal_version()}: a context mount "
                                    "has no _entries; update kernelbox.modal_manifest")
            files = sorted((str(remote), local) for local, remote in _select_files(entries))
        out.append({"commands": commands, "files": files, "remote_mount": remote_mount})
        bases = v["base_images"] or {}
        if len(bases) > 1:
            raise ManifestError("an image layer with several base images")
        raw = next(iter(bases.values()), None)
    return out[::-1]


def image_manifest(image) -> dict:
    """Fold uploads in layer order; later paths win, as Docker COPY."""
    out = {}
    for layer in image_layers(image):
        for remote, local in layer["files"]:
            out[remote] = local
    return out


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deploy_images() -> dict:
    """Images of the registered deploy functions, plus a distinct full-torch harness image."""
    from kernelbox import modal_sandbox
    from kernelbox.mcp import modal as mcp_modal
    out = {"gpu": modal_sandbox.GPU_IMAGE,
           "cpu-nvrtc": modal_sandbox._CPU_NVRTC_IMAGE,
           "mcp": mcp_modal.mcp_image}
    # With torch stubs, run_harness keeps the full torch image (fast has no harness).
    full = modal_sandbox._GPU_IMAGE_FULL
    if full is not None and full is not modal_sandbox.GPU_IMAGE:
        out["gpu-full"] = full
    return out


def describe(images=None, *, hashes: bool = False) -> dict:
    """Layer and COPY counts, sorted files or hashes, and per-layer commands."""
    images = deploy_images() if images is None else images
    out = {}
    for name, image in images.items():
        layers = image_layers(image)
        files = {}
        for layer in layers:
            for remote, local in layer["files"]:
                files[remote] = _sha256(local) if hashes else str(local)
        out[name] = {"layers": len(layers),
                     "copy_layers": sum(1 for x in layers if x["files"]),
                     "files": dict(sorted(files.items())),
                     "steps": [{"commands": x["commands"], "files": len(x["files"]),
                                "remote_mount": x["remote_mount"]} for x in layers]}
    return out


def import_probe(modules=("kernelbox", "kerneltools", "rsi_core", "kernelbox.modal_shared")) -> dict:
    """Container import origins; prebuilt bytecode must predate startup and pass source checks."""
    import importlib
    import os
    import time
    try:
        started = os.stat(f"/proc/{os.getpid()}").st_ctime
    except OSError:
        started = time.time()
    out = {"sys_path": list(sys.path), "cwd": os.getcwd(),
           "dont_write_bytecode": sys.dont_write_bytecode, "modules": {}}
    for name in modules:
        t = time.perf_counter()
        mod = importlib.import_module(name)
        cached = getattr(mod, "__cached__", None)
        out["modules"][name] = {
            "file": getattr(mod, "__file__", None), "cached": cached,
            "pyc_prebuilt": _pyc_current(getattr(mod, "__file__", None), cached, started),
            "import_s": round(time.perf_counter() - t, 3)}
    return out


def _pyc_current(source, cached, before) -> bool:
    """Preexisting bytecode with valid magic and a matching timestamp/size or checked hash."""
    import importlib.util
    import os
    from importlib import _bootstrap_external as be
    try:
        st, pst = os.stat(source), os.stat(cached)
        with open(cached, "rb") as f:
            data = f.read()
        if pst.st_mtime >= before:
            return False
        flags = be._classify_pyc(data, "pyc", {})
        if flags & 0b1:
            if flags & 0b10:
                with open(source, "rb") as f:
                    be._validate_hash_pyc(data, importlib.util.source_hash(f.read()), "pyc", {})
        else:
            be._validate_timestamp_pyc(data, int(st.st_mtime), st.st_size, "pyc", {})
    except (OSError, TypeError, ImportError, EOFError):
        return False
    return True


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m kernelbox.modal_manifest",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--hash", action="store_true",
                    help="give each file's sha256 instead of its local path")
    ap.add_argument("--summary", action="store_true",
                    help="layer, copy-layer and file counts only")
    a = ap.parse_args(argv)
    d = describe(hashes=a.hash)
    if a.summary:
        d = {k: {"layers": v["layers"], "copy_layers": v["copy_layers"],
                 "files": len(v["files"])} for k, v in d.items()}
    json.dump(d, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
