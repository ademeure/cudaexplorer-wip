"""The page-only KernelBox bundle: a reproducible tar.gz of what ``python -m kernelbox.deploy
deploy`` needs to deploy both KernelBox Modal apps (``kernelbox``, the router, and
``kernelbox-gpu``) into a person's own Modal account, for a KernelScope page that relays its GPU
work there (``kernelbox/page_install/install_cell.py``, run on the person's computer, downloads it and deploys
it from a Modal function).

The bundle is built from one commit's git blobs, never the working tree, so it holds only tracked
files. It is content-addressed: two builds of the same files are byte-identical whatever commit
holds them (members sorted, mtime 0, uid and gid 0, no user or group names, no extended attributes,
gzip mtime 0 and no file name in the gzip header), and it is named by its sha256, which the cell
pins.

What goes in is :data:`INCLUDE`, less what no deploy, router or GPU container reads: KernelBox
(its Python package and the C worker's sources), the kerneltools
library, rsi_core, numscope and the torch_graph wire alias of the reference kernels, plus an
``INSTALLER.json`` marker holding a digest of those files, which makes ``modal_shared`` treat the
extracted tree as an installer tree (its files vouch for themselves, with no git). It holds
nothing of KernelScope and no sass-isa, so the images ship without the native SASS tools
(``deploy._preflight_modal_bins`` allows that when sass-isa is absent): a page-only KernelBox
runs ``run_cubin@1`` and ``ncu_profile@1``, and SASS editing stays on the server. The build
refuses a tree without the page-only KernelBox (:data:`REQUIRED`), and :func:`refusals` fails it
closed on a KernelScope path or a secret-looking name.

    python -m kernelbox.page_bundle build --out DIR [--rev REV] [--repo ROOT]

writes ``DIR/<sha256>.tar.gz`` and ``DIR/current.json`` (the bundle it last wrote, which the
KernelScope serve offers at its secret path ``/kbox/bundle/<token>/<sha256>.tar.gz``) and prints
the sha256.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

from rsi_core.io import atomic_write_bytes, atomic_write_json, sweep_temps

# Repo-relative paths: a trailing "/" takes the tracked files under that directory.
INCLUDE = (
    "core/rsi_core/",
    "studio/kernelbox/LICENSE",
    "studio/kernelbox/Makefile",
    "studio/kernelbox/python/",
    "studio/kernelbox/src/",
    "studio/kernelbox/tools/",
    "studio/kerneltools/Makefile",
    "studio/kerneltools/python/",
    "studio/kerneltools/src/",
    "studio/numscope/",
    "torchgraph/torch_graph/cuda_ref_kernels/",
)
# Directory names left out wherever they appear under INCLUDE: tests and docs are not deployed.
SKIP_PARTS = frozenset({"tests", "docs"})
# Left out because no deploy, router or GPU container reads them: KernelBox's command-line
# subsystems (climb and the stress validator), dev scripts, agent guides and docs, and the env
# registry (only the rsi_core CLI and the gates read env.tsv). Anyone holding a cell can download
# the bundle, so it carries what runs and nothing else.
SKIP_DIRS = ("studio/kernelbox/python/kernelbox/climb/", "studio/kernelbox/python/kernelbox/stress/")
SKIP_FILES = frozenset({
    "core/rsi_core/env.tsv",
    "studio/kernelbox/tools/generate_example_data.py",
    "studio/kernelbox/tools/page_side_check.py",
    "studio/kernelbox/tools/power_check.py",
})
# Markdown ships only where a server reads it as data: the MCP help topics.
MARKDOWN_KEPT = ("studio/kernelbox/python/kernelbox/mcp/help/",)
# Path components that must never ship: KernelScope stays on the server (the rule for the
# user's install), and sass-isa's tools need the native binaries this bundle leaves out.
FORBIDDEN_PARTS = frozenset({"kernelscope", "lineinfo_split", "sass-isa", "cudaparsers"})
# modal_shared._SECRET_SUFFIXES and its token file name: never in an image, so never here.
SECRET_SUFFIXES = (".env", ".pem", ".key")
SECRET_NAMES = frozenset({".kbox_mcp_token", "tokens.json", "boundaries.json"})
# The page-only KernelBox the bundle exists for: a tree without it would deploy an ordinary
# KernelBox (its MCP and token check) into the user's workspace, so the build refuses. Each entry
# is a path that must be in the bundle and, when not None, bytes that file must contain.
REQUIRED = (
    ("studio/kernelbox/python/kernelbox/mcp/page_link.py", None),
    ("studio/kernelbox/python/kernelbox/mcp/settings.py", b"KBOX_PAGE_ONLY"),
)
MARKER = "INSTALLER.json"
KIND = "kbox-page-bundle@1"
CURRENT = "current.json"
NAME_RE = re.compile(r"[0-9a-f]{64}\.tar\.gz")


class BundleError(RuntimeError):
    """The bundle was not built: nothing was written."""


def _git(root, *args, data: bytes | None = None) -> bytes:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    r = subprocess.run(["git", "-C", str(root), *args], input=data, env=env,
                       capture_output=True, timeout=120)
    if r.returncode:
        raise BundleError(f"git {' '.join(args[:3])} failed in {root}: "
                          f"{r.stderr.decode(errors='replace').strip()[:400]}")
    return r.stdout


def repo_root() -> Path:
    """The checkout this module is in (the bundle is built from its git objects)."""
    return Path(_git(Path(__file__).resolve().parent, "rev-parse", "--show-toplevel")
                .decode().strip())


def _wanted(path: str) -> bool:
    if not any(path == inc or (inc.endswith("/") and path.startswith(inc)) for inc in INCLUDE):
        return False
    if set(PurePosixPath(path).parts) & SKIP_PARTS or path in SKIP_FILES:
        return False
    if path.startswith(SKIP_DIRS) or path.rsplit("/", 1)[-1] in (".gitignore", "CLAUDE.md"):
        return False
    return not path.endswith(".md") or path.startswith(MARKDOWN_KEPT)


def refusals(names) -> list:
    """Why these member names must not ship, one line each; [] when they may."""
    out = []
    for name in names:
        parts = PurePosixPath(name).parts
        low = parts[-1].lower() if parts else ""
        if set(p.lower() for p in parts) & FORBIDDEN_PARTS:
            out.append(f"{name}: KernelScope, sass-isa and cudaparsers never ship in the bundle")
        elif low in SECRET_NAMES or low.endswith(SECRET_SUFFIXES):
            out.append(f"{name}: a secret-looking name never ships")
    return out


def tracked(root, rev: str = "HEAD") -> tuple:
    """(commit sha, [(path, mode, blob sha)]) of the INCLUDE files at ``rev``, sorted by path."""
    commit = _git(root, "rev-parse", "--verify", f"{rev}^{{commit}}").decode().strip()
    out = _git(root, "ls-tree", "-r", "-z", "--full-tree", commit)
    files = []
    for entry in out.decode("utf-8", "surrogateescape").split("\0"):
        if not entry:
            continue
        meta, _, path = entry.partition("\t")
        mode, kind, sha = meta.split(" ")
        if not _wanted(path):
            continue
        if kind != "blob" or mode not in ("100644", "100755"):
            raise BundleError(f"{path} is a {'symlink' if mode == '120000' else kind} in git: "
                              "the bundle holds regular files only")
        files.append((path, mode, sha))
    return commit, sorted(files)


def _blobs(root, shas) -> dict:
    """{blob sha: bytes} through one ``git cat-file --batch``."""
    raw = _git(root, "cat-file", "--batch", data="".join(s + "\n" for s in shas).encode())
    got, i = {}, 0
    while i < len(raw):
        nl = raw.index(b"\n", i)
        sha, kind, size = raw[i:nl].decode().split(" ")
        size = int(size)
        got[sha] = raw[nl + 1:nl + 1 + size]
        i = nl + 1 + size + 1
    return got


def _member(name: str, data: bytes, mode: int) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mode, ti.mtime = len(data), mode, 0
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    ti.type = tarfile.REGTYPE
    return ti


def build_bytes(root=None, rev: str = "HEAD") -> tuple:
    """(tar.gz bytes, info dict) of the bundle at ``rev``; raises BundleError."""
    root = Path(root) if root else repo_root()
    commit, files = tracked(root, rev)
    if not files:
        raise BundleError(f"no INCLUDE file is tracked at {rev} in {root}")
    names = [p for p, _, _ in files]
    bad = refusals(names)
    if bad:
        raise BundleError("refused:\n  " + "\n  ".join(bad))
    blobs = _blobs(root, [s for _, _, s in files])
    shas = {p: s for p, _, s in files}
    missing = [f"{path}{'' if mark is None else ' holding ' + mark.decode()}"
               for path, mark in REQUIRED
               if path not in shas or (mark is not None and mark not in blobs[shas[path]])]
    if missing:
        raise BundleError(f"{rev} has no page-only KernelBox (missing: {', '.join(missing)}): "
                          "build from a commit that holds it")
    # The bundle is content-addressed: nothing of the commit goes in, so two commits that bundle
    # the same files give the same sha256 (the commit is in current.json, beside it).
    # modal_shared recognises an installer tree by a 40-hex "commit" in this marker and stamps
    # it into the images, so it holds a digest of the bundled files themselves.
    content = hashlib.sha1("".join(f"{m} {s} {p}\n" for p, m, s in files).encode()).hexdigest()
    marker = json.dumps({"commit": content, "kind": KIND,
                         "note": "commit is the sha1 of the bundled files, not a git commit"},
                        sort_keys=True).encode() + b"\n"
    members = sorted([(MARKER, marker, 0o644)]
                     + [(p, blobs[s], 0o755 if m == "100755" else 0o644) for p, m, s in files])
    tbuf = io.BytesIO()
    with tarfile.open(fileobj=tbuf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name, data, mode in members:
            tf.addfile(_member(name, data, mode), io.BytesIO(data))
    gbuf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gbuf, compresslevel=9, mtime=0) as gz:
        gz.write(tbuf.getvalue())
    blob = gbuf.getvalue()
    sha = hashlib.sha256(blob).hexdigest()
    return blob, {"sha256": sha, "file": f"{sha}.tar.gz", "commit": commit, "content": content,
                  "kind": KIND,
                  "size": len(blob), "members": len(members)}


def build(out_dir, root=None, rev: str = "HEAD") -> dict:
    """Write ``<sha256>.tar.gz`` and then ``current.json`` into ``out_dir``; the info dict."""
    blob, info = build_bytes(root, rev)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # an interrupted build leaves its temp under a random name; the next build drops those
    # older than any build takes (an archive is a few MiB)
    sweep_temps(out, older_than_s=3600)
    atomic_write_bytes(out / info["file"], blob, create_mode=0o644)
    atomic_write_json(out / CURRENT, info, sort_keys=True, indent=1, newline=True,
                      create_mode=0o644)
    return info


def current(bundle_dir) -> dict | None:
    """The bundle ``build`` last wrote into ``bundle_dir``, checked to be there by name and size,
    or None. The reader (the KernelScope serve) trusts the directory, which only the operator
    writes; the cell checks the bytes against the pinned sha256 anyway."""
    d = Path(bundle_dir)
    try:
        info = json.loads((d / CURRENT).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict) or not isinstance(info.get("sha256"), str):
        return None
    name = f"{info['sha256']}.tar.gz"
    p = d / name
    if not NAME_RE.fullmatch(name) or p.is_symlink() or not p.is_file():
        return None
    if p.stat().st_size != info.get("size"):
        return None
    return info


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m kernelbox.page_bundle",
                                 description="Build the page-only KernelBox bundle.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write DIR/<sha256>.tar.gz and DIR/current.json")
    b.add_argument("--out", required=True, help="the bundle directory (KSCOPE_KBOX_BUNDLE_DIR)")
    b.add_argument("--rev", default="HEAD", help="the commit to build from (default HEAD)")
    b.add_argument("--repo", default=None, help="the checkout (default: this module's)")
    a = ap.parse_args(argv)
    try:
        info = build(a.out, a.repo, a.rev)
    except BundleError as exc:
        print(f"[page_bundle] {exc}", file=sys.stderr)
        return 1
    print(f"[page_bundle] {info['members']} files from {info['commit'][:12]}, "
          f"{info['size']} bytes: {Path(a.out) / info['file']}", file=sys.stderr)
    print(info["sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
