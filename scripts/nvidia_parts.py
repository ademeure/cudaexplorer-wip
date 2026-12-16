#!/usr/bin/env python3
"""NVIDIA's parts of a published CUDA Explorer image.

A release publishes its images without any NVIDIA file, and each install fetches NVIDIA's parts
from NVIDIA's own downloads (and PyTorch from PyTorch's index). This file does the two jobs
that needs, with the Python standard library only:

- export: runs as one build step on top of an image that Modal built from source, with the
  toolkit present. Every file whose bytes match a member of an NVIDIA wheel or archive the build
  used goes into a restore list instead of the published layers.
- restore: every prebuilt install runs it once, as an image layer on top of the published
  image: python3 /opt/cudaexplorer-nvidia/nvidia_parts.py restore
  It fetches only the archive members it needs, checks each file against the build's sha256 and
  puts it back at its path, so the result is the image the source build made.

scripts/publish_images.py drives both, and checks the layers it is about to push for NVIDIA's
files. docs/releasing.md explains the release.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import fnmatch
import gzip
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
import zlib

HOME = "/opt/cudaexplorer-nvidia"          # where a published image keeps this file and its list
NOTICES = "/opt/cudaexplorer-notices"      # the licences and notices of everything the image carries
SPEC = "restore.json"
# Python distributions that are NVIDIA's, by name. METADATA that names nvidia.com also counts.
NVIDIA_DIST_PREFIXES = ("nvidia-",)
NVIDIA_DISTS = {"cuda-python", "cuda-bindings", "cuda-pathfinder", "cuda-core", "cuda-toolkit"}
# PyTorch's packages are not NVIDIA's, but an install fetches them from PyTorch's index too.
FETCHED_DISTS = {"torch", "triton", "pytorch-triton"}
# Files pip writes when it installs a wheel. They are not in the wheel, so a restore writes its own.
PIP_WRITTEN = {"RECORD", "INSTALLER", "REQUESTED", "direct_url.json"}
# Our own files that live beside NVIDIA's: generated stubs and build settings. A file in an NVIDIA
# directory that matches no NVIDIA archive must carry one of these markers, or be one of these paths.
OURS_MARKERS = (b"kernelbox torch stub",)
OURS_PATHS = ("*/lib64/stubs/libcuda.so", "etc/ld.so.conf.d/*", "*/kernelbox_torch_stubs.json",
              "*/torch_stubs_prebuilt.json")
# Directories whose files are NVIDIA's unless shown otherwise.
NVIDIA_ROOTS = ("usr/local/cuda", "usr/local/cuda-*", "opt/nvidia", "opt/cuda13-*", "opt/kbox-nvrtc-jail",
                "opt/kg/import-ptxas", "opt/kbox-ptxas")
# What Modal adds to a running container or a build step. None of it belongs in a published image.
MODAL_PATHS = ("__modal", "pkg")
# Installer caches, which can hold whole NVIDIA wheels. No published image carries them. The rest of
# /root/.cache holds the scheduler tables that the build bakes, which every image needs.
CACHES = ("root/.cache/uv", "root/.cache/pip")
EMPTY_DIRS = ("proc", "sys", "dev", "run", "tmp")
RUNTIME_FILES = ("etc/hosts", "etc/resolv.conf", "etc/hostname")
# Modal sets the thread counts from each container's CPUs, so the build step's are not the image's.
MODAL_ENV = re.compile(r"MODAL_.*|HOSTNAME|HOME|PWD|OLDPWD|SHLVL|_|TERM|KG_EXPORT_.*|\w+_NUM_THREADS")
MODAL_PYTHONPATH_SUFFIX = ":/pkg/:/root/"
LAYER_BYTES = 384 << 20
CHUNK = 1 << 20


def say(msg: str) -> None:
    print(f"[nvidia-parts] {msg}", flush=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def norm_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def is_nvidia_dist(name: str, metadata: str = "") -> bool:
    name = norm_name(name)
    if name.startswith(NVIDIA_DIST_PREFIXES) or name in NVIDIA_DISTS:
        return True
    head = metadata.split("\n\n", 1)[0].lower()
    return any(line.startswith(("author-email:", "maintainer-email:", "author:")) and "nvidia" in line
               for line in head.splitlines())


# --- Downloads -------------------------------------------------------------------------------

def _open(url: str, headers=None, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "cudaexplorer-nvidia-parts", **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def _retry(fn, what: str, tries: int = 4):
    for attempt in range(tries):
        try:
            return fn()
        except (OSError, ValueError, http.client.HTTPException) as exc:     # urllib errors are OSErrors
            if attempt == tries - 1:
                raise RuntimeError(f"{what}: {exc}") from None
            time.sleep(2 * (attempt + 1))


def download(url: str, sha256: str, dest: str) -> str:
    """Fetch ``url`` to ``dest`` and refuse it unless its sha256 is ``sha256``."""
    def once():
        h = hashlib.sha256()
        with _open(url) as r, open(dest, "wb") as f:
            for block in iter(lambda: r.read(CHUNK), b""):
                h.update(block)
                f.write(block)
        if h.hexdigest() != sha256:
            raise ValueError(f"sha256 is {h.hexdigest()}, not the pinned {sha256}")
        return dest
    return _retry(once, f"download {url}")


def get_range(url: str, start: int, end: int) -> bytes:
    """Bytes ``start`` to ``end`` inclusive, or ValueError when the server ignores the range."""
    def once():
        with _open(url, {"Range": f"bytes={start}-{end}"}) as r:
            if r.status != 206:
                raise ValueError(f"no byte ranges (HTTP {r.status})")
            data = r.read()
        if len(data) != end - start + 1:
            raise ValueError(f"short range read ({len(data)} of {end - start + 1} bytes)")
        return data
    return _retry(once, f"range read {url}")


class RemoteZip:
    """Members of a zip (a wheel) read over HTTP byte ranges, so a restore that needs a few
    files of a large wheel downloads only those."""

    def __init__(self, url: str, size: int):
        self.url, self.size = url, size
        tail = get_range(url, max(0, size - 65558), size - 1)
        at = tail.rfind(b"PK\x05\x06")
        if at < 0:
            raise ValueError("no end of central directory")
        count, cd_size, cd_off = struct.unpack("<HII", tail[at + 10:at + 20])
        if cd_off == 0xFFFFFFFF or count == 0xFFFF:              # zip64
            loc = tail.rfind(b"PK\x06\x07", 0, at)
            eocd64 = struct.unpack("<Q", tail[loc + 8:loc + 16])[0]
            rec = get_range(url, eocd64, eocd64 + 55)
            count, cd_size, cd_off = struct.unpack("<QQQ", rec[32:56])
        cd = get_range(url, cd_off, cd_off + cd_size - 1)
        self.members, pos = {}, 0
        for _ in range(count):
            (sig, _v, _vn, _flag, method, _t, _d, _crc, csize, usize, nlen, xlen, clen, _disk, _ia, ea,
             off) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[pos:pos + 46])
            if sig != 0x02014B50:
                raise ValueError("bad central directory")
            name = cd[pos + 46:pos + 46 + nlen].decode("utf-8")
            extra = cd[pos + 46 + nlen:pos + 46 + nlen + xlen]
            if 0xFFFFFFFF in (csize, usize, off):
                vals = iter(_zip64_extra(extra))
                usize = next(vals) if usize == 0xFFFFFFFF else usize
                csize = next(vals) if csize == 0xFFFFFFFF else csize
                off = next(vals) if off == 0xFFFFFFFF else off
            self.members[name] = (method, csize, usize, off)
            pos += 46 + nlen + xlen + clen

    def read(self, name: str) -> bytes:
        method, csize, usize, off = self.members[name]
        head = get_range(self.url, off, off + 29)
        nlen, xlen = struct.unpack("<HH", head[26:30])
        start = off + 30 + nlen + xlen
        raw = get_range(self.url, start, start + csize - 1) if csize else b""
        if method == 0:
            return raw
        if method == 8:
            return zlib.decompress(raw, -15)
        raise ValueError(f"{name}: zip method {method} is not supported")


def _zip64_extra(extra: bytes):
    pos = 0
    while pos + 4 <= len(extra):
        tag, size = struct.unpack("<HH", extra[pos:pos + 4])
        if tag == 1:
            return struct.unpack(f"<{size // 8}Q", extra[pos + 4:pos + 4 + size])
        pos += 4 + size
    return ()


# --- Archives --------------------------------------------------------------------------------

def _deb_data(path: str):
    """The data tarball of a .deb, as (name, bytes)."""
    with open(path, "rb") as f:
        if f.read(8) != b"!<arch>\n":
            raise ValueError(f"{path} is not a .deb")
        while True:
            head = f.read(60)
            if len(head) < 60:
                break
            name, size = head[:16].decode().strip().rstrip("/"), int(head[48:58].decode().strip())
            body = f.read(size)
            if size % 2:
                f.read(1)
            if name.startswith("data.tar"):
                return name, body
    raise ValueError(f"{path} has no data.tar member")


def _tar_from_bytes(name: str, body: bytes) -> tarfile.TarFile:
    if name.endswith(".zst"):
        body = subprocess.run(["zstd", "-dc"], input=body, capture_output=True, check=True).stdout
        return tarfile.open(fileobj=io.BytesIO(body), mode="r:")
    return tarfile.open(fileobj=io.BytesIO(body), mode="r:*")


def iter_members(path: str, kind: str, wanted=None):
    """Yield (member name, sha256, size, mode, bytes) for every regular file of an archive, or only
    for the names in ``wanted``."""
    if kind == "wheel":
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.is_dir() or (wanted is not None and info.filename not in wanted):
                    continue
                data = z.read(info)
                mode = (info.external_attr >> 16) & 0o7777 or 0o644
                yield info.filename, hashlib.sha256(data).hexdigest(), len(data), mode, data
        return
    proc = None
    if kind == "deb":
        tar = _tar_from_bytes(*_deb_data(path))
    elif kind == "tar" and path.endswith(".xz") and shutil.which("xz"):
        # xz on every core is about eight times faster than Python's lzma, with the same bytes
        proc = subprocess.Popen(["xz", "-T0", "-dc", path], stdout=subprocess.PIPE)
        tar = tarfile.open(fileobj=proc.stdout, mode="r|")
    elif kind == "tar":
        tar = tarfile.open(path, mode="r:*")
    else:
        raise ValueError(f"unknown archive kind {kind!r}")
    try:
        with tar:
            for info in tar:
                if info.isfile() and (wanted is None or info.name in wanted):
                    data = tar.extractfile(info).read()
                    yield info.name, hashlib.sha256(data).hexdigest(), len(data), info.mode & 0o7777, data
    finally:                          # also when the reader has what it wants and stops
        if proc is not None:
            proc.stdout.close()
            proc.wait()


# --- Finding the build's NVIDIA sources ------------------------------------------------------

_WHEEL = re.compile(r"(?P<name>[^-]+)-(?P<ver>[^-]+)(-\d[^-]*)?-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$")


def find_wheel_urls(name: str, version: str, indexes) -> list:
    """[(url, sha256)] of the wheels of ``name==version`` this image's Python can install, from
    every simple index's page (PEP 503), in index order. Every candidate is kept, because the
    export uses whichever holds the files the build installed."""
    tag = f"cp{sys.version_info[0]}{sys.version_info[1]}"
    out = []
    for index in indexes:
        page_url = index.rstrip("/") + "/" + norm_name(name) + "/"
        try:
            with _open(page_url, timeout=60) as r:
                page = r.read().decode("utf-8", "replace")
        except OSError:
            continue
        for href in re.findall(r'href="([^"]+)"', page):
            url = urllib.parse.urljoin(page_url, href.replace("&amp;", "&"))
            path, _, frag = url.partition("#")
            m = _WHEEL.search(urllib.parse.unquote(path.rsplit("/", 1)[-1]))
            if not m or norm_name(m["name"]) != norm_name(name) or m["ver"] != version:
                continue
            if not ({m["py"]} & {tag, "py3", "py2.py3", "py312"} or tag in m["py"].split(".")):
                continue
            if m["abi"] not in (tag, "abi3", "none"):
                continue
            if not (m["plat"] == "any" or ("x86_64" in m["plat"] and "linux" in m["plat"])):
                continue
            digest = dict(p.split("=", 1) for p in frag.split("&") if "=" in p).get("sha256")
            if digest and digest not in {d for _, d in out}:
                out.append((path, digest))
    return out


def image_dists(root: str = "/") -> list:
    """Every installed distribution anywhere in the image: (dist-info dir, name, version, files)."""
    out = []
    for top in ("usr/local/lib", "usr/lib", "opt"):
        base = os.path.join(root, top)
        for d, dirs, _ in os.walk(base):
            for n in list(dirs):
                if not n.endswith(".dist-info"):
                    continue
                info = os.path.join(d, n)
                dirs.remove(n)
                try:
                    meta = open(os.path.join(info, "METADATA"), encoding="utf-8", errors="replace").read()
                except OSError:
                    continue
                head = dict(line.split(": ", 1) for line in meta.split("\n\n", 1)[0].splitlines()
                            if ": " in line and not line.startswith(" "))
                files = []
                try:
                    for row in open(os.path.join(info, "RECORD"), encoding="utf-8"):
                        rel = row.rsplit(",", 2)[0]
                        files.append(os.path.normpath(os.path.join(d, rel)))
                except OSError:
                    pass
                out.append((info, head.get("Name", ""), head.get("Version", ""), files, meta))
    return out


def _under(rel: str, patterns) -> bool:
    return any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(rel, p + "/*") for p in patterns)


# --- Export ----------------------------------------------------------------------------------

def _mount_points() -> list:
    out = []
    try:
        for line in open("/proc/self/mountinfo"):
            mp = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), line.split()[4])
            if mp != "/":
                out.append(mp.lstrip("/"))
    except OSError:
        pass
    return sorted(set(out))


def walk(root: str, skip) -> list:
    """[(rel, kind, size)] of the tree, parents first. kind is d, f or l."""
    out, stack = [], [""]
    while stack:
        d = stack.pop()
        for n in sorted(os.listdir(os.path.join(root, d) if d else root)):
            rel = f"{d}/{n}" if d else n
            if rel in skip:
                continue
            s = os.lstat(os.path.join(root, rel))
            if stat.S_ISDIR(s.st_mode):
                out.append((rel, "d", 0))
                if rel not in EMPTY_DIRS:
                    stack.append(rel)
            elif stat.S_ISREG(s.st_mode):
                out.append((rel, "f", s.st_size))
            elif stat.S_ISLNK(s.st_mode):
                out.append((rel, "l", 0))
    out.sort(key=lambda e: e[0].split("/"))
    return out


def listing(root: str, entries, threads: int = 16) -> dict:
    """{path: [kind, mode, sha256 or link target, size]} of the entries."""
    out = {}
    files = []
    for rel, kind, size in entries:
        p = os.path.join(root, rel)
        mode = stat.S_IMODE(os.lstat(p).st_mode)
        if kind == "l":
            out[rel] = ["l", mode, os.readlink(p), 0]
        elif kind == "d":
            out[rel] = ["d", mode, None, 0]
        else:
            out[rel] = ["f", mode, None, size]
            files.append(rel)
    with cf.ThreadPoolExecutor(threads) as pool:
        for rel, digest in zip(files, pool.map(lambda r: sha256_file(os.path.join(root, r)), files)):
            out[rel][2] = digest
    return out


def collect_sources(wheels, archives, indexes, root: str, work: str) -> tuple:
    """Download the build's NVIDIA and PyTorch sources and index their members.

    wheels: ["name==version"] the image definitions pin, which a build may install and then move.
    The image's own NVIDIA and PyTorch distributions join them, and each is looked up on every
    index. archives: [{"url", "sha256", "kind"}], the .debs and tarballs the build fetched.
    Returns (sources, index): sources is the list the restore reads, and index maps a member's
    sha256 to (source number, member name), the first source in this order that has it."""
    want = {tuple(norm_name(x) if i == 0 else x for i, x in enumerate(w.split("=="))) for w in wheels}
    for _info, name, version, _files, meta in image_dists(root):
        if name and (is_nvidia_dist(name, meta) or norm_name(name) in FETCHED_DISTS):
            want.add((norm_name(name), version))
    sources = [dict(a) for a in archives]
    for name, version in sorted(want):
        found = find_wheel_urls(name, version, indexes)
        if not found:
            raise RuntimeError(f"no wheel of {name}=={version} for this image on {', '.join(indexes)}")
        sources += [{"url": url, "sha256": digest, "kind": "wheel", "dist": f"{name}=={version}"}
                    for url, digest in found]

    def fetch(i):
        s = sources[i]
        path = os.path.join(work, f"{i:03d}-" + s["url"].rsplit("/", 1)[-1][-80:])
        download(s["url"], s["sha256"], path)
        s["size"] = os.path.getsize(path)
        members = {"": (s["sha256"], s["size"], 0o644)}    # the archive itself must never be published
        for name, digest, size, mode, _data in iter_members(path, s["kind"]):
            if not s.get("only") or name.startswith(tuple(s["only"])):
                members[name] = (digest, size, mode)
        os.unlink(path)
        return i, members

    seen = set()
    sources = [s for s in sources if not (s["sha256"] in seen or seen.add(s["sha256"]))]
    # Wheels first, so a file that is in a wheel and in a tarball is fetched by a byte range.
    sources.sort(key=lambda s: s["kind"] != "wheel")
    index = {}
    t = time.time()
    with cf.ThreadPoolExecutor(8) as pool:
        for i, members in pool.map(fetch, range(len(sources))):
            sources[i]["members"] = len(members)
            for name, (digest, size, _mode) in members.items():
                if size and name:
                    index.setdefault(digest, (i, name))
                elif not name:
                    index.setdefault(digest, (i, ""))
    say(f"indexed {len(index)} member files of {len(sources)} NVIDIA and PyTorch archives "
        f"in {time.time() - t:.0f} s")
    return sources, index


def classify(root: str, entries: list, files: dict, index: dict, drop) -> dict:
    """Sort the tree into what the published image carries, what the restore fetches and what
    neither does. Every file of an NVIDIA or PyTorch distribution or under an NVIDIA directory
    must be explained: fetched, written by pip, bytecode, or our own."""
    owned = set()
    owned_dirs = []
    for info, name, _version, record, meta in image_dists(root):
        if name and (is_nvidia_dist(name, meta) or norm_name(name) in FETCHED_DISTS):
            owned_dirs.append(os.path.relpath(info, root))
            owned.update(os.path.relpath(p, root) for p in record)
            # The package folders themselves: an installer may compile bytecode it does not record.
            site = os.path.dirname(info)
            owned_dirs += sorted({os.path.relpath(os.path.join(site, os.path.relpath(p, site).split(os.sep)[0]), root)
                                  for p in record if os.path.relpath(p, site).split(os.sep)[0] not in ("..", "bin")
                                  and os.sep in os.path.relpath(p, site)})
    # The image's own Python must start the restore, so its standard library is never NVIDIA's, even
    # where an NVIDIA archive bundles the same files (Nsight Compute ships a Python).
    import sysconfig
    stdlib = os.path.relpath(sysconfig.get_paths()["stdlib"], root)
    keep, restore, dropped, regenerated, unexplained = [], [], [], [], []
    for rel, kind, size in entries:
        if drop and _under(rel, drop):
            dropped.append(rel)
            continue
        if kind != "f":
            keep.append((rel, kind, size))
            continue
        digest = files[rel][2]
        in_nvidia = (rel in owned or _under(rel, NVIDIA_ROOTS)
                     or any(rel.startswith(d + "/") for d in owned_dirs))
        python_own = rel.startswith(stdlib + "/") and "/site-packages/" not in rel and not in_nvidia
        if size and digest in index and not python_own:
            restore.append(rel)
        elif not in_nvidia:
            keep.append((rel, kind, size))
        elif rel.endswith(".pyc"):
            regenerated.append(rel)            # Python writes it again on the first import
        elif any(rel.startswith(d + "/") for d in owned_dirs) and rel.rsplit("/", 1)[-1] in PIP_WRITTEN:
            regenerated.append(rel)            # the restore writes the installer's files again
        elif _under(rel, OURS_PATHS) or _has_marker(os.path.join(root, rel)) or _pip_script(root, rel):
            keep.append((rel, kind, size))
        elif size == 0:
            keep.append((rel, kind, size))
        else:
            unexplained.append(rel)
    return {"keep": keep, "restore": restore, "dropped": dropped, "regenerated": regenerated,
            "unexplained": unexplained}


def _has_marker(path: str) -> bool:
    with open(path, "rb") as f:
        head = f.read(1 << 22)
    return any(m in head for m in OURS_MARKERS)


def _pip_script(root: str, rel: str) -> bool:
    """A console-script launcher pip wrote in a bin directory: our install's, not the wheel's."""
    if "/bin/" not in "/" + rel:
        return False
    with open(os.path.join(root, rel), "rb") as f:
        head = f.read(4096)
    return head.startswith(b"#!") and b"import sys" in head and len(head) < 4096


def _pgzip(src, dst, threads: int = 8, level: int = 6, block: int = 4 << 20) -> dict:
    """gzip ``src`` into ``dst`` on several threads; returns the layer's digests and sizes."""
    raw_sha, gz_sha = hashlib.sha256(), hashlib.sha256()
    n = {"raw": 0, "gz": 0}
    crc = 0

    def out(b):
        dst.write(b)
        gz_sha.update(b)
        n["gz"] += len(b)

    def comp(data, prime, last):
        c = zlib.compressobj(level, zlib.DEFLATED, -15, 9, zlib.Z_DEFAULT_STRATEGY,
                             **({"zdict": prime} if prime else {}))
        return c.compress(data) + c.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH)

    def read_block():
        parts, got = [], 0
        while got < block:
            b = src.read(block - got)
            if not b:
                break
            parts.append(b)
            got += len(b)
        return b"".join(parts)

    out(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff")
    with cf.ThreadPoolExecutor(threads) as ex:
        queue, prime, cur = [], b"", read_block()
        if not cur:
            queue.append(ex.submit(comp, b"", b"", True))
        while cur:
            nxt = read_block()
            raw_sha.update(cur)
            crc = zlib.crc32(cur, crc)
            n["raw"] += len(cur)
            queue.append(ex.submit(comp, cur, prime, not nxt))
            prime, cur = cur[-32768:], nxt
            while len(queue) > 2 * threads:
                out(queue.pop(0).result())
        for job in queue:
            out(job.result())
    out(struct.pack("<II", crc & 0xFFFFFFFF, n["raw"] & 0xFFFFFFFF))
    return {"diff_id": "sha256:" + raw_sha.hexdigest(), "digest": "sha256:" + gz_sha.hexdigest(),
            "raw_size": n["raw"], "size": n["gz"]}


def write_layers(root: str, keep: list, outdir: str, threads: int) -> list:
    """The kept tree as gzipped tar layers of about LAYER_BYTES each, cut in path order, each with
    the parent directories its paths need."""
    chunks, acc = [[]], 0
    for rel, kind, size in keep:
        if acc and acc + size > LAYER_BYTES:
            chunks.append([])
            acc = 0
        acc += size
        chunks[-1].append(rel)
    kinds = {rel: kind for rel, kind, _ in keep}
    layers = []
    for i, paths in enumerate(chunks):
        seen, names = set(), []
        for rel in paths:
            parts = rel.split("/")
            for k in range(1, len(parts) + 1):
                p = "/".join(parts[:k])
                if p not in seen and (k == len(parts) or kinds.get(p) == "d"):
                    seen.add(p)
                    names.append(p)
        lst = os.path.join(tempfile.gettempdir(), f"layer{i}.list")
        with open(lst, "wb") as f:
            f.write(b"\0".join(p.encode("utf-8", "surrogateescape") for p in names) + b"\0")
        path = os.path.join(outdir, f"layer-{i:02d}.tar.gz")
        t = time.time()
        with open(lst + ".err", "wb") as err:
            proc = subprocess.Popen(["tar", "--create", "--file=-", f"--directory={root}", "--null",
                                     "--no-recursion", "--verbatim-files-from", f"--files-from={lst}",
                                     "--numeric-owner", "--format=posix", "--sort=none",
                                     "--pax-option=exthdr.name=%d/PaxHeaders/%f,delete=atime,delete=ctime"],
                                    stdout=subprocess.PIPE, stderr=err)
            with open(path, "wb") as dst:
                info = _pgzip(proc.stdout, dst, threads)
            if proc.wait():
                raise RuntimeError(f"tar failed: {open(lst + '.err').read()[-2000:]}")
        info.update(file=os.path.basename(path), entries=len(names), seconds=round(time.time() - t, 1))
        layers.append(info)
        say(f"{info['file']}: {len(names)} entries, {info['raw_size'] >> 20} MiB raw, "
            f"{info['size'] >> 20} MiB gzip, {info['seconds']} s")
    return layers


def wheel_record(src: dict, member: str) -> list:
    """The lines of the RECORD inside a wheel, read by byte ranges where the server allows it."""
    try:
        return RemoteZip(src["url"], src["size"]).read(member).decode().splitlines()
    except (RuntimeError, ValueError, KeyError, IndexError, struct.error, zlib.error):
        with tempfile.TemporaryDirectory(prefix="nvrecord.", dir="/tmp") as work:
            path = download(src["url"], src["sha256"], os.path.join(work, "wheel"))
            found = [data for _name, *_, data in iter_members(path, "wheel", {member})]
            if not found:
                raise RuntimeError(f"{src['url']} has no {member}")
            return found[0].decode().splitlines()


def installer_files(root: str, rels: list, sources: list, files: dict, index: dict) -> tuple:
    """(the small files the installer wrote, how to rebuild each RECORD). A RECORD is the wheel's own
    list with a few lines of the installer's, so a published image holds the place of each wheel line
    and only the installer's text. The verifier names its tools by these files, so a schedule proven
    in the build counts as proven after an install only with the same ones."""
    texts, records = [], []
    for rel in rels:
        info, base = os.path.split(rel)
        if base not in PIP_WRITTEN:
            continue
        with open(os.path.join(root, rel), encoding="utf-8", newline="") as f:
            text = f.read()
        if base != "RECORD":
            texts.append({"path": rel, "text": text, "mode": files[rel][1]})
            continue
        source, member = index[files[info + "/METADATA"][2]]
        record = {"path": rel, "source": source, "member": os.path.dirname(member) + "/RECORD", "sha256": files[rel][2],
                  "mode": files[rel][1], "end": "\r\n" if "\r\n" in text else "\n"}
        lines = wheel_record(sources[source], record["member"])
        place = {line: i for i, line in enumerate(lines)}
        record["lines"] = [place.get(line, line) for line in text.splitlines()]
        if hashlib.sha256(rebuild_record(lines, record)).hexdigest() != record["sha256"]:
            raise RuntimeError(f"{rel} cannot be rebuilt from its wheel")
        records.append(record)
    return texts, records


def rebuild_record(lines: list, record: dict) -> bytes:
    return "".join((lines[x] if isinstance(x, int) else x) + record["end"] for x in record["lines"]).encode()


def export_image(run_id: str, label: str, wheels: list, archives: list, indexes: list, drop: list,
                 out_mount: str, exec_config: dict, notices: dict, threads: int = 16) -> None:
    """The export build step. It reads the finished image and writes, under out_mount/run_id/label:
    the published layers, restore.json, the build's full listing, the NVIDIA member index and
    meta.json. It changes nothing in the image. Two deploys can build the same image at once, so
    each export writes a folder of its own and marks it complete last (complete_export)."""
    t0 = time.time()
    root = "/"
    outdir = os.path.join(out_mount, run_id, label, f"{time.strftime('%Y%m%d%H%M%S')}-{os.getpid()}-"
                          + hashlib.sha256(os.urandom(16)).hexdigest()[:8])
    os.makedirs(outdir)
    own_source = os.path.abspath(__file__)
    own = {own_source.lstrip("/"), os.path.join(os.path.dirname(own_source), "__pycache__").lstrip("/")}
    skip = set(MODAL_PATHS) | set(RUNTIME_FILES) | set(CACHES) | own | {out_mount.lstrip("/")}
    skip |= {mp for mp in _mount_points() if mp.split("/", 1)[0] not in EMPTY_DIRS}
    entries = walk(root, skip)
    files = listing(root, entries, threads)
    say(f"{label}: listed {len(files)} paths, {sum(e[2] for e in entries) >> 20} MiB, "
        f"in {time.time() - t0:.0f} s")
    with tempfile.TemporaryDirectory(prefix="nvsrc.", dir="/tmp") as work:
        sources, index = collect_sources(wheels, archives, indexes, root, work)
    parts = classify(root, entries, files, index, drop)
    if parts["unexplained"]:
        raise SystemExit(f"{label}: {len(parts['unexplained'])} files in NVIDIA's directories match no "
                         "NVIDIA archive the build used and carry no mark of ours, so the release "
                         "cannot tell whether they may be published:\n  "
                         + "\n  ".join(parts["unexplained"][:60]))
    used = sorted({index[files[rel][2]][0] for rel in parts["restore"]})
    renumber = {old: new for new, old in enumerate(used)}
    spec = {"format": "cudaexplorer/nvidia-restore@2", "label": label,
            "sources": [{k: sources[i][k] for k in ("url", "sha256", "kind", "size") if k in sources[i]}
                        for i in used],
            "files": [{"path": rel, "sha256": files[rel][2], "mode": files[rel][1],
                       "source": renumber[index[files[rel][2]][0]], "member": index[files[rel][2]][1]}
                      for rel in parts["restore"]],
            "bytecode": sorted({rel.replace("/__pycache__/", "/").split(".cpython-")[0] + ".py"
                                for rel in parts["regenerated"] if rel.endswith(".pyc") and ".cpython-" in rel})}
    spec["installer"], spec["records"] = installer_files(root, parts["regenerated"], sources, files, index)
    for record in spec["records"]:
        record["source"] = renumber[record["source"]]
    # The published image's extra layer: this file, its restore list and the notices.
    extra = tempfile.mkdtemp(prefix="nvextra.", dir="/tmp")
    home = os.path.join(extra, HOME.lstrip("/"))
    os.makedirs(home)
    shutil.copy2(own_source, os.path.join(home, "nvidia_parts.py"))
    with open(os.path.join(home, SPEC), "w") as f:
        json.dump(spec, f, indent=0, sort_keys=True)
    for name, text in notices.items():
        dest = os.path.join(extra, NOTICES.lstrip("/"), name)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w") as f:
            f.write(text)
    layers = write_layers(root, parts["keep"], outdir, threads)
    os.makedirs(os.path.join(outdir, "extra"))
    extra_layers = write_layers(extra, walk(extra, set()), os.path.join(outdir, "extra"), 2)
    env = {k: v for k, v in os.environ.items() if not MODAL_ENV.fullmatch(k)}
    if env.get("PYTHONPATH", "").endswith(MODAL_PYTHONPATH_SUFFIX):
        env["PYTHONPATH"] = env["PYTHONPATH"][:-len(MODAL_PYTHONPATH_SUFFIX)]
    restored = set(parts["restore"])
    restore_bytes = sum(e[2] for e in entries if e[0] in restored)
    meta = {"label": label, "run_id": run_id, "env": env, "exec": exec_config,
            "layers": layers, "extra_layers": extra_layers,
            "counts": {k: len(v) for k, v in parts.items()},
            "bytes": {"kept": sum(e[2] for e in parts["keep"]), "restore": restore_bytes},
            "sources": len(spec["sources"]), "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    with gzip.open(os.path.join(outdir, "listing.json.gz"), "wt") as f:
        json.dump(files, f)
    with gzip.open(os.path.join(outdir, "index.json.gz"), "wt") as f:
        json.dump({"sources": [{k: s.get(k) for k in ("url", "sha256", "kind")} for s in sources],
                   "members": {d: list(v) for d, v in index.items()}}, f)
    with gzip.open(os.path.join(outdir, "parts.json.gz"), "wt") as f:
        json.dump({k: (v if k != "keep" else [e[0] for e in v]) for k, v in parts.items()}, f)
    with open(os.path.join(outdir, "COMPLETE"), "w") as f:
        f.write(run_id + "\n")
    say(f"{label}: kept {meta['bytes']['kept'] >> 20} MiB in {len(layers)} layers, restore fetches "
        f"{restore_bytes >> 20} MiB in {len(spec['files'])} files from {len(spec['sources'])} archives; "
        f"{meta['counts']} in {meta['seconds']} s")


# --- Restore ---------------------------------------------------------------------------------

RESTORE_FAILED = "could not fetch NVIDIA's files into a published image"
RESTORE_ADVICE = ("NVIDIA's or PyTorch's download server may be down or refusing requests, or a package may have "
                  "been withdrawn. Try again later, or build every image from source with uv run deploy.py --source")


def compile_bytecode(sources: list) -> None:
    """The bytecode the build had for NVIDIA's and PyTorch's packages. The images never write any at
    run time, so without it each new process would compile torch again."""
    if not sources:
        return
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as names:
        names.write("\n".join(sources) + "\n")
        names.flush()
        # Some packages ship templates that are not valid Python, which a build skips too.
        subprocess.run([sys.executable, "-m", "compileall", "-q", "-j", "0", "--invalidation-mode", "unchecked-hash",
                        "-i", names.name], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def restore(spec_path: str = os.path.join(HOME, SPEC), root: str = "/") -> None:
    """Put NVIDIA's files back where the build had them, each checked against its sha256."""
    t0 = time.time()
    spec = json.load(open(spec_path))
    if spec.get("format") != "cudaexplorer/nvidia-restore@2":
        raise ValueError(f"{spec_path} is not a restore list this script reads")
    by_source = {}
    for f in spec["files"]:
        by_source.setdefault(f["source"], []).append(f)
    work = tempfile.mkdtemp(prefix="nvrestore.", dir="/tmp")
    fetched = {"bytes": 0}

    def put(f, data):
        if hashlib.sha256(data).hexdigest() != f["sha256"]:
            raise RuntimeError(f"{f['path']}: {f['member']} does not match the build's sha256")
        dest = os.path.join(root, f["path"])
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.lexists(dest):
            os.unlink(dest)
        with open(dest, "wb") as out:
            out.write(data)
        os.chmod(dest, f["mode"])

    def one(i):
        src, want = spec["sources"][i], by_source[i]
        names = sorted({f["member"] for f in want})
        if src["kind"] == "wheel" and src.get("size") and len(names) < 400 and "" not in names:
            try:
                z = RemoteZip(src["url"], src["size"])
                need = sum(z.members[n][1] for n in names)
                if need < src["size"] // 2:
                    # Each member is a request of its own, so ask for many at a time.
                    with cf.ThreadPoolExecutor(16) as readers:
                        read = dict(zip(names, readers.map(z.read, names)))
                    fetched["bytes"] += need
                    for f in want:
                        put(f, read[f["member"]])
                    return
            except (RuntimeError, ValueError, KeyError, IndexError, struct.error, zlib.error) as exc:
                say(f"{src['url'].rsplit('/', 1)[-1]}: reading the whole archive ({exc})")
        # Keep the archive's own extension: iter_members unpacks an .xz with xz on every core.
        path = download(src["url"], src["sha256"], os.path.join(work, f"{i:03d}-" + src["url"].rsplit("/", 1)[-1][-80:]))
        fetched["bytes"] += os.path.getsize(path)
        need = {}
        for f in want:
            need.setdefault(f["member"], []).append(f)
        for f in need.pop("", ()):            # the image held the archive itself
            with open(path, "rb") as whole:
                put(f, whole.read())
        for name, _digest, _size, _mode, data in iter_members(path, src["kind"], set(need)):
            for f in need.pop(name, ()):
                put(f, data)
            if not need:
                break
        os.unlink(path)
        if need:
            raise RuntimeError(f"{src['url']} lacks {sorted(need)[:5]}")

    try:
        with cf.ThreadPoolExecutor(12) as pool:
            list(pool.map(one, sorted(by_source)))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for f in spec.get("installer", []):
        with open(os.path.join(root, f["path"]), "w", encoding="utf-8", newline="") as out:
            out.write(f["text"])
        os.chmod(out.name, f["mode"])

    def record(r):
        src = spec["sources"][r["source"]]
        body = rebuild_record(wheel_record(src, r["member"]), r)
        if hashlib.sha256(body).hexdigest() != r["sha256"]:
            raise RuntimeError(f"{r['path']} does not match the build's sha256")
        with open(os.path.join(root, r["path"]), "wb") as out:
            out.write(body)
        os.chmod(out.name, r["mode"])
    with cf.ThreadPoolExecutor(12) as pool:
        list(pool.map(record, spec.get("records", [])))
    if shutil.which("ldconfig"):
        subprocess.run(["ldconfig"], check=False)
    compile_bytecode([p for p in (os.path.join(root, name) for name in spec.get("bytecode", [])) if os.path.isfile(p)])
    say(f"restored {len(spec['files'])} files from {len(spec['sources'])} NVIDIA and PyTorch archives "
        f"({fetched['bytes'] >> 20} MiB fetched) in {time.time() - t0:.1f} s")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("restore", help="fetch NVIDIA's files into this image (an install's layer)")
    r.add_argument("--spec", default=os.path.join(HOME, SPEC))
    a = parser.parse_args(argv)
    try:
        restore(a.spec)
    except Exception as exc:                      # noqa: BLE001 - each cause is named below
        # This runs as an image build step of an install, so the line goes to the install's log.
        raise SystemExit(f"error: {RESTORE_FAILED}: {type(exc).__name__}: {exc}. {RESTORE_ADVICE}") from None


if __name__ == "__main__":
    main()
