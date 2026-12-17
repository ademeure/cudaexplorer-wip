#!/usr/bin/env python3
"""Cut an offline download of the ISA viewer for one architecture.

A download is one folder, packed as one .tar.gz, that runs the real viewer server
(sass-isa/viewer/serve.py, stdlib Python 3) on 127.0.0.1 with our own engine and one
architecture's served schema and sidecars, plus, in the with-corpus version, that
architecture's packed Corpus Search index. `./start` picks a free port, prints the URL and
runs the server in a stripped environment. It contacts no other host and holds no NVIDIA
binary or header (sass-isa/viewer/docs/DOWNLOAD.md).

  scripts/viewer_download.py cut --arch sm_103a --platform linux-x86_64 \\
      --bin-dir DIR [--schemas DIR] [--corpus DIR --catalog DIR --not-for-publication] --out DIR

--schemas is a schema tree whose <arch>/ folder holds schema.json, its served sidecars and
witnesses.json (default: this checkout's sass-isa/schemas). --bin-dir holds sass and seed-gen, and
corpus-index when --corpus is given, and the server's native library (libviewerstore, .so or
.dylib), all built for --platform. --corpus is one packed member (meta.json, kernels.jsonl,
search.v3, aux.v1) that `member` made from an index of sass-isa/tools/build_corpus_index.py.

A download carries the licences of CUDA Explorer's code and data and the notices of the third-party code in it
and in bin/. With a corpus it ships only content that the named source catalog (--catalog) marks
redistributable, with a NOTICES.md that names each corpus source's upstream and licence. A corpus still lacks its sources' licence texts and names the build host's folders, so a cut with --corpus needs
--not-for-publication, and smoke reports such a download as not publishable.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.error
import urllib.request

# the siblings sit beside this file; tests load it by path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from universal_viewer_evidence import PRIMARY_LINKS, canonical_arch  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PLATFORMS = ("linux-x86_64", "macos-arm64")
ENGINE_BINS = ("sass", "seed-gen")
CORPUS_BIN = "corpus-index"
#: the native libraries of scripts/native_libs.py LIBS the download ships, as (stem, its crate here, the folder
#: its loader looks in, in the download, the variable that names another file). The server never calls
#: rsi_core.identity's walk_tree or batch_stat_digests, so it never loads libidwalk.
NATIVE_LIBS = (
    ("viewerstore", "sass-isa/native/viewerstore", "sass-isa/native/viewerstore", "VIEWER_NATIVE_STORE_LIB"),)
#: the load of each NATIVE_LIBS library through the download's own loader (its path variable is set), which
#: checks its ABI, its lib.rs, its port stamp and the modcombo constants it bakes in, and exits with the
#: loader's reason when it refuses
NATIVE_PROBE = ("import sys; sys.path[:0] = sys.argv[1:]; import viewerstore\n"
                "try:\n    viewerstore.library()\nexcept RuntimeError as e:\n    sys.exit(str(e))")
#: the port stamp the download's own loader computes from its shipped Python, which a cut for another platform
#: compares with the REF_SHA beside the library and looks for in it
STAMP_PROBE = "import sys; sys.path[:0] = sys.argv[1:]; import viewerstore; print(viewerstore.LIB.ref_sha())"
#: what a cut for another platform reads, since it cannot load the library there: its header (platform_images)
#: for each platform, an x86-64 ELF shared object or an arm64 Mach-O dylib, alone or as the arm64 slice of a
#: universal file
EM_X86_64, ET_DYN = 0x3E, 3
CPU_TYPE_ARM64, MH_DYLIB = 0x0100000C, 6
CORPUS_FILES = ("meta.json", "kernels.jsonl", "search.v3", "aux.v1")
NOTICES = "NOTICES.md"
# The licences and notices every download carries, from this checkout, under the same paths: the root LICENSE
# names sass-isa/LICENSE, and THIRD_PARTY_NOTICES.md names licenses/, whose rust-crates.txt covers bin/.
LICENSE_FILES = ("LICENSE", "sass-isa/LICENSE", "THIRD_PARTY_NOTICES.md", "licenses")
# The one catalog source whose files quote other projects' files. Their licence texts and copyright notices are
# THIRD_PARTY_LICENSES.md beside the catalog folder, which a download holding that source ships under this name.
CURATED_SOURCE = "curated_selfcontained"
CURATED_LICENSES = "THIRD_PARTY_LICENSES.md"

# aux.v1's layout and kinds (sass-isa/regen-rs/crates/corpus-index/src/lib.rs)
AUX_MAGIC = b"SASSAUX1"
AUX_KINDS = (("ptx", "txt"), ("linemap", "json"), ("src", "txt"), ("srcmap", "json"))
# The parts of a corpus kernel's page a download member keeps. The line map ties SASS to PTX
# lines, so it goes with the PTX.
MEMBER_PARTS = {
    "all": {"ptx", "linemap", "src", "srcmap"},
    "source": {"src", "srcmap"},
}
MEMBER_FORMAT = "cuda-explorer-viewer-download-member@1"
MEMBER_STAMP = "download-member.json"
# A member keeps a source file's text only when it sits under one of the given source roots, its
# path is not a CUDA toolkit header's, and it does not end in one of the toolkit's own headers'
# paths relative to its include folder (cuda_fp16.h, crt/mma.hpp, cooperative_groups/details/sync.h).
# Toolkit header paths: a toolkit's include tree (/usr/local/cuda-13.5/targets/x86_64-linux/include/...,
# /usr/local/cuda/bin/../targets/...), a pip wheel's (site-packages/nvidia/), a distro's /usr/include.
TOOLKIT_PATH = re.compile(r"/cuda(-[0-9.]+)?/(bin/\.\./)?(targets/[^/]+/)?include/|/site-packages/nvidia/"
                          r"|^/usr/include/")
# The one toolkit include folder whose headers a kept file may share paths with: open source on GitHub.
TOOLKIT_OPEN_DIR = "cccl"

# The one tools/migrate/ file the server reads: variant_resolve.py loads ctllaw.py by path to apply a
# schema's control_legality table, which the 13.5 schemas carry. It imports nothing.
MIGRATE_FILES = ("replay/decoder/ctllaw.py",)
# Parts of the viewer and tools trees the server never reads: tests, docs, offline
# builders, migration replays (but MIGRATE_FILES), and the scheduler bundle's default artifacts, which
# bundle_pins.py installs into a data folder a download has none of.
SKIP_NAMES = {"__pycache__", ".pytest_cache", "tests", "docs", "migrate", "frontier",
              "bundle_artifacts"}
SKIP_SUFFIXES = (".pyc", ".pyo", ".md")


class CutError(RuntimeError):
    """A cut refused, with the reason."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_code_tree(source: Path, destination: Path, arch: str) -> None:
    """Copy one code tree, following links, without tests, docs or other arches' f2fp indexes."""
    def ignore(directory: str, names: list[str]) -> set[str]:
        skipped = {n for n in names if n in SKIP_NAMES or n.endswith(SKIP_SUFFIXES)}
        if os.path.basename(directory) == "db":
            skipped |= {n for n in names
                        if n.startswith("f2fp_index.") and n != f"f2fp_index.{arch}.json.gz"}
        return skipped

    shutil.copytree(source, destination, symlinks=False, ignore=ignore)


def stage_code(stage: Path, arch: str) -> None:
    """The viewer, its tools and rsi_core, from this checkout."""
    sass_isa = stage / "sass-isa"
    copy_code_tree(REPO / "sass-isa" / "viewer", sass_isa / "viewer", arch)
    copy_code_tree(REPO / "sass-isa" / "tools", sass_isa / "tools", arch)
    for name in MIGRATE_FILES:
        target = sass_isa / "tools" / "migrate" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / "sass-isa" / "tools" / "migrate" / name, target)
    copy_code_tree(REPO / "sass-isa" / "timing", sass_isa / "timing", arch)   # the Timing law page
    # the flat primary assets in the checkout are its own copies; the download serves the
    # staged schema tree's, so each flat name becomes a link to schemas/<arch>/ or goes
    viewer = sass_isa / "viewer"
    for name in ("schema.json", *PRIMARY_LINKS):
        for flat in (viewer / name, viewer / f"{name}.gz"):
            if flat.exists() or flat.is_symlink():
                flat.unlink()
    for name in ("schema.json", *PRIMARY_LINKS):
        for suffix in ("", ".gz"):
            if (sass_isa / "schemas" / arch / f"{name}{suffix}").is_file():
                (viewer / f"{name}{suffix}").symlink_to(
                    Path("..") / "schemas" / arch / f"{name}{suffix}")


def stage_schemas(stage: Path, schemas: Path, arch: str) -> dict:
    """One arch's folder of the schema tree: its schema, served sidecars and witness file."""
    served = schemas / arch
    for name in ("schema.json", "witnesses.json"):
        if not (served / name).is_file():
            raise CutError(f"{served} has no {name}")
    target = stage / "sass-isa" / "schemas" / arch
    shutil.copytree(served, target, symlinks=False)
    schema = json.loads((target / "schema.json").read_text())
    if canonical_arch(str(schema.get("arch") or "")) != arch:
        raise CutError(f"{served}/schema.json is not an {arch} schema")
    return {"schema_sha256": sha256_file(target / "schema.json"),
            "variants": len(schema.get("variants") or ())}


def stage_bins(stage: Path, bin_dir: Path, with_corpus: bool) -> dict:
    names = ENGINE_BINS + ((CORPUS_BIN,) if with_corpus else ())
    out = stage / "bin"
    out.mkdir()
    shas = {}
    for name in names:
        source = bin_dir / name
        if not (source.is_file() and os.access(source, os.X_OK)):
            raise CutError(f"{source} is not an executable file")
        shutil.copy2(source, out / name)
        shas[name] = sha256_file(out / name)
    if (bin_dir / "BUILD.json").is_file():     # where a platform's binaries were built from
        shutil.copy2(bin_dir / "BUILD.json", out / "BUILD.json")
    return shas


def host_platform() -> "str | None":
    """This machine's entry of PLATFORMS, or None: the libraries of only that platform can be loaded here."""
    return {("linux", "x86_64"): "linux-x86_64", ("darwin", "arm64"): "macos-arm64"}.get(
        (sys.platform, os.uname().machine))


def stage_native_libs(stage: Path, bin_dir: Path, platform: str, repo: Path = REPO) -> dict:
    """Each NATIVE_LIBS library, built for --platform, from --bin-dir to where its loader looks, beside its crate's
    src/, whose lib.rs its loader checks it against, and REF_SHA, its port stamp. Without it the server's store
    raises at first use, so a cut without it refuses. A cut for this machine's platform then loads each through the
    download's own loader and refuses one that is stale or invalid; another platform's cannot be loaded here, so the
    cut refuses one that is not a whole library of that platform's kind and CPU, or that does not hold the port stamp
    its Python gives and the lib.rs beside it (foreign_lib_problem), and says that its smoke there is the full
    check."""
    ext = "dylib" if platform.startswith("macos") else "so"
    shas = {}
    for stem, crate, there, _env in NATIVE_LIBS:
        source = bin_dir / f"lib{stem}.{ext}"
        if not source.is_file():
            raise CutError(f"{source} is missing: build it for {platform} from {crate} "
                           f"(make {stem}-native there) and put it in --bin-dir")
        shutil.copytree(repo / crate / "src", stage / there / "src")
        shutil.copy2(repo / crate / "REF_SHA", stage / there / "REF_SHA")
        (stage / there / "target/release").mkdir(parents=True)
        shutil.copy2(source, stage / there / "target/release" / source.name)
        shas[source.name] = sha256_file(source)
    if platform != host_platform():
        problem = foreign_lib_problem(stage, platform)
        if problem:
            raise CutError(f"a native library in --bin-dir is not a {platform} build of this checkout's sources: "
                           f"{problem}; build it for {platform} from this checkout")
        print(f"viewer_download: the native libraries for {platform} cannot be loaded on this machine, so the cut "
              f"checked their headers, REF_SHA and lib.rs only: run `viewer_download.py smoke` on {platform}",
              file=sys.stderr)
        return shas
    problem = native_libs_problem(stage)
    if problem:
        raise CutError(f"a native library in --bin-dir does not load with its stamp against this checkout's sources "
                       f"(stale, or not a library): {problem}; rebuild it here with make <name>-native")
    return shas


#: the glibc requirements a library can name without a number, with the first glibc that meets each where this
#: tool knows it: packed relative relocations (-z pack-relative-relocs) need 2.36's loader
GLIBC_TAGS = {"GLIBC_ABI_DT_RELR": (2, 36)}


def glibc_needed(stage: Path) -> "str | None":
    """The glibc the staged Linux libraries need, as the README says it ("glibc 2.34 or newer"), or None. Python
    loads the store's library, so it cannot be static as the engine is, and one built on the cutting host binds
    symbol versions of that host's glibc (sass-isa/viewer/docs/DOWNLOAD.md names the build for old glibc). It is the
    highest numbered GLIBC_x.y version a library names. A requirement named without a number (GLIBC_ABI_...) counts
    as its version when GLIBC_TAGS knows it, and is named itself otherwise, so the README never passes one over.
    A byte search: a version named only in text reads as needed, which errs high."""
    found, tags = set(), set()
    for stem, _crate, there, _env in NATIVE_LIBS:
        for lib in (stage / there / "target/release").glob(f"lib{stem}.so"):
            data = lib.read_bytes()
            found |= {(int(a), int(b)) for a, b in re.findall(rb"GLIBC_(\d+)\.(\d+)", data)}
            tags |= {t.decode() for t in re.findall(rb"GLIBC_ABI_\w+", data)}
    found |= {GLIBC_TAGS[t] for t in tags if t in GLIBC_TAGS}
    unknown = sorted(tags - set(GLIBC_TAGS))
    if not found and not unknown:
        return None
    floor = "glibc {}.{} or newer".format(*max(found)) if found else "a glibc"
    return floor + (f" (one that provides {', '.join(unknown)})" if unknown else "")


def _u32(data: bytes, at: int, order: str) -> int:
    return int.from_bytes(data[at:at + 4], order)


def _thin_arm64_dylib(data: bytes) -> bool:
    """Whether ``data`` begins with a whole 32-byte thin 64-bit Mach-O header (little-endian) of an arm64 dylib
    whose load commands (sizeofcmds bytes after the header) lie inside ``data``."""
    return (len(data) >= 32 and data[:4] == b"\xcf\xfa\xed\xfe" and _u32(data, 4, "little") == CPU_TYPE_ARM64
            and _u32(data, 12, "little") == MH_DYLIB and 32 + _u32(data, 20, "little") <= len(data))


def platform_images(data: bytes, platform: str) -> list:
    """The images in ``data`` that ``platform``'s loader would map, or [] when ``data`` is not a library for it.
    linux-x86_64: the whole file, when it has a whole 64-byte ELF header of a 64-bit little-endian shared object
    (ET_DYN) for x86-64 whose program header table (e_phnum entries of e_phentsize bytes at e_phoff) lies inside the
    file. macos-arm64: the whole file, when it is a thin arm64 Mach-O dylib whose load commands lie inside it; or,
    in a universal file (magic cafebabe, or cafebabf for lipo -fat64's 64-bit table, both big-endian) whose whole
    table lies inside the file, each arm64 entry's slice, when there is one and each such slice is nonempty, lies
    inside the file and is itself such a thin arm64 Mach-O dylib."""
    if platform == "linux-x86_64":
        def le(lo: int, hi: int) -> int:
            return int.from_bytes(data[lo:hi], "little")
        whole = (len(data) >= 64 and data[:4] == b"\x7fELF" and data[4] == 2 and data[5] == 1     # ELFCLASS64, LSB
                 and le(16, 18) == ET_DYN and le(18, 20) == EM_X86_64
                 and le(32, 40) + le(56, 58) * le(54, 56) <= len(data))    # e_phoff + e_phnum * e_phentsize
        return [data] if whole else []
    if _thin_arm64_dylib(data):
        return [data]
    if data[:4] not in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf") or len(data) < 8:
        return []
    wide = data[3] == 0xBF                     # entries: cputype, cpusubtype, offset, size, align (and reserved)
    entry, count = (32 if wide else 20), _u32(data, 4, "big")
    if 8 + count * entry > len(data):
        return []
    slices = []
    for i in range(count):
        at = 8 + i * entry
        if _u32(data, at, "big") != CPU_TYPE_ARM64:
            continue
        if wide:
            offset, size = int.from_bytes(data[at + 8:at + 16], "big"), int.from_bytes(data[at + 16:at + 24], "big")
        else:
            offset, size = _u32(data, at + 8, "big"), _u32(data, at + 12, "big")
        piece = data[offset:offset + size]
        if not (offset and size and offset + size <= len(data) and _thin_arm64_dylib(piece)):
            return []
        slices.append(piece)
    return slices


def foreign_lib_problem(root: Path, platform: str) -> "str | None":
    """None when each NATIVE_LIBS library under ``root`` is a ``platform`` library (platform_images), the port stamp
    the download's own Python gives (staged_stamp) is the REF_SHA beside it, and each image in it holds that stamp
    and the exact lib.rs bytes beside it, else what is wrong. The library embeds both (REF_SHA and src/lib.rs
    include_str!), and both land as plain bytes in every target's read-only data, so a library built from another
    lib.rs or port stamp is refused on every platform, and so is a ported function changed since REF_SHA was
    written. These are searches, not the loader's checks, which the smoke there runs (sass-isa/viewer/docs/
    DOWNLOAD.md names what they miss)."""
    stamp = None
    for stem, _crate, there, _env in NATIVE_LIBS:
        lib = next((root / there / "target/release").glob(f"lib{stem}.*"))
        data = lib.read_bytes()
        images = platform_images(data, platform)
        if not images:
            kind = ("an x86-64 ELF shared object" if platform == "linux-x86_64" else
                    "an arm64 Mach-O dylib, alone or as the arm64 slice of a whole universal file")
            return f"{lib.name} is not a {platform} library: it is not {kind} (it begins {data[:20].hex()})"
        ref_sha = (root / there / "REF_SHA").read_text().strip()
        stamp = stamp or staged_stamp(root)
        if stamp != ref_sha:
            return (f"the download's Python gives the port stamp {stamp[:12]}, not the REF_SHA {ref_sha[:12]} beside "
                    f"{lib.name}: a ported function changed since REF_SHA was written, so the library is stale")
        lib_rs = (root / there / "src/lib.rs").read_bytes()
        for image in images:
            if stamp.encode() not in image:
                return f"{lib.name} does not hold the REF_SHA {ref_sha[:12]} beside it (stale)"
            if lib_rs not in image:
                return f"{lib.name} does not hold the lib.rs beside it (built from another lib.rs: stale)"
    return None


def staged_stamp(root: Path) -> str:
    """The port stamp the download's own loader computes from the Python it ships (viewerstore.LIB.ref_sha()), in one
    -B process on the download, so no bytecode lands in it."""
    r = subprocess.run([sys.executable, "-B", "-c", STAMP_PROBE, os.fspath(root / "sass-isa/tools"),
                        os.fspath(root / "sass-isa")], env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True,
                       timeout=120)
    if r.returncode != 0:
        raise CutError(f"the download's viewerstore does not give its port stamp: {(r.stdout + r.stderr).strip()[-600:]}")
    return r.stdout.strip()


def native_libs_problem(root: Path) -> "str | None":
    """None when the download's own loaders load each NATIVE_LIBS library with its stamp, else what refused, which
    is never empty: a load that a signal ended prints nothing. -B, so the load leaves no bytecode in the download."""
    env = {"PATH": "/usr/bin:/bin"}
    for stem, _crate, there, lib_env in NATIVE_LIBS:
        found = sorted((root / there / "target/release").glob(f"lib{stem}.*"))
        if not found:
            return f"{there}/target/release holds no lib{stem}"
        env[lib_env] = os.fspath(found[0])
    r = subprocess.run([sys.executable, "-B", "-c", NATIVE_PROBE, os.fspath(root / "sass-isa/tools"),
                        os.fspath(root / "sass-isa")], env=env, capture_output=True, text=True, timeout=120)
    if r.returncode == 0:
        return None
    return (r.stdout + r.stderr).strip()[-600:] or f"the load ended with code {r.returncode} and printed nothing"


def read_aux(path: Path) -> tuple[dict, int]:
    """aux.v1's manifest and the offset of its first frame (corpus-index auxpack.rs)."""
    with path.open("rb") as fh:
        if fh.read(8) != AUX_MAGIC:
            raise CutError(f"{path} is not an aux.v1 file")
        length = int.from_bytes(fh.read(4), "little")
        return json.loads(fh.read(length)), 12 + length


def toolkit_header_names(include: Path) -> frozenset:
    """A CUDA toolkit's own headers, as paths relative to its include folder (names only; no text
    is read)."""
    if not (include / "cuda_runtime.h").is_file():
        raise CutError(f"{include} is not a CUDA toolkit include folder (no cuda_runtime.h)")
    return frozenset(rel for p in include.rglob("*") if p.is_file()
                     for rel in [p.relative_to(include).as_posix()]
                     if rel.split("/", 1)[0] != TOOLKIT_OPEN_DIR)


def source_file_kept(name: str, roots: tuple, toolkit_names: frozenset) -> bool:
    parts = name.split("/")
    tails = {"/".join(parts[-n:]) for n in range(1, len(parts) + 1)}
    return name.startswith(roots) and not TOOLKIT_PATH.search(name) and not tails & toolkit_names


def filter_source_block(block: bytes, keep) -> tuple[bytes, list]:
    """One kernel's source block with only the files keep(name) allows, padded with spaces to its
    old length so no offset in kernels.jsonl moves; and the names that went."""
    files = json.loads(block.replace(b"\x00", b"").strip())
    gone = [name for name in files if not keep(name)]
    if not gone:
        return block, []
    new = json.dumps({n: v for n, v in files.items() if keep(n)}, ensure_ascii=False,
                     separators=(",", ":")).encode()
    if len(new) > len(block):
        raise CutError("a filtered source block grew; refusing to move offsets")
    return new + b" " * (len(block) - len(new)), gone


def rebuild_source_shard(raw: bytes, blocks: list, keep) -> tuple[bytes, list]:
    """One source shard rebuilt from spaces and its kernels' filtered blocks at their offsets, so a
    byte no kernel names, which no filter reads, never reaches a download; and each block's gone
    names."""
    new = bytearray(b" " * len(raw))
    gone = []
    for start, end in blocks:
        block, names = filter_source_block(raw[start:end], keep)
        new[start:end] = block
        gone.append(names)
    return bytes(new), gone


def redistribution_problem(meta: dict) -> "str | None":
    """Why an index's meta.json may not go into a download, or None. It must be built with
    --redistributable, which keeps only the sources whose SASS the source catalog marks redistributable, and
    without --keep-arr, which keeps all-rights-reserved sources too."""
    if meta.get("redistributable_filter") is not True:
        return (f"redistributable_filter is {meta.get('redistributable_filter')!r}, not true: rebuild the index "
                "with build_corpus_index.py --redistributable, so that it holds only sources whose SASS may be "
                "published")
    if meta.get("redistributable_keep_arr") is True:
        return ("the index was built with --keep-arr, which keeps the SASS and source text of all-rights-reserved "
                "sources, and no one may republish those: rebuild it without --keep-arr")
    return None


def make_member(args: argparse.Namespace) -> dict:
    """A download-ready copy of one packed corpus member: meta.json, search.v3 and kernels.jsonl unchanged, and
    aux.v1 repacked with only the asked parts and with no CUDA toolkit header text. It refuses an index that is not
    a redistributable build (redistribution_problem). meta.json keeps the build host's paths, because the viewer's
    witness binding hashes its corpus path, so a corpus download is not for publication."""
    source = args.source.expanduser().resolve()
    out = args.out.expanduser().resolve()
    tool = args.corpus_index_bin.expanduser().resolve()
    kinds = MEMBER_PARTS[args.parts]
    roots = tuple(os.fspath(r).rstrip("/") + "/" for r in args.source_root)
    if "src" in kinds and not roots:
        raise CutError("--parts keeps source text, so name at least one --source-root")
    if out.exists():
        raise CutError(f"{out} already exists")
    for name in CORPUS_FILES:
        if not (source / name).is_file():
            raise CutError(f"{source} lacks {name}")
    meta = json.loads((source / "meta.json").read_text())
    problem = redistribution_problem(meta)
    if problem:
        raise CutError(f"{source / 'meta.json'}: {problem}")
    toolkit_names = toolkit_header_names(args.toolkit_include) if "src" in kinds else frozenset()
    out.mkdir(parents=True)
    for name in ("meta.json", "kernels.jsonl", "search.v3"):
        shutil.copy2(source / name, out / name)
    manifest, offset = read_aux(source / "aux.v1")
    work = out / "aux-sources"
    work.mkdir()
    shutil.copy2(source / "kernels.jsonl", work / "kernels.jsonl")
    extensions = dict(AUX_KINDS)
    with (source / "aux.v1").open("rb") as fh:
        for entry in manifest["entries"]:
            fh.seek(offset)
            frame = fh.read(entry["compressed_bytes"])
            offset += entry["compressed_bytes"]
            if entry["kind"] not in kinds:
                continue
            raw = subprocess.run(["zstd", "-d", "-q", "-c", "--memory=128MB"], input=frame,
                                 capture_output=True, check=True, timeout=600).stdout
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise CutError(f"aux {entry['kind']} shard {entry['shard']} does not match its sha256")
            directory = work / entry["kind"]
            directory.mkdir(exist_ok=True)
            (directory / f"{entry['shard']:02d}.{extensions[entry['kind']]}").write_bytes(raw)
    dropped_files = touched_kernels = 0
    dropped_names: set = set()
    keep = lambda name: source_file_kept(name, roots, toolkit_names)  # noqa: E731
    if "src" in kinds:
        blocks: dict[int, list] = {}
        for line in (source / "kernels.jsonl").open():
            rec = json.loads(line)
            if "src_off" in rec:
                blocks.setdefault(rec.get("src_shard", rec["shard"]), []).append(
                    (rec["src_off"], rec["src_off"] + rec["src_len"]))
        for path in sorted((work / "src").glob("*")):     # none when the index has no source text
            data, gone = rebuild_source_shard(path.read_bytes(), blocks.get(int(path.name.split(".")[0]), []), keep)
            path.write_bytes(data)
            dropped_files += sum(len(g) for g in gone)
            dropped_names.update(name for g in gone for name in g)
            touched_kernels += sum(1 for g in gone if g)
    subprocess.run([os.fspath(tool), "pack-aux", os.fspath(work), "-o", os.fspath(out / "aux.v1"),
                    "--workers", "8"], check=True, timeout=3600, stdout=subprocess.DEVNULL)
    subprocess.run([os.fspath(tool), "verify-aux", os.fspath(out / "aux.v1"), "--workers", "8"],
                   check=True, timeout=3600, stdout=subprocess.DEVNULL)
    shutil.rmtree(work)
    record = {"format": MEMBER_FORMAT, "source": os.fspath(source),
              "source_aux_sha256": sha256_file(source / "aux.v1"), "parts": args.parts,
              "aux_kinds": sorted(kinds), "source_roots": list(roots),
              "toolkit_filter": TOOLKIT_PATH.pattern, "toolkit_header_names": len(toolkit_names),
              "toolkit_files_dropped": dropped_files, "kernels_touched": touched_kernels,
              "distinct_files_dropped": len(dropped_names),
              "files": {name: sha256_file(out / name) for name in CORPUS_FILES},
              "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "dropped-source-files.txt").write_text("".join(f"{n}\n" for n in sorted(dropped_names)))
    (out / MEMBER_STAMP).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps(record, indent=1, sort_keys=True))
    return record


@dataclass(frozen=True, slots=True)
class CorpusSource:
    """One source a corpus member holds SASS and source text of, as the source catalog states it."""
    name: str            # as the index's meta.json selects it
    catalog_name: str    # its catalog entry's name, the successor's for a renamed source
    upstream: str
    licence: str


def read_catalog(catalog: Path) -> dict:
    """{source name: its table} for each source in the catalog (catalog/*.toml), and for each retired name
    an index built from an older catalog may select (catalog/retired/*.toml): a renamed one takes its successor's
    table, and a removed one keeps its own, with its licence and verdict. Any other name is unknown."""
    def tables(folder: Path, kind: str) -> list:
        found = []
        for path in sorted(folder.glob("*.toml")):
            with path.open("rb") as fh:
                found += tomllib.load(fh).get(kind, [])
        return found

    current = {str(t["name"]): t for t in tables(catalog, "source") if t.get("name")}
    known = dict(current)
    for old in tables(catalog / "retired", "renamed"):
        if old.get("name") and old.get("successor") in current:
            known.setdefault(str(old["name"]), current[old["successor"]])
    for gone in tables(catalog / "retired", "removed"):
        if gone.get("name"):
            known.setdefault(str(gone["name"]), gone)
    return known


def catalog_upstream(entry: dict) -> str:
    """Where a catalog source comes from, from the fields its kind requires. A removed source keeps no kind and
    records none."""
    kind = entry.get("kind")
    if kind == "git":
        return str(entry.get("repo"))
    if kind == "url":
        return str(entry.get("url"))
    if kind == "hf_so":
        return f"https://huggingface.co/{entry.get('hf_repo')}"
    if kind == "pypi_wheel":
        package = entry.get("package")
        if entry.get("index_url"):
            return f"{entry['index_url']} (package {package})"
        return f"https://pypi.org/project/{package}/"
    if kind in ("local", "synth_ingest"):
        return f"the catalog's own files, {entry.get('path')}"
    if kind == "synth":
        return f"generated by the catalog's {entry.get('generator')}"
    if kind is None:
        return "none recorded (removed from the catalog)"
    return "not stated in the catalog"


def corpus_sources(meta: dict, catalog: Path) -> list[CorpusSource]:
    """Each source an index's meta.json selects, with its upstream and licence as the catalog states them.
    A download ships each one's SASS and source text, so a source the catalog does not know, gives no licence or
    does not mark redistributable for both is refused by name."""
    names = meta.get("selected_sources")
    if not names or not isinstance(names, list):
        raise CutError("the member's meta.json names no selected_sources, so the download cannot say whose content "
                       "it holds")
    known = read_catalog(catalog)
    found = []
    for name in names:
        entry = known.get(name) if isinstance(name, str) else None
        if entry is None:
            raise CutError(f"the member holds source {name}, which the catalog {catalog} does not know")
        licence = entry.get("license")
        if not isinstance(licence, str) or licence.strip() in ("", "UNKNOWN"):
            raise CutError(f"the member holds source {name}, which has no licence in the catalog")
        verdict = entry.get("redistributable")
        if not (isinstance(verdict, dict) and verdict.get("sass") is True and verdict.get("source") is True):
            raise CutError(f"the member holds source {name}, whose SASS and source the catalog does not "
                           "mark redistributable")
        found.append(CorpusSource(name, str(entry.get("name", name)), catalog_upstream(entry), licence))
    return found


@dataclass(frozen=True, slots=True)
class Member:
    """A corpus member that check_member passed: its folder, meta.json, stamp and sources."""
    folder: Path
    meta: dict
    stamp: dict
    sources: list[CorpusSource]


def check_member(corpus: Path, arch: str, catalog: Path) -> Member:
    """Every refusal a corpus member can earn, run before a cut stages anything, so a refused cut leaves no folder:
    another arch's member, an index that may not ship (redistribution_problem), a member this tool's member step
    did not write or whose files changed since, and a source the catalog does not let it ship (corpus_sources)."""
    meta_path = corpus / "meta.json"
    if not meta_path.is_file():
        raise CutError(f"{corpus} lacks meta.json")
    meta = json.loads(meta_path.read_text())
    if [canonical_arch(a) for a in meta.get("selected_arches") or ()] != [arch]:
        raise CutError(f"{corpus} is not a one-arch {arch} member")
    problem = redistribution_problem(meta)
    if problem:
        raise CutError(f"{meta_path}: {problem}")
    stamp_path = corpus / MEMBER_STAMP
    if not stamp_path.is_file():
        # a live member's source text holds CUDA toolkit header lines
        raise CutError(f"{corpus} was not made by `viewer_download.py member`")
    stamp = json.loads(stamp_path.read_text())
    if stamp.get("format") != MEMBER_FORMAT:
        raise CutError(f"{stamp_path} is not a {MEMBER_FORMAT} stamp; make the member again")
    missing = [k for k in ("files", "parts", "source", "source_aux_sha256", "toolkit_files_dropped") if k not in stamp]
    if missing:
        raise CutError(f"{stamp_path} lacks {', '.join(missing)}; make the member again")
    for name in CORPUS_FILES:     # the filter's guarantee holds only for the bytes it wrote
        if not (corpus / name).is_file():
            raise CutError(f"{corpus} lacks {name}")
        if sha256_file(corpus / name) != stamp["files"].get(name):
            raise CutError(f"{corpus / name} is not the file the member step wrote")
    return Member(corpus, meta, stamp, corpus_sources(meta, catalog))


def stage_corpus(stage: Path, member: Member, arch: str) -> dict:
    """The checked member's four files, and its stamp without the folders it was read from, in corpus/<arch>/."""
    target = stage / "corpus" / arch
    target.mkdir(parents=True)
    for name in CORPUS_FILES:
        shutil.copy2(member.folder / name, target / name)
        # hashed again, so the download holds the bytes the stamp binds even if the member changed after the check
        if sha256_file(target / name) != member.stamp["files"].get(name):
            raise CutError(f"{member.folder / name} is not the file the member step wrote")
    # the stamp says what the member was made from, by hash; the folders it was read from are the build box's
    shipped = {k: v for k, v in member.stamp.items() if k not in ("source", "source_roots")}
    (target / MEMBER_STAMP).write_text(json.dumps(shipped, indent=1, sort_keys=True) + "\n")
    meta, stamp = member.meta, member.stamp
    return {"kernels": meta.get("kernels"), "instructions": meta.get("instructions"),
            "ptx_kernels": meta.get("ptx_kernels"), "srcmap_kernels": meta.get("srcmap_kernels"),
            "built_at": meta.get("built_at"), "parts": stamp["parts"], "source": stamp["source"],
            "source_aux_sha256": stamp["source_aux_sha256"], "made_utc": stamp.get("made_utc", "?"),
            "toolkit_files_dropped": stamp["toolkit_files_dropped"]}


START = r'''#!/bin/sh
# Start the offline ISA viewer: ./start [PORT]. It serves on 127.0.0.1 only and prints its URL.
# Ctrl-C stops it. Caches stay in ./state, so deleting this folder removes everything.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
# The server needs Python 3.11 or newer (tomllib); macOS's /usr/bin/python3 is 3.9.
python=""
for candidate in python3.15 python3.14 python3.13 python3.12 python3.11 python3 \
    /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  found=$(command -v "$candidate" 2>/dev/null) || continue
  if "$found" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
    python=$found
    break
  fi
done
if [ -z "$python" ]; then
  echo "start: this needs Python 3.11 or newer, and none was found." >&2
  echo "       On macOS: brew install python@3.12 (or the installer from python.org)." >&2
  exit 1
fi
port=${1:-$("$python" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')}
mkdir -p "$here/state/home" "$here/state/cache"
echo "ISA viewer (@ARCH@): http://127.0.0.1:$port/"
# Temp files go to the person's own TMPDIR (macOS: a short private folder the system cleans), not
# into this folder, because a Unix socket path may be at most 104 bytes on macOS. exec, so the
# server is this process and a signal to it stops the server.
exec env -i \
  PATH=/usr/bin:/bin \
  HOME="$here/state/home" TMPDIR="${TMPDIR:-/tmp}" XDG_CACHE_HOME="$here/state/cache" \
  LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ=UTC PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
  VIEWER_HOST=127.0.0.1 VIEWER_PORT="$port" VIEWER_ARCH=@ARCH@ SYNTH_ARCH=@SYNTH_ARCH@ \
  VIEWER_SCHEMAS_DIR="$here/sass-isa/schemas" \
  SASS_ISA_SCHEMA="$here/sass-isa/schemas/@ARCH@/schema.json" \
  VIEWER_WITNESSES_MAP="@ARCH@=$here/sass-isa/schemas/@ARCH@/witnesses.json" \
  SASS_ASSEMBLE_ORACLE_VERIFY=0 \
  NVDISASM="$here/state/no-nvdisasm" \
  @ENGINE_ENV@ \
  SYNTH_RUST_PROBE_BIN="$here/bin/seed-gen" \
  @CORPUS_ENV@ \
  "$python" "$here/sass-isa/viewer/serve.py"
'''


def write_start(stage: Path, arch: str, with_corpus: bool) -> None:
    """./start, which runs the staged server with only the settings it needs."""
    sys.path.insert(0, os.fspath(REPO / "core"))
    from rsi_core import paths  # noqa: PLC0415  (the engine's names, so no alias disagrees)
    engine_env = " ".join(f'{name}="$here/bin/sass"' for name in sorted(paths.SASS_BIN_ENV))
    if with_corpus:
        corpus_env = (f'CORPUS_INDEXES="$here/corpus/{arch}" CORPUS_INDEX_BIN="$here/bin/corpus-index" '
                      "VIEWER_PACKED_POINT_HELPER=0")
    else:
        corpus_env = "VIEWER_CORPUS_EXPECTED=0"
    # synthlib's process arch, spelled as its tools spell it (sm_100a is SM100a); unset, it defaults to SM103a
    # and says so on the person's terminal
    synth_arch = "SM" + arch.removeprefix("sm_")
    text = (START.replace("@SYNTH_ARCH@", synth_arch).replace("@ARCH@", arch)
            .replace("@ENGINE_ENV@", engine_env).replace("@CORPUS_ENV@", corpus_env))
    path = stage / "start"
    path.write_text(text)
    path.chmod(0o755)


def git_head() -> str:
    """HEAD, and whether the code a download copies differs from it."""
    try:
        def git(*args):
            return subprocess.run(["git", "-C", os.fspath(REPO), *args], check=True,
                                  capture_output=True, text=True, timeout=30).stdout.strip()
        head = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--", "sass-isa/viewer", "sass-isa/tools", "sass-isa/timing",
                    "core/rsi_core",
                    *(crate for _stem, crate, _there, _env in NATIVE_LIBS),
                    "scripts/viewer_download.py", "scripts/universal_viewer_evidence.py")
        return head + (" plus uncommitted changes" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def write_readme(stage: Path, info: dict) -> None:
    corpus = info.get("corpus")
    glibc = info.get("glibc_needed")       # the store's native library, on Linux
    lines = [
        f"ISA viewer for {info['arch']}, offline ({info['platform']})",
        "",
        *(["NOT FOR PUBLICATION: this copy's corpus lacks its sources' licence texts and names folders of the",
           "host it was built on. Do not share it.", ""] if corpus else []),
        "Start it with ./start, then open the URL it prints. It needs Python 3.11 or newer"
        + (f", {glibc}" if glibc else "") + " and",
        "nothing else, serves on 127.0.0.1 only, and contacts no other host.",
        "",
        "What it was cut from",
        f"  viewer code:  CUDA Explorer commit {info['code_commit']}",
        f"  schema:       the {info['arch']} schema of the schema tree {Path(info['schemas']).name}/",
        f"                sha256 {info['schema_sha256']}, {info['variants']} variants",
        f"  engine:       {', '.join(f'{k} {v[:12]}' for k, v in info['bins'].items())}",
    ]
    build = info.get("bins_build") or {}
    if build:
        lines += [f"  engine built: from {build.get('source_commit', '?')[:12]}"
                  + (f" (branch {build['source_branch']})" if build.get("source_branch") else "")
                  + "; bin/BUILD.json says how"]
    if corpus:
        lines += [
            f"  corpus:       cut from the {info['arch']} corpus index built {corpus['built_at']}",
            f"                (its aux.v1 has sha256 {corpus['source_aux_sha256'][:12]}),",
            f"                filtered by `viewer_download.py member` at {corpus['made_utc']},",
            f"                {corpus['kernels']} kernels, {corpus['instructions']} instructions,"
            + (f" PTX for {corpus['ptx_kernels']}," if corpus["parts"] == "all" else " PTX left out,")
            + f" source for {corpus['srcmap_kernels']}",
        ]
    else:
        lines += ["  corpus:       none (this is the version without Corpus Search)"]
    lines += [
        f"  cut:          {info['cut_utc']}",
        "",
        "What needs NVIDIA's nvdisasm, which a download never holds, and so says so instead of",
        "answering: the oracle compare beside a decode, cubin upload, and the encodings column",
        "of a corpus kernel. Our own engine does every decode and assemble.",
        "",
        "MANIFEST.sha256 lists every file's sha256 (check with: sha256sum -c MANIFEST.sha256, or",
        "shasum -a 256 -c MANIFEST.sha256 on macOS).",
        "Licences: LICENSE covers CUDA Explorer's own code and data (sass-isa/LICENSE its ISA tools), and",
        "THIRD_PARTY_NOTICES.md and licenses/ the third-party code in it and in bin/. NOTICES.md names each",
        "corpus source this download holds content of, with its upstream and licence"
        + (f". {CURATED_LICENSES} holds the licence texts of the projects {CURATED_SOURCE} quotes."
           if CURATED_LICENSES in info["notices"] else "."),
        "",
    ]
    (stage / "README.txt").write_text("\n".join(lines))


def write_manifest(stage: Path) -> None:
    """MANIFEST.sha256 (every file's sha256, as sha256sum -c reads it) and LINKS.txt (every link)."""
    links = [f"{p.relative_to(stage).as_posix()} -> {os.readlink(p)}" for p in sorted(stage.rglob("*")) if p.is_symlink()]
    (stage / "LINKS.txt").write_text("".join(f"{line}\n" for line in links))
    rows = [f"{sha256_file(p)}  {p.relative_to(stage).as_posix()}" for p in sorted(stage.rglob("*"))
            if p.is_file() and not p.is_symlink()]
    (stage / "MANIFEST.sha256").write_text("\n".join(rows) + "\n")


def pack(stage: Path) -> Path:
    archive = stage.with_name(stage.name + ".tar.gz")
    with tarfile.open(archive, "w:gz", compresslevel=9, format=tarfile.USTAR_FORMAT) as tar:
        tar.add(stage, arcname=stage.name)
    return archive


def notices_text(arch: str, member: "Member | None") -> str:
    """NOTICES.md: whose corpus content the download holds, and under which licence."""
    lines = ["# Notices", "", "LICENSE covers CUDA Explorer's own code and data in this download, and",
             "THIRD_PARTY_NOTICES.md the third-party code in it and in bin/."]
    if member is None:
        lines += ["", "This version has no Corpus Search index, so it holds no content of any corpus source."]
        return "\n".join(lines) + "\n"
    kept = "SASS, PTX and source text" if member.stamp["parts"] == "all" else "SASS and source text"
    lines += ["", f"Its Corpus Search index for {arch} holds the {kept} of kernels built from the sources below.",
              "Each is named with its upstream and licence as the source catalog states them, and the",
              "content from each source stays under that source's licence.", "",
              "| source | upstream | licence |", "|---|---|---|"]
    for source in member.sources:
        shown = source.name if source.name == source.catalog_name else f"{source.name} (now {source.catalog_name})"
        lines.append(f"| {shown} | {source.upstream} | {source.licence} |")
    if any(source.catalog_name == CURATED_SOURCE for source in member.sources):
        lines += ["", f"{CURATED_SOURCE} quotes files of other projects. {CURATED_LICENSES} holds their licence "
                      "texts and copyright notices."]
    return "\n".join(lines) + "\n"


def stage_notices(stage: Path, arch: str, member: "Member | None", catalog: "Path | None",
                  repo: Path = REPO) -> list[str]:
    """LICENSE_FILES from the checkout, NOTICES.md (notices_text), and when the corpus holds curated_selfcontained,
    the licence texts of the projects it quotes (THIRD_PARTY_LICENSES.md beside the catalog folder); the names it
    wrote."""
    copies = [(repo / name, name) for name in LICENSE_FILES]
    if member is not None and any(source.catalog_name == CURATED_SOURCE for source in member.sources):
        copies.append((catalog.parent / CURATED_LICENSES, CURATED_LICENSES))
    for source, name in copies:
        if not source.exists():
            raise CutError(f"{source} is missing, and a download carries it as {name}")
        if source.is_dir():
            shutil.copytree(source, stage / name)
        else:
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, stage / name)
    (stage / NOTICES).write_text(notices_text(arch, member))
    return sorted([NOTICES] + [name for _src, name in copies])


def cut(args: argparse.Namespace) -> dict:
    arch = canonical_arch(args.arch)
    schemas = (args.schemas or REPO / "sass-isa" / "schemas").expanduser().resolve()
    catalog = args.catalog.expanduser().resolve() if args.catalog else None
    if args.corpus is not None and not args.not_for_publication:
        # a corpus download lacks its sources' licence texts and keeps build-host paths, so none is made for
        # publishing; a cut for one's own use says so, and its README carries the mark
        raise CutError("a download with a corpus may not be published; pass --not-for-publication to cut one "
                       "for your own use")
    if args.corpus is not None and catalog is None:
        raise CutError("--corpus needs --catalog, the source catalog that says whose content the corpus holds")
    # the corpus refusals come before the first file is staged, so a refused member leaves no folder behind
    member = check_member(args.corpus.expanduser().resolve(), arch, catalog) if args.corpus is not None else None
    with_corpus = member is not None
    name = args.name or "-".join(
        ["cuda-explorer-viewer", arch, args.platform] + (["corpus"] if with_corpus else [])
        + [time.strftime("%Y%m%d", time.gmtime())])
    stage = args.out.expanduser().resolve() / name
    if stage.exists():
        raise CutError(f"{stage} already exists")
    stage.mkdir(parents=True)
    info = {"arch": arch, "platform": args.platform, "schemas": os.fspath(schemas),
            "code_commit": git_head(), "cut_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    info.update(stage_schemas(stage, schemas, arch))
    stage_code(stage, arch)
    info["notices"] = stage_notices(stage, arch, member, catalog)
    info["bins"] = stage_bins(stage, args.bin_dir.expanduser().resolve(), with_corpus)
    info["native_libs"] = stage_native_libs(stage, args.bin_dir.expanduser().resolve(), args.platform)
    info["glibc_needed"] = glibc_needed(stage)
    if (stage / "bin" / "BUILD.json").is_file():
        info["bins_build"] = json.loads((stage / "bin" / "BUILD.json").read_text())
    if member is not None:
        info["corpus_source"] = os.fspath(member.folder)
        info["corpus"] = stage_corpus(stage, member, arch)
    write_start(stage, arch, with_corpus)
    write_readme(stage, info)
    write_manifest(stage)
    info["archive"] = os.fspath(pack(stage)) if not args.no_pack else None
    info["folder"] = os.fspath(stage)
    print(json.dumps(info, indent=1, sort_keys=True))
    return info


def http(port: int, path: str, body: dict | None = None, timeout: float = 120) -> tuple[int, bytes]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", method="POST" if body is not None else "GET",
        data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def http_json(port: int, path: str, body: dict | None = None) -> dict:
    status, raw = http(port, path, body)
    if status != 200:
        raise CutError(f"{path} answered HTTP {status}")
    return json.loads(raw)


def probe(port: int, arch: str, parts: "str | None") -> list[tuple[str, bool, str]]:
    """Each feature of the page, as (feature, passed, what was seen). `parts` is the corpus member's
    (all, source), or None without a corpus."""
    with_corpus = parts is not None
    rows = []

    def check(name: str, passed, seen: str) -> None:
        rows.append((name, bool(passed), seen))

    for page in ("/", "/atlas.html"):
        status, raw = http(port, page)
        check(f"page {page}", status == 200 and b"<html" in raw[:400].lower(), f"HTTP {status}")
    status, raw = http(port, f"/schemas/{arch}/schema.json")
    check("schema download", status == 200 and len(raw) > 1_000_000, f"HTTP {status}, {len(raw)} bytes")
    caps = http_json(port, "/api/archs")["archs"][0]["capabilities"]
    want = ["schema", "browse", "decode", "assemble", "isa_search", "witnesses"]
    if with_corpus:
        want += ["corpus_search", "kernel"]
    check("capabilities", all(caps.get(c) for c in want),
          ", ".join(f"{c}={caps.get(c)}" for c in want))
    # Every arch spells this line the same way, and its plain variant routes in the builder. IADD3 does not:
    # before sm_100 it takes no PT carry operands.
    text = "FADD R4, R5, R6 ;"
    asm = http_json(port, "/api/assemble", {"sass": text, "arch": arch})
    check("assemble", asm.get("ok") and asm.get("oracle_checked") is False,
          f"{asm.get('ic_hex')} {asm.get('vk')} oracle_checked={asm.get('oracle_checked')}"
          if asm.get("ok") else asm.get("error", ""))
    word = (asm.get("ic_hex") or "0x" + "0" * 32)[2:]
    lined = http_json(port, "/api/assemble_lines", {"arch": arch, "lines": [text, "NOT_AN_OPCODE R1 ;", ""]})
    got = lined.get("rows") or []
    check("SASS Checker panel", lined.get("ok") and len(got) == 3 and got[0].get("ok") is True
          and got[0].get("ic_hex") and got[0].get("ic_hex") == asm.get("ic_hex")
          and got[1].get("ok") is False and got[2].get("blank") is True,
          " | ".join("blank" if r.get("blank") else r.get("ic_hex") or (r.get("error") or "?")[:60] for r in got)
          if lined.get("ok") else lined.get("error", ""))
    dec = http_json(port, "/api/decode", {"hex": word, "arch": arch})
    check("decode", dec.get("ok"), json.dumps(dec)[:160])
    found = http_json(port, f"/api/isa_search?q=IADD3&arch={arch}")
    check("ISA search", found.get("ok") and found.get("total_variants"),
          f"{found.get('total_variants')} variants")
    explained = http_json(port, f"/api/explain?arch={arch}&ic={word}")
    check("explain", explained.get("ok"), json.dumps(explained)[:160])
    atlas = http_json(port, f"/api/atlas_index?arch={arch}")
    check("atlas", atlas.get("ok"), atlas.get("format", ""))
    law = http_json(port, f"/api/timing_law?arch={arch}")
    check("Timing law", law.get("ok"), law.get("error") or law.get("schema", ""))
    forms = http_json(port, f"/api/isa_forms?arch={arch}&q=IADD3")
    check("form search answers", forms.get("ok") or "no form index" in forms.get("error", ""),
          forms.get("error") or "ok")
    vk = asm.get("vk") or ""
    built = http_json(port, "/api/modcombo_synth", {"arch": arch, "vk": vk, "mods": [], "oracle": False})
    check("builder", built.get("ok") and built.get("verdict") == "routed", built.get("error") or built.get("ic_hex", ""))
    asked = http_json(port, "/api/modcombo_synth", {"arch": arch, "vk": vk, "mods": [], "oracle": True})
    check("ask nvdisasm says it is not here", asked.get("ok") and asked.get("oracle") == "unavailable"
          and "nvdisasm" in (asked.get("oracle_error") or ""), asked.get("error") or asked.get("oracle_error", ""))
    oracle = http_json(port, "/api/disasm", {"hex": word, "arch": arch})
    check("nvdisasm compare refuses by name",
          not oracle.get("ok") and "nvdisasm" in oracle.get("error", ""), oracle.get("error", "")[:120])
    if with_corpus:
        hits = http_json(port, f"/api/search?q=HMMA&arch={arch}")
        check("Corpus Search", hits.get("ok") and hits.get("total_kernels"),
              f"{hits.get('total_kernels')} kernels, {hits.get('total_matches')} matches, "
              f"{hits.get('elapsed_ms')} ms")
        first = (hits.get("results") or [{}])[0]
        kid = first.get("id")
        kernel = http_json(port, f"/api/kernel?id={kid}&arch={arch}")
        # The index record says what the kernel has; the member's parts say what the download keeps.
        want_ptx, want_src = parts == "all" and bool(first.get("has_ptx")), bool(first.get("has_src"))
        check("corpus kernel", kernel.get("ok") and kernel.get("sass") and bool(kernel.get("ptx")) == want_ptx
              and bool(kernel.get("srctext")) == want_src,
              f"id {kid}: {len(kernel.get('sass') or ())} SASS rows, ptx={bool(kernel.get('ptx'))}, "
              f"source={bool(kernel.get('srctext'))}")
    return rows


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def publication_problems(root: Path) -> list[str]:
    """What keeps an unpacked download from being published: a corpus, which lacks its sources' licence texts and
    names build-host folders, a missing licence or notice file, and a corpus meta.json that may not ship
    (redistribution_problem)."""
    problems = []
    if any(root.glob("corpus/*/meta.json")):
        problems.append("its corpus lacks its sources' licence texts and names build-host folders")
    problems += [f"{name} is missing" for name in (*LICENSE_FILES, NOTICES) if not (root / name).exists()]
    for meta_path in sorted(root.glob("corpus/*/meta.json")):
        problem = redistribution_problem(json.loads(meta_path.read_text()))
        if problem:
            problems.append(f"{meta_path.relative_to(root).as_posix()}: {problem}")
    return problems


def smoke(args: argparse.Namespace) -> dict:
    """Unpack a download into an empty folder, check its manifest, start it, and probe it. Its report's
    "publishable" says whether the download may be published, and why not (publication_problems); that does not
    fail the smoke, which checks that the copy works."""
    archive = args.archive.expanduser().resolve()
    work = Path(tempfile.mkdtemp(prefix="viewer-download-smoke-", dir=args.workdir))
    report: dict = {"archive": os.fspath(archive), "folder": os.fspath(work)}
    server = None
    try:
        subprocess.run(["tar", "-xzf", os.fspath(archive), "-C", os.fspath(work)], check=True,
                       timeout=600)
        (root,) = work.iterdir()
        rows = (root / "MANIFEST.sha256").read_text().splitlines()
        bad = [line for line in rows if sha256_file(root / line[66:]) != line[:64]]
        listed = {line[66:] for line in rows} | {"MANIFEST.sha256"}
        present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and not p.is_symlink()}
        links = {f"{p.relative_to(root).as_posix()} -> {os.readlink(p)}" for p in root.rglob("*") if p.is_symlink()}
        wrong_links = links ^ set((root / "LINKS.txt").read_text().splitlines())
        problems = [f"{len(bad)} files differ"] * bool(bad) + [f"{len(present - listed)} files not listed"] * bool(
            present - listed) + [f"{len(wrong_links)} links differ from LINKS.txt"] * bool(wrong_links)
        report["manifest"] = "ok" if not problems else "; ".join(problems)
        unpublishable = publication_problems(root)
        report["publishable"] = "no: " + "; ".join(unpublishable) if unpublishable else "yes"
        report["native_libs"] = native_libs_problem(root) or "ok"
        start_text = (root / "start").read_text()
        arch = start_text.split("VIEWER_ARCH=", 1)[1].split()[0]
        with_corpus = "CORPUS_INDEXES=" in start_text
        stamp = root / "corpus" / arch / MEMBER_STAMP
        parts = json.loads(stamp.read_text())["parts"] if with_corpus else None
        port = free_port()
        log = (work / "server.log").open("w")
        server = subprocess.Popen([os.fspath(root / "start"), str(port)], cwd="/",
                                  env={"PATH": "/usr/bin:/bin"}, stdout=log, stderr=subprocess.STDOUT)
        started = time.monotonic()
        while True:
            if server.poll() is not None:
                raise CutError(f"the server exited with {server.returncode}; see {work}/server.log")
            try:
                if http_json(port, "/api/archs").get("corpus_warming") is False:
                    break
            except (OSError, CutError, ValueError):
                pass
            if time.monotonic() - started > args.timeout:
                raise CutError(f"not ready in {args.timeout} s; see {work}/server.log")
            time.sleep(1)
        report["ready_s"] = round(time.monotonic() - started, 1)
        rows = probe(port, arch, parts)
        report["probes"] = [{"feature": f, "ok": ok, "seen": seen} for f, ok, seen in rows]
        report["ok"] = report["manifest"] == "ok" and report["native_libs"] == "ok" and all(ok for _, ok, _ in rows)
    finally:
        if server is not None and server.poll() is None:
            server.send_signal(signal.SIGINT)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    print(json.dumps(report, indent=1))
    if not report.get("ok"):
        raise CutError("smoke failed")
    return report


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = top.add_subparsers(dest="command", required=True)
    p = sub.add_parser("cut", help="cut one download")
    p.add_argument("--arch", required=True)
    p.add_argument("--platform", required=True, choices=PLATFORMS)
    p.add_argument("--schemas", type=Path,
                   help="schema tree holding <arch>/schema.json, its sidecars and witnesses.json "
                        "(default: this checkout's sass-isa/schemas)")
    p.add_argument("--bin-dir", type=Path, required=True,
                   help="sass, seed-gen, corpus-index and libviewerstore (.so or .dylib) built for --platform")
    p.add_argument("--corpus", type=Path, help="one packed corpus member for --arch")
    p.add_argument("--catalog", type=Path,
                   help="the source catalog (a folder of *.toml [[source]] tables, retired/ for old names) that names the corpus "
                        "member's sources, their upstreams and licences; needed with --corpus")
    p.add_argument("--not-for-publication", action="store_true",
                   help="allow --corpus for a download that is not published; its README says so")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", help="folder name (default cuda-explorer-viewer-<arch>-<platform>[-corpus]-<date>)")
    p.add_argument("--no-pack", action="store_true", help="stage the folder but write no .tar.gz")
    m = sub.add_parser("member", help="make a download-ready copy of one packed corpus member")
    m.add_argument("--source", type=Path, required=True,
                   help="a packed corpus member that build_corpus_index.py --redistributable wrote")
    m.add_argument("--parts", choices=sorted(MEMBER_PARTS), default="all",
                   help="all: PTX, line maps and source; source: source and source maps only")
    m.add_argument("--source-root", type=Path, action="append", default=[],
                   help="keep source text only under this folder (repeatable; needed with source)")
    m.add_argument("--toolkit-include", type=Path,
                   default=Path("/usr/local/cuda/targets/x86_64-linux/include"),
                   help="a CUDA toolkit include folder; its header names are never kept")
    m.add_argument("--corpus-index-bin", type=Path, required=True,
                   help="a corpus-index that runs on this host, for pack-aux and verify-aux")
    m.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("smoke", help="unpack a download into an empty folder, start it and probe it")
    s.add_argument("archive", type=Path)
    s.add_argument("--workdir", type=Path, help="where the empty folder goes (default TMPDIR)")
    s.add_argument("--timeout", type=float, default=300, help="seconds to wait for the server")
    s.add_argument("--keep", action="store_true", help="keep the unpacked folder and server log")
    return top


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        {"cut": cut, "member": make_member, "smoke": smoke}[args.command](args)
    except (CutError, subprocess.CalledProcessError) as exc:
        print(f"viewer_download: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
