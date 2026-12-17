#!/usr/bin/env python3
"""Tests for scripts/viewer_download.py: what a cut holds, and the member's toolkit filter."""

from __future__ import annotations

import argparse
import filecmp
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "viewer_download.py"
SPEC = importlib.util.spec_from_file_location("viewer_download", SCRIPT)
VD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = VD     # its dataclasses read their annotations through their module in sys.modules
SPEC.loader.exec_module(VD)

ARCH = "sm_103a"
TOOLKIT_FILE = "/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl/cub/agent/agent_for.cuh"


def write(path: Path, text: str, mode: int = 0o644) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)
    return path


HOST = VD.host_platform()
EXT = "dylib" if HOST == "macos-arm64" else "so"
# These cut for another platform with this host's Linux build of the library, so they hold on a Linux x86-64 host.
LINUX_HOST = pytest.mark.skipif(HOST != "linux-x86_64", reason="needs a Linux x86-64 build of libviewerstore")
# the catalog the corpus tests name their sources from, and the licence texts curated_selfcontained quotes
TEST_CATALOG = """
[[source]]
name = "cuda_samples"
kind = "git"
repo = "https://github.com/NVIDIA/cuda-samples"
license = "BSD-3-Clause"
redistributable = { source = true, sass = true }

[[source]]
name = "curated_selfcontained"
kind = "local"
path = "sources/curated_selfcontained"
license = "BSD-3-Clause OR MIT"
redistributable = { source = true, sass = true }
"""


@pytest.fixture
def release(tmp_path):
    """A schema tree with one arch, a --bin-dir with this checkout's own native library build (which the cut
    loads), and a source catalog."""
    root = tmp_path / "schemas"
    write(root / ARCH / "schema.json", json.dumps({"arch": ARCH, "variants": [{}, {}]}))
    write(root / ARCH / "pipes.json", "{}")
    write(root / ARCH / "witnesses.json", "{}")
    bins = tmp_path / "bin"
    for name in ("sass", "seed-gen", "corpus-index"):
        write(bins / name, "#!/bin/sh\n", 0o755)
    if HOST is None:
        pytest.skip("cuts load the native library, which needs Linux x86-64 or macOS arm64")
    for stem, crate, *_rest in VD.NATIVE_LIBS:
        built = VD.REPO / crate / f"target/release/lib{stem}.{EXT}"
        if not built.is_file():
            pytest.skip(f"{built} is not built: make {stem}-native")
        (bins / built.name).write_bytes(built.read_bytes())
    catalog = tmp_path / "catalog" / "sources"
    write(catalog / "sources.toml", TEST_CATALOG)
    write(catalog.parent / VD.CURATED_LICENSES, "the licence texts curated_selfcontained quotes\n")
    return root, bins, catalog


def cut(tmp_path, release, corpus=None, platform=None):
    root, bins, catalog = release
    args = argparse.Namespace(arch=ARCH, platform=platform or HOST, schemas=root, bin_dir=bins,
                              corpus=corpus, catalog=catalog, not_for_publication=corpus is not None,
                              out=tmp_path / "cuts", name="cut", no_pack=True)
    VD.cut(args)
    return tmp_path / "cuts" / "cut"


def test_a_cut_holds_one_arch_and_a_local_launcher(tmp_path, release):
    folder = cut(tmp_path, release)
    viewer = folder / "sass-isa" / "viewer"
    assert (viewer / "serve.py").is_file() and not (viewer / "tests").exists()
    assert (folder / "sass-isa/timing/table.py").is_file()
    assert f"{ARCH}/pipes.json" in (folder / "LINKS.txt").read_text()
    assert "  LINKS.txt\n" in (folder / "MANIFEST.sha256").read_text()
    # the flat primary names serve the staged schema tree's sidecars, never the checkout's copies
    assert (viewer / "pipes.json").resolve() == (folder / "sass-isa/schemas" / ARCH / "pipes.json").resolve()
    assert not (viewer / "ptx_correlation.json.gz").exists()
    assert [p.name for p in (viewer / "db").glob("f2fp_index.*")] in ([], [f"f2fp_index.{ARCH}.json.gz"])
    tools = folder / "sass-isa" / "tools"
    assert (tools / "rsi_core").is_dir() and not (tools / "rsi_core").is_symlink()
    assert (tools / "stall" / "sass_rw.py").is_file() and not (tools / "stall" / "bundle_artifacts").exists()
    # variant_resolve.py loads ctllaw.py by path for a schema's control_legality table; the rest of migrate/ stays out
    assert [p.relative_to(tools).as_posix() for p in (tools / "migrate").rglob("*") if p.is_file()] == [
        "migrate/replay/decoder/ctllaw.py"]
    assert sorted(p.name for p in (folder / "bin").iterdir()) == ["sass", "seed-gen"]
    start = (folder / "start").read_text()
    assert os.access(folder / "start", os.X_OK)
    subprocess.run(["sh", "-n", os.fspath(folder / "start")], check=True, timeout=30)
    for setting in ("VIEWER_HOST=127.0.0.1", "SASS_ASSEMBLE_ORACLE_VERIFY=0", "VIEWER_CORPUS_EXPECTED=0",
                    f"VIEWER_ARCH={ARCH}", f"SYNTH_ARCH=SM{ARCH[3:]}", "exec env -i", "sys.version_info < (3, 11)", 'TMPDIR="${TMPDIR:-/tmp}"',
                    "CDPATH= cd"):
        assert setting in start
    assert "corpus:       none" in (folder / "README.txt").read_text()
    for line in (folder / "MANIFEST.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest


def test_a_cut_puts_each_native_library_where_its_loader_looks(tmp_path, release):
    """The server's store (sass-isa/tools/viewerstore.py) looks in sass-isa/native/viewerstore, so the library goes
    there with the lib.rs its loader checks it against and the REF_SHA a cut for another platform reads, and the
    download's own loader loads it. libidwalk is not shipped: the server never calls rsi_core.identity's walk_tree
    or batch_stat_digests."""
    folder = cut(tmp_path, release)
    assert [(stem, there) for stem, _c, there, _e in VD.NATIVE_LIBS] == [("viewerstore", "sass-isa/native/viewerstore")]
    for stem, crate, there, _env in VD.NATIVE_LIBS:
        shipped = folder / there / f"target/release/lib{stem}.{EXT}"
        assert shipped.read_bytes() == (release[1] / f"lib{stem}.{EXT}").read_bytes()
        for name in ("src/lib.rs", "REF_SHA"):
            assert filecmp.cmp(folder / there / name, VD.REPO / crate / name, shallow=False), name
    assert VD.native_libs_problem(folder) is None
    assert not list(folder.rglob("__pycache__"))       # the load left no bytecode in the download


def test_a_cut_without_a_native_library_refuses_by_name(tmp_path, release):
    (release[1] / f"libviewerstore.{EXT}").unlink()
    with pytest.raises(VD.CutError, match=f"libviewerstore.{EXT} is missing.*make viewerstore-native"):
        cut(tmp_path, release)


@pytest.mark.parametrize("case", ["not a library", "stale"])
def test_a_cut_refuses_a_native_library_that_does_not_load_with_its_stamp(tmp_path, release, monkeypatch, case):
    """a --bin-dir library from another source revision, or a file that is no library, is refused when
    the download is cut, not when its recipient first loads it."""
    if case == "not a library":
        (release[1] / f"libviewerstore.{EXT}").write_text("not the real libviewerstore\n")
    else:                       # the checkout's sources moved on since the library was built
        crate = tmp_path / "repo/sass-isa/native/viewerstore"
        shutil.copytree(VD.REPO / "sass-isa/native/viewerstore/src", crate / "src")
        shutil.copy2(VD.REPO / "sass-isa/native/viewerstore/REF_SHA", crate / "REF_SHA")
        (crate / "src/lib.rs").write_text((crate / "src/lib.rs").read_text() + "\n// changed since the build\n")
        monkeypatch.setattr(VD, "stage_native_libs", functools.partial(VD.stage_native_libs, repo=tmp_path / "repo"))
    with pytest.raises(VD.CutError, match="does not load with its stamp"):
        cut(tmp_path, release)


CPU_ARM64, CPU_X86_64 = VD.CPU_TYPE_ARM64, 0x01000007
CRATE = VD.REPO / "sass-isa/native/viewerstore"


def stamps() -> bytes:
    """What a fresh libviewerstore holds as plain bytes: the crate's REF_SHA text and its lib.rs."""
    return (CRATE / "REF_SHA").read_text().strip().encode() + b"\0" + (CRATE / "src/lib.rs").read_bytes()


LOAD_COMMAND = (0x0C).to_bytes(4, "little") + (24).to_bytes(4, "little") + bytes(16)    # an LC_LOAD_DYLIB's size


def thin_macho(cpu: int = CPU_ARM64, filetype: int = VD.MH_DYLIB, body: bytes = b"", sizeofcmds: "int | None" = None
               ) -> bytes:
    """A thin 64-bit Mach-O: its 32-byte header (magic, CPU type, subtype, file type, ncmds, sizeofcmds, ...;
    little-endian) and one load command, then ``body`` (stamps() for a fresh build). ``sizeofcmds`` overrides the
    header's."""
    size = len(LOAD_COMMAND) if sizeofcmds is None else sizeofcmds
    header = (bytes.fromhex("cffaedfe") + cpu.to_bytes(4, "little") + bytes(4) + filetype.to_bytes(4, "little")
              + (1).to_bytes(4, "little") + size.to_bytes(4, "little"))
    return header + bytes(32 - len(header)) + LOAD_COMMAND + body


def fat_macho(magic: str, slices: list, count: "int | None" = None, place=None) -> bytes:
    """A universal Mach-O (magic cafebabe, or cafebabf for lipo -fat64's 64-bit table; big-endian) holding
    ``slices``, each (CPU type in the table, its bytes), at 4096-byte steps. ``count`` overrides the table's
    count, and ``place(i, offset, size)`` the (offset, size) an entry gives."""
    wide = magic == "cafebabf"
    head = bytes.fromhex(magic) + (len(slices) if count is None else count).to_bytes(4, "big")
    table, body, offset = b"", b"", 4096
    for i, (cpu, data) in enumerate(slices):
        at, size = (place or (lambda _i, o, s: (o, s)))(i, offset, len(data))
        if wide:
            table += cpu.to_bytes(4, "big") + bytes(4) + at.to_bytes(8, "big") + size.to_bytes(8, "big") + bytes(8)
        else:
            table += cpu.to_bytes(4, "big") + bytes(4) + at.to_bytes(4, "big") + size.to_bytes(4, "big") + bytes(4)
        body += bytes(offset - 4096 - len(body)) + data
        offset += -(-len(data) // 4096) * 4096
    return (head + table).ljust(4096, b"\0") + body


def elf_for(machine: int = VD.EM_X86_64, cls: int = 2, order: int = 1, kind: int = VD.ET_DYN,
            body: bytes = b"", phoff: int = 64, phnum: int = 1) -> bytes:
    """A 64-byte ELF header (class, data order, e_type, e_machine, e_phoff and e_phnum as given; 56-byte program
    headers) and one program header, then ``body``."""
    header = (b"\x7fELF" + bytes([cls, order]) + bytes(10) + kind.to_bytes(2, "little") + machine.to_bytes(2, "little")
              + bytes(12) + phoff.to_bytes(8, "little"))
    header += bytes(54 - len(header)) + (56).to_bytes(2, "little") + phnum.to_bytes(2, "little")
    return header + bytes(64 - len(header)) + bytes(56) + body


REFUSED = {   # each way a header can fail to be a whole library of its platform
    "eight bytes of a Mach-O header": (bytes.fromhex("cffaedfe") + CPU_ARM64.to_bytes(4, "little"), "macos-arm64"),
    "a table that names two entries and holds one, beyond the file": (
        bytes.fromhex("cafebabe") + (2).to_bytes(4, "big") + b"".join(
            n.to_bytes(4, "big") for n in (CPU_ARM64, 0, 4096, 32, 2)), "macos-arm64"),
    "nineteen bytes of an ELF header": (b"\x7fELF" + bytes(14) + b"\x3e", "linux-x86_64"),
    "a truncated table": (fat_macho("cafebabe", [(CPU_ARM64, thin_macho())])[:20], "macos-arm64"),
    "a table longer than the file": (fat_macho("cafebabe", [(CPU_ARM64, thin_macho())], count=1 << 20),
                                     "macos-arm64"),
    "a slice beyond the file": (fat_macho("cafebabe", [(CPU_ARM64, thin_macho())],
                                          place=lambda _i, o, s: (o, s + 1)), "macos-arm64"),
    "an empty slice": (fat_macho("cafebabf", [(CPU_ARM64, thin_macho())], place=lambda _i, o, _s: (o, 0)),
                       "macos-arm64"),
    "a slice at offset 0": (fat_macho("cafebabe", [(CPU_ARM64, thin_macho())], place=lambda _i, _o, s: (0, s)),
                            "macos-arm64"),
    "an x86_64 slice under an arm64 entry": (fat_macho("cafebabe", [(CPU_ARM64, thin_macho(CPU_X86_64))]),
                                             "macos-arm64"),
    "a cafebabf file without arm64": (fat_macho("cafebabf", [(CPU_X86_64, thin_macho(CPU_X86_64))]), "macos-arm64"),
    "an arm64 Mach-O that is no dylib": (thin_macho(filetype=2), "macos-arm64"),    # MH_EXECUTE
    "an x86_64 Mach-O": (thin_macho(CPU_X86_64), "macos-arm64"),
    "a text file": (b"text\n", "macos-arm64"),
    "a 32-bit ELF": (elf_for(cls=1), "linux-x86_64"),
    "a big-endian ELF": (elf_for(order=2), "linux-x86_64"),
    "an ELF executable": (elf_for(kind=2), "linux-x86_64"),
    "an ELF for aarch64": (elf_for(0xB7), "linux-x86_64"),
    # a whole header whose table runs past the file, or past its slice
    "a Mach-O whose load commands run past the file": (thin_macho(body=stamps(), sizeofcmds=1 << 20), "macos-arm64"),
    "an arm64 slice whose load commands run past the slice": (
        fat_macho("cafebabe", [(CPU_ARM64, thin_macho(sizeofcmds=4096))]) + bytes(8192), "macos-arm64"),
    "an ELF whose program headers start past the file": (elf_for(body=stamps(), phoff=1 << 20), "linux-x86_64"),
    "an ELF whose program headers run past the file": (elf_for(body=b"short", phnum=100), "linux-x86_64"),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_a_header_that_is_not_a_whole_library_of_the_platform_is_refused(case):
    """a cut for another platform reads the whole header, and in a universal file the whole table and
    each arm64 slice, and refuses anything less."""
    data, platform = REFUSED[case]
    assert VD.platform_images(data, platform) == []


@pytest.mark.parametrize("magic", ["cafebabe", "cafebabf"])
def test_a_universal_file_gives_its_arm64_slice(magic):
    arm64 = thin_macho(body=b"the arm64 slice")
    data = fat_macho(magic, [(CPU_X86_64, thin_macho(CPU_X86_64, body=b"the x86_64 slice")), (CPU_ARM64, arm64)])
    assert VD.platform_images(data, "macos-arm64") == [arm64]


def foreign_cut(tmp_path, release, platform, data):
    (release[1] / f"libviewerstore.{'dylib' if platform == 'macos-arm64' else 'so'}").write_bytes(data)
    return cut(tmp_path, release, platform=platform)


@LINUX_HOST
@pytest.mark.parametrize("case", ["a Linux library", "a universal x86_64 file", "a truncated universal file"])
def test_a_macos_cut_refuses_a_library_that_is_not_an_arm64_dylib(tmp_path, release, case):
    """a cut for another platform cannot load its library here, but it can read its
    header, and a universal file's table and slices."""
    data = {"a Linux library": (release[1] / f"libviewerstore.{EXT}").read_bytes(),
            "a universal x86_64 file": fat_macho("cafebabe", [(CPU_X86_64, thin_macho(CPU_X86_64))]),
            "a truncated universal file": fat_macho("cafebabe", [(CPU_ARM64, thin_macho(body=bytes(8192)))])[:5000]}[case]
    with pytest.raises(VD.CutError, match="libviewerstore.dylib is not a macos-arm64 library: it is not an arm64 "
                                          "Mach-O dylib"):
        foreign_cut(tmp_path, release, "macos-arm64", data)


@LINUX_HOST
@pytest.mark.parametrize("case", ["thin", "universal", "universal, 64-bit table"])
def test_a_macos_cut_takes_a_fresh_arm64_dylib_and_says_its_smoke_is_the_check(tmp_path, release, capsys, case):
    """a universal file with an arm64 slice is taken, whichever table it has."""
    fresh = thin_macho(body=stamps())
    data = {"thin": fresh,
            "universal": fat_macho("cafebabe", [(CPU_X86_64, thin_macho(CPU_X86_64)), (CPU_ARM64, fresh)]),
            "universal, 64-bit table": fat_macho("cafebabf", [(CPU_X86_64, thin_macho(CPU_X86_64)),
                                                              (CPU_ARM64, fresh)])}[case]
    folder = foreign_cut(tmp_path, release, "macos-arm64", data)
    there = folder / "sass-isa/native/viewerstore"
    shipped = there / "target/release/libviewerstore.dylib"
    assert filecmp.cmp(shipped, release[1] / "libviewerstore.dylib", shallow=False)
    assert filecmp.cmp(there / "REF_SHA", CRATE / "REF_SHA", shallow=False)
    assert ("checked their headers, REF_SHA and lib.rs only: run `viewer_download.py smoke` on macos-arm64"
            in capsys.readouterr().err)


@LINUX_HOST
@pytest.mark.parametrize("platform, stale", [("macos-arm64", "lib.rs"), ("macos-arm64", "REF_SHA"),
                                             ("macos-arm64", "the arm64 slice"), ("linux-x86_64", "lib.rs"),
                                             ("linux-x86_64", "REF_SHA")])
def test_a_cut_for_another_platform_refuses_a_stale_library(tmp_path, release, monkeypatch, platform, stale):
    """libviewerstore embeds its REF_SHA and lib.rs (include_str!), which land as plain bytes in every
    target's read-only data, so a cut for any other platform refuses a library built from another lib.rs or port
    stamp. In a universal file, the slice the Mac loads must hold them, not another slice."""
    monkeypatch.setattr(VD, "host_platform", lambda: "neither")
    old_rs = (CRATE / "src/lib.rs").read_bytes().replace(b"\n", b"\n// an older line\n", 1)
    old_sha = b"0" * 64
    body = {"lib.rs": (CRATE / "REF_SHA").read_text().strip().encode() + old_rs,
            "REF_SHA": old_sha + (CRATE / "src/lib.rs").read_bytes(), "the arm64 slice": old_sha + old_rs}[stale]
    if platform == "linux-x86_64":
        data = elf_for(body=body)
    elif stale == "the arm64 slice":         # a fresh x86_64 slice beside a stale arm64 one (no ELF has slices)
        data = fat_macho("cafebabe", [(CPU_X86_64, thin_macho(CPU_X86_64, body=stamps())),
                                      (CPU_ARM64, thin_macho(body=body))])
    else:
        data = thin_macho(body=body)
    what = "the lib.rs beside it" if stale == "lib.rs" else "the REF_SHA"
    with pytest.raises(VD.CutError, match=f"does not hold {what}"):
        foreign_cut(tmp_path, release, platform, data)


@LINUX_HOST
def test_a_cut_for_another_platform_takes_a_library_built_from_its_crate(tmp_path, release, monkeypatch, capsys):
    """The real x86-64 build holds its REF_SHA text and its lib.rs's exact bytes, so a cut that cannot load it (here
    as if made on a Mac, which checks only those and the header) takes it; and a lib.rs changed since the build is
    refused."""
    monkeypatch.setattr(VD, "host_platform", lambda: "macos-arm64")
    cut(tmp_path / "fresh", release)
    assert "checked their headers, REF_SHA and lib.rs only" in capsys.readouterr().err
    repo = tmp_path / "repo/sass-isa/native/viewerstore"
    shutil.copytree(CRATE / "src", repo / "src")
    shutil.copy2(CRATE / "REF_SHA", repo / "REF_SHA")
    (repo / "src/lib.rs").write_text((repo / "src/lib.rs").read_text() + "\n// changed since the build\n")
    monkeypatch.setattr(VD, "stage_native_libs", functools.partial(VD.stage_native_libs, repo=tmp_path / "repo"))
    with pytest.raises(VD.CutError, match="libviewerstore.so does not hold the lib.rs beside it"):
        cut(tmp_path / "stale", release)


@LINUX_HOST
def test_a_cut_for_another_platform_refuses_python_changed_since_its_ref_sha(tmp_path, release):
    """a ported function of the download's Python changed while the crate, REF_SHA and
    library stayed. The loader there would refuse the library for its port stamp, and so does the foreign check,
    which computes the stamp from the shipped Python (viewerstore.LIB.ref_sha()) as the loader does."""
    folder = cut(tmp_path, release)
    assert VD.foreign_lib_problem(folder, "linux-x86_64") is None        # the real build, checked as if from a Mac
    source = folder / "sass-isa/tools/viewerstore.py"
    source.write_text(source.read_text().replace("ql = q.lower()", "ql = q.upper()", 1))
    problem = VD.foreign_lib_problem(folder, "linux-x86_64")
    assert problem and "a ported function changed since REF_SHA was written" in problem, problem
    assert VD.native_libs_problem(folder) is not None        # the loader itself refuses it too
    assert not list(folder.rglob("__pycache__"))


@LINUX_HOST
def test_the_readme_states_the_glibc_the_linux_library_needs(tmp_path, release):
    """Python loads the store's library, so it is no static build, and one built on a new
    host does not load on an older glibc. The README says what the shipped one needs, read from its bytes; a macOS
    cut names none."""
    folder = cut(tmp_path / "linux", release)
    needs = VD.glibc_needed(folder)
    assert needs and re.fullmatch(r"glibc 2\.(\d+) or newer( \(one that provides [\w, ]+\))?", needs), needs
    assert int(needs.split()[1].split(".")[1]) >= 17, needs
    assert f"It needs Python 3.11 or newer, {needs} and\n" in (folder / "README.txt").read_text()
    # a library can need a glibc by a name that holds no number. Packed relative
    # relocations need 2.36, which the tool knows; a name it does not know is stated itself, never passed over.
    staged = folder / "sass-isa/native/viewerstore/target/release/libviewerstore.so"
    plain = staged.read_bytes().replace(b"GLIBC_2.", b"GLIBC_0.").replace(b"GLIBC_ABI_", b"GLIBC_abi_")
    staged.write_bytes(plain + b"\0GLIBC_ABI_DT_RELR\0")
    assert VD.glibc_needed(folder) == "glibc 2.36 or newer"
    staged.write_bytes(plain + b"\0GLIBC_1.5\0GLIBC_ABI_DT_X86_64_PLT\0GLIBC_ABI_GNU2_TLS\0")
    assert VD.glibc_needed(folder) == ("glibc 1.5 or newer (one that provides GLIBC_ABI_DT_X86_64_PLT, "
                                       "GLIBC_ABI_GNU2_TLS)")
    staged.write_bytes(plain.replace(b"GLIBC_0.", b"GLIBC_x.") + b"\0GLIBC_ABI_GNU2_TLS\0")    # no number at all
    assert VD.glibc_needed(folder) == "a glibc (one that provides GLIBC_ABI_GNU2_TLS)"
    staged.write_bytes(plain.replace(b"GLIBC_0.", b"GLIBC_x."))
    assert VD.glibc_needed(folder) is None
    mac = foreign_cut(tmp_path / "mac", release, "macos-arm64", thin_macho(body=stamps() + b" GLIBC_2.99"))
    assert VD.glibc_needed(mac) is None
    assert "It needs Python 3.11 or newer and\n" in (mac / "README.txt").read_text()


@LINUX_HOST
def test_a_load_that_dies_without_a_word_is_a_problem(tmp_path, release, monkeypatch):
    """a loader process that a signal ends prints nothing, and its empty text must not
    read as a library that loaded (a cut and a smoke both take a falsy answer as good)."""
    folder = cut(tmp_path, release)
    monkeypatch.setattr(VD.subprocess, "run", lambda argv, **_kw: subprocess.CompletedProcess(argv, -11, "", ""))
    assert VD.native_libs_problem(folder) == "the load ended with code -11 and printed nothing"


def member_dir(tmp_path, stamp: dict | None, *, redistributable: "bool | None" = True, **meta) -> Path:
    """A member as `viewer_download.py member` leaves it, with ``stamp``'s fields over the usual ones, or with no
    stamp when ``stamp`` is None. Its meta.json selects one source of the test catalog; ``redistributable=None``
    leaves the redistributable_filter key out, and ``meta`` adds or replaces other keys."""
    member = tmp_path / "member"
    meta = {"selected_arches": [ARCH], "selected_sources": ["cuda_samples"], **meta}
    if redistributable is not None:
        meta["redistributable_filter"] = redistributable
    write(member / "meta.json", json.dumps(meta))
    for name in ("kernels.jsonl", "search.v3", "aux.v1"):
        write(member / name, name)
    if stamp is not None:
        files = {n: hashlib.sha256((member / n).read_bytes()).hexdigest() for n in VD.CORPUS_FILES}
        write(member / VD.MEMBER_STAMP, json.dumps({"format": VD.MEMBER_FORMAT, "files": files,
                                                    "parts": "source", "source": "/idx/sm_103a",
                                                    "source_aux_sha256": "ab" * 32,
                                                    "toolkit_files_dropped": 0, **stamp}))
    return member


def test_a_cut_takes_only_the_bytes_the_member_step_wrote(tmp_path, release):
    with pytest.raises(VD.CutError, match="was not made by"):
        cut(tmp_path, release, corpus=member_dir(tmp_path / "a", None))
    member = member_dir(tmp_path / "b", {})
    write(member / "aux.v1", "the unfiltered original")
    with pytest.raises(VD.CutError, match="not the file the member step wrote"):
        cut(tmp_path / "b", release, corpus=member)
    old_stamp = member_dir(tmp_path / "d", {})          # a stamp from before the field existed
    fields = json.loads((old_stamp / VD.MEMBER_STAMP).read_text())
    del fields["source_aux_sha256"]
    write(old_stamp / VD.MEMBER_STAMP, json.dumps(fields))
    with pytest.raises(VD.CutError, match="lacks source_aux_sha256; make the member again"):
        cut(tmp_path / "d", release, corpus=old_stamp)
    folder = cut(tmp_path / "c", release, corpus=member_dir(tmp_path / "c", {}))
    shipped = json.loads((folder / "corpus" / ARCH / VD.MEMBER_STAMP).read_text())
    readme = (folder / "README.txt").read_text()
    # it tells indexes apart by arch and aux.v1 hash, and names no folder of the box it was cut on
    assert f"cut from the {ARCH} corpus index" in readme and "aux.v1 has sha256 " + "ab" * 6 in readme
    assert "/idx/" not in readme and "/idx/" not in json.dumps(shipped) and str(release[0]) not in readme
    assert shipped["files"] and shipped["source_aux_sha256"] == "ab" * 32
    assert sorted(p.name for p in (folder / "bin").iterdir()) == ["corpus-index", "sass", "seed-gen"]


ROOTS = ("/src/",)
NAMES = frozenset({"cuda_fp16.h", "crt/mma.hpp", "cooperative_groups/details/functional.h"})


@pytest.mark.parametrize("path, kept", [
    ("/src/kernel.cu", True),
    (TOOLKIT_FILE, False),                                              # outside the roots, toolkit path
    ("/usr/include/cuda_fp16.h", False),
    ("/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/include/cuda_fp16.h", False),
    ("/src/vendored/include/cuda_fp16.h", False),                       # a toolkit header's name
    ("/src/vendored/crt/mma.hpp", False),
    ("/src/vendored/cooperative_groups/details/functional.h", False),
    ("/src/cutlass/include/cutlass/functional.h", True),               # an open-source file of the same name
    ("/src/mma.hpp", True),
    ("/opt/other/kernel.cu", False),                                    # outside the roots
    ("/src/cccl/cub/cub/agent/agent_for.cuh", True),
])
def test_source_text_is_kept_only_under_a_root_and_never_a_toolkit_header(path, kept):
    assert VD.source_file_kept(path, ROOTS, NAMES) is kept


def test_dropping_source_files_moves_no_offset():
    files = {TOOLKIT_FILE: {"12": "agent code"}, "/src/kernel.cu": {"3": "y = x;"}}
    block = json.dumps(files).encode() + b"\x00\x00\n"
    keep = lambda name: VD.source_file_kept(name, ROOTS, NAMES)  # noqa: E731
    new, gone = VD.filter_source_block(block, keep)
    assert gone == [TOOLKIT_FILE] and len(new) == len(block)
    assert json.loads(new.replace(b"\x00", b"").strip()) == {"/src/kernel.cu": {"3": "y = x;"}}
    assert VD.filter_source_block(new, keep) == (new, [])


def test_a_rebuilt_source_shard_holds_only_filtered_blocks():
    keep = lambda name: VD.source_file_kept(name, ROOTS, NAMES)  # noqa: E731
    good = json.dumps({"/src/kernel.cu": {"3": "y = x;"}}).encode()
    bad = json.dumps({TOOLKIT_FILE: {"12": "agent code"}, "/src/k2.cu": {"1": "z;"}}).encode()
    stray = b"unindexed toolkit text"
    raw = good + b"\n\x00\x00\n" + stray + bad
    blocks = [(0, len(good)), (len(raw) - len(bad), len(raw))]
    new, gone = VD.rebuild_source_shard(raw, blocks, keep)
    assert len(new) == len(raw) and gone == [[], [TOOLKIT_FILE]]
    assert new[:len(good)] == good and b"agent code" not in new and stray not in new
    assert json.loads(new[blocks[1][0]:].strip()) == {"/src/k2.cu": {"1": "z;"}}


def test_toolkit_header_names_come_from_its_own_folders(tmp_path):
    include = tmp_path / "include"
    for name in ("cuda_runtime.h", "crt/mma.hpp", "nvtx3/nvtxDetail/nvtxImpl.h", "cccl/cub/cub.cuh"):
        write(include / name, "")
    assert VD.toolkit_header_names(include) == {"cuda_runtime.h", "crt/mma.hpp", "nvtx3/nvtxDetail/nvtxImpl.h"}
    with pytest.raises(VD.CutError, match="not a CUDA toolkit include folder"):
        VD.toolkit_header_names(tmp_path)


def test_read_aux_finds_the_first_frame(tmp_path):
    manifest = json.dumps({"entries": []}).encode()
    path = tmp_path / "aux.v1"
    path.write_bytes(VD.AUX_MAGIC + len(manifest).to_bytes(4, "little") + manifest + b"frames")
    assert VD.read_aux(path) == ({"entries": []}, 12 + len(manifest))


# an index's meta.json as build_corpus_index.py --redistributable writes it, with two sources of the test catalog
INDEX_META = {"selected_arches": [ARCH], "selected_sources": ["cuda_samples", "curated_selfcontained"],
              "redistributable_filter": True, "redistributable_keep_arr": False, "kernels": 1, "instructions": 2,
              "built_at": "2026-12-10T00:00:00Z"}
def packed_index(folder: Path, meta: dict) -> Path:
    """A packed index as build_corpus_index.py --pack leaves it, whose aux.v1 holds no shard, so the member step
    needs no zstd."""
    write(folder / "meta.json", json.dumps(meta, indent=2))
    write(folder / "kernels.jsonl", json.dumps({"id": 0, "arch": ARCH, "shard": 0}) + "\n")
    write(folder / "search.v3", "search.v3")
    manifest = json.dumps({"entries": []}).encode()
    (folder / "aux.v1").write_bytes(VD.AUX_MAGIC + len(manifest).to_bytes(4, "little") + manifest)
    return folder


def made_member(tmp_path, meta: dict) -> Path:
    """`viewer_download.py member` over packed_index(meta), with a stand-in corpus-index whose pack-aux writes the
    file its -o names."""
    tool = write(tmp_path / "corpus-index", '#!/bin/sh\nif [ "$1" = pack-aux ]; then echo packed > "$4"; fi\n', 0o755)
    write(tmp_path / "include" / "cuda_runtime.h", "")
    VD.make_member(argparse.Namespace(source=packed_index(tmp_path / "index", meta), parts="source",
                                      source_root=[tmp_path / "sources"], toolkit_include=tmp_path / "include",
                                      corpus_index_bin=tool, out=tmp_path / "member"))
    return tmp_path / "member"


def test_a_corpus_download_is_cut_only_marked_not_for_publication(tmp_path, release):
    """a corpus still lacks its sources' licence texts and names the build host's folders, so a cut with a
    corpus refuses, before it stages anything, unless it is marked not for publication, and then its README says so.
    The member's meta.json ships unchanged, because the viewer's witness binding hashes its corpus path."""
    member = made_member(tmp_path / "made", {**INDEX_META, "corpus": "/srv/build/corpus"})
    root, bins, _catalog = release
    args = argparse.Namespace(arch=ARCH, platform=HOST, schemas=root, bin_dir=bins, corpus=member,
                              catalog=release[2], not_for_publication=False, out=tmp_path / "cuts", name="cut",
                              no_pack=True)
    with pytest.raises(VD.CutError, match="may not be published; pass --not-for-publication"):
        VD.cut(args)
    assert not (tmp_path / "cuts").exists()
    folder = cut(tmp_path, release, corpus=member)
    assert (folder / "README.txt").read_text().startswith(f"ISA viewer for {ARCH}")
    assert "NOT FOR PUBLICATION" in (folder / "README.txt").read_text()
    assert json.loads((folder / "corpus" / ARCH / "meta.json").read_text())["corpus"] == "/srv/build/corpus"
    assert "NOT FOR PUBLICATION" not in (cut(tmp_path / "plain", release) / "README.txt").read_text()


REFUSED_INDEXES = {   # member_dir's keywords for each index a download may not ship, and the refusal
    "filter false": ({"redistributable": False}, "redistributable_filter is False, not true"),
    "filter missing": ({"redistributable": None}, "redistributable_filter is None, not true"),
    "keep arr": ({"redistributable_keep_arr": True}, "built with --keep-arr, which keeps the SASS and source text "
                                                     "of all-rights-reserved sources"),
}


@pytest.mark.parametrize("case", sorted(REFUSED_INDEXES))
def test_member_and_cut_refuse_an_index_that_is_not_a_redistributable_build(tmp_path, release, case):
    """only an index built with --redistributable and without --keep-arr may ship. The member step refuses
    any other, and so does a cut, before it stages anything, so a refused cut leaves no folder behind."""
    keywords, refusal = REFUSED_INDEXES[case]
    member = member_dir(tmp_path / "old", {}, **keywords)
    with pytest.raises(VD.CutError, match=refusal):
        made_member(tmp_path / "made", json.loads((member / "meta.json").read_text()))
    assert not (tmp_path / "made" / "member").exists()
    with pytest.raises(VD.CutError, match=refusal):
        cut(tmp_path / "old", release, corpus=member)
    assert not (tmp_path / "old" / "cuts").exists()


def test_a_download_carries_the_notices_of_what_it_ships(tmp_path, release):
    """LICENSE covers our own code and data. NOTICES.md names each corpus source the download holds, with its
    upstream and licence from the source catalog, and THIRD_PARTY_LICENSES.md, the licence texts of the projects
    curated_selfcontained quotes, ships only beside that source."""
    plain = cut(tmp_path / "plain", release)
    for name in ("LICENSE", "sass-isa/LICENSE", "THIRD_PARTY_NOTICES.md", "licenses/rust-crates.txt"):
        assert filecmp.cmp(plain / name, VD.REPO / name, shallow=False), name
    assert "it holds no content of any corpus source" in (plain / "NOTICES.md").read_text()
    assert not (plain / "THIRD_PARTY_LICENSES.md").exists()
    readme = (plain / "README.txt").read_text()
    assert "NOTICES.md names each\ncorpus source" in readme and "THIRD_PARTY_LICENSES.md" not in readme
    folder = cut(tmp_path / "corpus", release, corpus=made_member(tmp_path / "corpus", INDEX_META))
    notices = (folder / "NOTICES.md").read_text()
    assert "holds the SASS and source text of kernels built from the sources below" in notices
    assert "| cuda_samples | https://github.com/NVIDIA/cuda-samples | BSD-3-Clause |" in notices
    assert ("| curated_selfcontained | the catalog's own files, sources/curated_selfcontained | BSD-3-Clause OR MIT |"
            in notices)
    assert filecmp.cmp(folder / "THIRD_PARTY_LICENSES.md", release[2].parent / "THIRD_PARTY_LICENSES.md",
                       shallow=False)
    assert "THIRD_PARTY_LICENSES.md holds the licence texts" in (folder / "README.txt").read_text()


CATALOG_TOML = '''
[[source]]
name = "kern_git"
kind = "git"
repo = "https://example.org/kern.git"
license = "MIT"
redistributable = { source = true, sass = true }

[[source]]
name = "kern_wheel"
kind = "pypi_wheel"
package = "kern"
license = "Apache-2.0"
redistributable = { source = true, sass = true }

[[source]]
name = "kern_index_wheel"
kind = "pypi_wheel"
package = "kern-cu13"
index_url = "https://wheels.example.org"
license = "BSD-3-Clause"
redistributable = { source = true, sass = true }

[[source]]
name = "kern_hf"
kind = "hf_so"
hf_repo = "org/kern"
license = "MIT"
redistributable = { source = true, sass = true }

[[source]]
name = "kern_arr"
kind = "git"
repo = "https://example.org/arr.git"
license = "ARR"
redistributable = { source = false, sass = false }

[[source]]
name = "kern_unlicensed"
kind = "git"
repo = "https://example.org/unlicensed.git"
redistributable = { source = true, sass = true }
'''
RETIRED_TOML = '''
[[renamed]]
name = "kern_old"
successor = "kern_git"

[[removed]]
name = "kern_gone"
license = "MIT"
redistributable = { source = true, sass = true }
'''


def test_a_corpus_source_is_named_as_the_catalog_states_it_or_refused_by_name(tmp_path, release):
    """each selected source takes its upstream and licence from the source catalog, a retired name its
    successor's entry or its own, and a source the catalog does not know, gives no licence or does not mark
    redistributable is refused by name, before a cut stages anything."""
    catalog = tmp_path / "sources"
    write(catalog / "kernels.toml", CATALOG_TOML)
    write(catalog / "retired" / "retired.toml", RETIRED_TOML)
    names = ["kern_git", "kern_wheel", "kern_index_wheel", "kern_hf", "kern_old", "kern_gone"]
    found = VD.corpus_sources({"selected_sources": names}, catalog)
    assert [(s.name, s.catalog_name, s.upstream, s.licence) for s in found] == [
        ("kern_git", "kern_git", "https://example.org/kern.git", "MIT"),
        ("kern_wheel", "kern_wheel", "https://pypi.org/project/kern/", "Apache-2.0"),
        ("kern_index_wheel", "kern_index_wheel", "https://wheels.example.org (package kern-cu13)", "BSD-3-Clause"),
        ("kern_hf", "kern_hf", "https://huggingface.co/org/kern", "MIT"),
        ("kern_old", "kern_git", "https://example.org/kern.git", "MIT"),
        ("kern_gone", "kern_gone", "none recorded (removed from the catalog)", "MIT")]
    for name, why in (("kern_unknown", "does not know"), ("kern_unlicensed", "has no licence"),
                      ("kern_arr", "does not mark redistributable")):
        with pytest.raises(VD.CutError, match=f"source {name}, .*{why}"):
            VD.corpus_sources({"selected_sources": ["kern_git", name]}, catalog)
    member = member_dir(tmp_path / "unknown", {}, selected_sources=["cuda_samples", "no_such_source"])
    with pytest.raises(VD.CutError, match="source no_such_source, which the catalog .* does not know"):
        cut(tmp_path / "unknown", release, corpus=member)
    assert not (tmp_path / "unknown" / "cuts").exists()


def test_every_download_is_reported_not_publishable_with_its_reasons(tmp_path, release):
    """the smoke's "publishable" names what keeps a download from publication. Every download lacks
    the notices of the code linked into bin/, a corpus one lacks its sources' licence texts, and a missing LICENSE
    or NOTICES.md or a corpus meta.json that is not a redistributable build without --keep-arr is named too."""
    assert VD.publication_problems(cut(tmp_path / "plain", release)) == []
    folder = cut(tmp_path, release, corpus=made_member(tmp_path / "made", INDEX_META))
    assert "its corpus lacks its sources' licence texts and names build-host folders" in \
        VD.publication_problems(folder)
    meta_path = folder / "corpus" / ARCH / "meta.json"
    meta = json.loads(meta_path.read_text())
    for name in ("LICENSE", "NOTICES.md"):
        (folder / name).unlink()
    write(meta_path, json.dumps({**meta, "redistributable_keep_arr": True}))
    problems = "; ".join(VD.publication_problems(folder))
    for problem in ("LICENSE is missing", "NOTICES.md is missing", "built with --keep-arr"):
        assert problem in problems
    del meta["redistributable_filter"]
    write(meta_path, json.dumps(meta))
    assert [p for p in VD.publication_problems(folder) if "redistributable_filter is None, not true" in p]
