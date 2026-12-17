#!/usr/bin/env python3
"""Torch with stub CUDA math libraries, for KernelBox's JSON-only GPU classes.

``OneOffGpuEvaluator`` and ``TrustedGpu`` use torch for buffers, fills and compare ops, never
cuBLAS, cuDNN, cuFFT, cuSPARSE, cuRAND, cuSOLVER, NCCL or NVSHMEM. ``libtorch_cuda.so`` still
lists most as ``DT_NEEDED`` with versioned references, so each removed library gets a stub
exporting exactly the symbols torch imports, same versions, aborting readably if called: ~2.15 GB
(compressed) off the image.

Stubs are generated at image build from the installed wheels, and the build (never the
container) fails unless every symbol a kept library imports from a stubbed one is exported
(read off the consumers with ``readelf``) and ``LD_BIND_NOW=1 python -c "import torch"`` binds.
Kept objects outside the import closure that need a removed library
(``libtorch_cuda_linalg.so`` -> cuSOLVER) get an empty stub, so their lazy dlopen fails with a
RuntimeError instead of loading whatever the base image has (``lazy_unloadable``).
``HarnessGpuEvaluator`` keeps the full image. Stdlib only: runs as ``python _torch_stubs.py
apply`` in the image build, needing gcc and readelf. A self-host install has neither, so the
bundle carries stubs ``export`` built once against the pinned wheels, and ``apply_prebuilt``
installs them with Python alone, refusing any torch or wheel bytes they were not built for."""
from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

# Deploy-shell switch (read by modal_sandbox through its env helper).
ENV_SWITCH = "KBOX_GPU_TORCH_STUBS"

# Wheels torch pulls in that the JSON-only classes never call: their files go, linked libraries get
# stubs. A missing one refuses, so a renamed wheel is looked at.
REMOVED_DISTS = (
    "nvidia-cublas",
    "nvidia-cudnn-cu13",
    "nvidia-cufft",
    "nvidia-cufile",
    "nvidia-curand",
    "nvidia-cusolver",
    "nvidia-cusparse",
    "nvidia-cusparselt-cu13",
    "nvidia-nccl-cu13",
    "nvidia-nvshmem-cu13",
)
TRITON_DIST = "triton"

# What ``import torch`` loads first; its DT_NEEDED closure must bind.
ENTRY_GLOBS = ("torch/_C.cpython-*.so", "torch/lib/libtorch_global_deps.so")

MANIFEST = "kernelbox_torch_stubs.json"
STUB_TAG = "kernelbox torch stub"

_STUB_HINT = ("this KernelBox GPU image ships torch with stub CUDA math "
              "libraries (KBOX_GPU_TORCH_STUBS); run torch code that needs "
              "them through run_harness, which uses the full torch image")


class StubError(RuntimeError):
    """A refusal: the build must stop."""


@dataclasses.dataclass(frozen=True)
class Sym:
    name: str
    version: str | None  # None: unversioned
    vfile: str | None  # UND only: the library the version belongs to
    type: str                # FUNC, OBJECT, TLS, IFUNC, NOTYPE, ...
    bind: str                # GLOBAL, WEAK, ...
    size: int
    default: bool = True  # defs: ``name@@ver`` (or unversioned)


@dataclasses.dataclass
class Elf:
    path: Path
    soname: str | None
    needed: list
    runpath: list  # raw, $ORIGIN kept
    undefs: list             # [Sym]
    defs: dict               # name -> [Sym]

    def exports(self) -> set:
        return {(s.name, s.version) for syms in self.defs.values() for s in syms}


def _readelf(*args) -> str:
    try:
        r = subprocess.run(["readelf", "-W", *map(str, args)],
                           capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise StubError("readelf not found (binutils is needed)") from exc
    if r.returncode != 0:
        raise StubError(f"readelf {' '.join(map(str, args))} failed: "
                        f"{r.stderr.strip()[-500:]}")
    return r.stdout


_VERNEED_FILE = re.compile(r"\bFile:\s+(\S+)")
_VERNEED_NAME = re.compile(r"\bName:\s+(\S+)\s+Flags:\s+.*?\s+Version:\s+(\d+)")


def _verneed(path) -> dict:
    """``{version index: library file}`` from ``.gnu.version_r``."""
    out, cur, in_needs = {}, None, False
    for line in _readelf("-V", path).splitlines():
        if line.startswith("Version needs section"):
            in_needs = True
            continue
        if line.startswith("Version ") and "section" in line:
            in_needs = False
            continue
        if not in_needs:
            continue
        m = _VERNEED_FILE.search(line)
        if m:
            cur = m.group(1)
            continue
        m = _VERNEED_NAME.search(line)
        if m and cur:
            out[int(m.group(2))] = cur
    return out


def _dynamic(path):
    soname, needed, runpath = None, [], []
    for line in _readelf("-d", path).splitlines():
        m = re.search(r"\((NEEDED|SONAME|RPATH|RUNPATH)\)\s+.*?\[(.*)\]\s*$", line)
        if not m:
            continue
        tag, val = m.groups()
        if tag == "NEEDED":
            needed.append(val)
        elif tag == "SONAME":
            soname = val
        else:
            runpath.extend(p for p in val.split(":") if p)
    return soname, needed, runpath


def read_elf(path) -> Elf:
    path = Path(path)
    soname, needed, runpath = _dynamic(path)
    vidx = _verneed(path)
    undefs, defs = [], {}
    for line in _readelf("--dyn-syms", path).splitlines():
        f = line.split()
        if len(f) < 8 or not f[0].endswith(":") or not f[0][:-1].isdigit():
            continue
        # Num: Value Size Type Bind Vis [<other>...] Ndx Name [(idx)]
        rest = f[6:]
        while rest and rest[0].startswith("["):    # st_other annotations
            while rest and not rest[0].endswith("]"):
                rest = rest[1:]
            rest = rest[1:]
        if len(rest) < 2:
            continue
        ndx, raw = rest[0], rest[1]
        idx = None
        if len(rest) > 2 and re.fullmatch(r"\(\d+\)", rest[2]):
            idx = int(rest[2][1:-1])
        size = int(f[2], 0) if f[2].startswith("0x") else int(f[2])
        name, _, ver = raw.partition("@")
        default = not ver or ver.startswith("@")
        ver = ver.lstrip("@") or None
        if not name:
            continue
        if ndx == "UND":
            vfile = vidx.get(idx) if ver else None
            undefs.append(Sym(name, ver, vfile, f[3], f[4], size))
        elif f[4] in ("GLOBAL", "WEAK", "GNU_UNIQUE") and f[5] in ("DEFAULT", "PROTECTED"):
            defs.setdefault(name, []).append(
                Sym(name, ver, None, f[3], f[4], size, default))
    return Elf(path, soname, needed, runpath, undefs, defs)


def shared_objects(root: Path):
    """Regular ``*.so``/``*.so.N`` ELF files under ``root``, symlinks not followed."""
    for dirpath, _dirs, files in os.walk(root, followlinks=False):
        for f in sorted(files):
            if not (f.endswith(".so") or ".so." in f):
                continue
            p = Path(dirpath) / f
            if not p.is_symlink() and p.is_file() and is_elf(p):
                yield p


def is_elf(path) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"\x7fELF"
    except OSError:
        return False


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def installed_dists(sp: Path) -> dict:
    """``{normalized name: (dist-info dir, version, [files under sp])}``."""
    out = {}
    for info in sorted(sp.glob("*.dist-info")):
        meta = info / "METADATA"
        if not meta.is_file():
            continue
        name = version = None
        for line in meta.read_text(errors="replace").splitlines():
            if line.startswith("Name:") and name is None:
                name = line.split(":", 1)[1].strip()
            elif line.startswith("Version:") and version is None:
                version = line.split(":", 1)[1].strip()
            elif not line.strip():
                break
        if not name:
            continue
        files = []
        bindir = sp.parents[2] / "bin" if len(sp.parents) > 2 else None
        record = info / "RECORD"
        if record.is_file():
            for row in record.read_text(errors="replace").splitlines():
                rel = row.rsplit(",", 2)[0] if row.count(",") >= 2 else row
                if not rel:
                    continue
                p = Path(os.path.normpath(sp / rel))
                if not _inside(p, sp) and not (bindir and _inside(p, bindir)):
                    continue                 # outside site-packages and <prefix>/bin
                if info in p.parents or p == info:
                    continue                 # the dist-info itself stays
                files.append(p)
        out[_norm(name)] = (info, version, files)
    return out


def _inside(p: Path, root: Path) -> bool:
    try:
        Path(os.path.normpath(p)).relative_to(Path(os.path.normpath(root)))
        return True
    except ValueError:
        return False


def _resolve_needed(elf: Elf, soname: str, sp: Path):
    origin = str(elf.path.parent)
    for entry in elf.runpath:
        d = Path(entry.replace("$ORIGIN", origin).replace("${ORIGIN}", origin))
        cand = d / soname
        try:
            found = cand.exists()
        except OSError:              # an RPATH into an unreadable build dir
            found = False
        if found:
            try:
                cand.resolve().relative_to(sp.resolve())
            except ValueError:
                return None          # the loader takes this first hit: not ours
            return Path(os.path.normpath(cand))
    return None


_SYSTEM_LIB_DIRS = ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
                    "/lib64", "/usr/lib64", "/usr/local/lib")


def _system_libraries() -> dict:
    """``{soname: path}`` from ``ldconfig -p``, else the usual directories."""
    out = {}
    try:
        text = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True,
                              check=False).stdout
    except OSError:
        text = ""
    for line in text.splitlines():
        if "=>" in line and ("x86-64" in line or "64bit" in line):
            out.setdefault(line.split()[0], line.split("=>", 1)[1].strip())
    for d in _SYSTEM_LIB_DIRS:
        try:
            for f in os.listdir(d):
                out.setdefault(f, os.path.join(d, f))
        except OSError:
            pass
    return out


def defined_elsewhere(sp: Path, kept: dict) -> frozenset:
    """Names a kept library defines: the kept closure and the system libraries it needs."""
    names = set()
    system = None
    for elf in kept.values():
        names.update(elf.defs)
    wanted = set()
    for elf in kept.values():
        for n in elf.needed:
            if _resolve_needed(elf, n, sp) is None:
                wanted.add(n)
    if wanted:
        system = _system_libraries()
        for n in sorted(wanted):
            path = system.get(n)
            if path and is_elf(path):
                names.update(read_elf(path).defs)
    return frozenset(names)


def import_closure(sp: Path, removed: set, cache: dict) -> tuple:
    """Walk DT_NEEDED from torch's entry objects -> ``(kept {path: Elf}, edges {removed path:
    [kept consumers]})``; removed libraries are not descended into."""
    entries = sorted({p for g in ENTRY_GLOBS for p in sp.glob(g)
                      if p.is_file() and p.resolve() not in removed})
    if not any(p.name.startswith("_C.") for p in entries):
        raise StubError(f"no torch/_C extension under {sp}")
    kept, edges, todo = {}, {}, list(entries)
    while todo:
        p = todo.pop()
        if p in kept:
            continue
        elf = cache.get(p) or cache.setdefault(p, read_elf(p))
        kept[p] = elf
        for so in elf.needed:
            dep = _resolve_needed(elf, so, sp)
            if dep is None:
                continue                     # system library
            if dep.resolve() in removed:
                edges.setdefault(dep, []).append(elf)
            elif dep not in kept:
                todo.append(dep)
    return kept, edges


def required_symbols(consumers, soname: str, real: Elf | None,
                     elsewhere: frozenset = frozenset()) -> dict:
    """``{(name, version): Sym or None}`` that ``consumers`` import from ``soname``. Versioned
    references are attributed by ``.gnu.version_r``; an unversioned one only when ``real``
    defines it and nothing kept does (cuFile weakly defines libstdc++'s stringstream
    constructors, and an aborting stub of those could win the binding)."""
    need = {}
    for c in consumers:
        for u in c.undefs:
            if u.vfile is not None:
                if u.vfile == soname:
                    d = None
                    if real is not None:
                        d = next((s for s in real.defs.get(u.name, ())
                                  if s.version == u.version), None)
                    need[(u.name, u.version)] = d
            elif real is not None and u.name in real.defs and u.name not in elsewhere:
                syms = real.defs[u.name]
                # An unversioned ref binds the default (@@) definition.
                d = next((s for s in syms if s.default), syms[0])
                need[(u.name, d.version)] = d
    return need


def check_coverage(consumers, stub: Elf, soname: str, real: Elf | None = None,
                   elsewhere: frozenset = frozenset()) -> list:
    """Missing ``name@version`` strings (empty: covered)."""
    have = stub.exports()
    missing = []
    for (name, ver) in sorted(required_symbols(consumers, soname, real, elsewhere),
                              key=lambda k: (k[0], k[1] or "")):
        if (name, ver) not in have:
            missing.append(f"{name}@{ver}" if ver else name)
    return missing


def _c_string(s: str) -> str:
    return '"' + (s.replace("\\", "\\\\").replace('"', '\\"')
                  .replace("\n", "\\n")) + '"'


def stub_source(soname: str, need: dict) -> tuple:
    """``(C source, version script or None)`` for one stub library."""
    lines = [
        "#include <stdlib.h>",
        "#include <string.h>",
        "#include <unistd.h>",
        f"static const char kbox_tag[] __attribute__((used)) = "
        f"{_c_string(STUB_TAG + ': ' + soname)};",
        "__attribute__((noreturn, cold)) static void kbox_die(const char *sym) {",
        f"  static const char a[] = {_c_string(STUB_TAG + ': ' + soname + ': ')};",
        f"  static const char b[] = {_c_string(' was called, but ' + _STUB_HINT + chr(10))};",
        "  ssize_t r = write(2, a, sizeof a - 1);",
        "  r = write(2, sym, strlen(sym));",
        "  r = write(2, b, sizeof b - 1); (void)r;",
        "  abort();",
        "}",
    ]
    by_ver = {}
    for (name, ver), d in sorted(need.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        typ = d.type if d is not None else "FUNC"
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise StubError(f"{soname}: cannot stub symbol {name!r} (not a C identifier)")
        if typ in ("FUNC", "IFUNC"):
            lines.append(f"void {name}(void) {{ kbox_die({_c_string(name)}); }}")
        else:
            # A data object cannot fail loudly (a stub reads as zeros):
            # refuse, and keep the library.
            raise StubError(f"{soname}: torch imports {typ} symbol {name}; a stub "
                            "cannot make a data symbol fail loudly, so it is not "
                            "generated (keep this library: drop its wheel from "
                            "REMOVED_DISTS)")
        by_ver.setdefault(ver, []).append(name)
    script = None
    if any(v is not None for v in by_ver):
        nodes = []
        for ver in sorted(v for v in by_ver if v is not None):
            body = "".join(f" {n};" for n in by_ver[ver])
            nodes.append(f"{ver} {{ global:{body} }};")
        unver = by_ver.get(None, [])
        if unver:
            # Anonymous version nodes cannot mix with named ones.
            raise StubError(f"{soname}: mixes versioned and unversioned "
                            f"definitions ({unver[:3]}...); not generated")
        nodes[-1] = nodes[-1][:-2] + " local: *; };"
        script = "\n".join(nodes) + "\n"
    return "\n".join(lines) + "\n", script


def build_stub(soname: str, need: dict, out_dir: Path, cc: str = "gcc") -> Path:
    src, script = stub_source(soname, need)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = out_dir / f"{soname}.c"
    c.write_text(src)
    out = out_dir / soname
    args = [cc, "-shared", "-fPIC", "-O1", "-o", str(out), str(c),
            f"-Wl,-soname,{soname}", "-Wl,--no-undefined"]
    if script:
        m = out_dir / f"{soname}.map"
        m.write_text(script)
        args.append(f"-Wl,--version-script,{m}")
    try:
        r = subprocess.run(args, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise StubError(f"{cc} not found (a C compiler is needed)") from exc
    if r.returncode != 0:
        raise StubError(f"compiling the {soname} stub failed: {r.stderr[-2000:]}")
    return out


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(sp: Path, *, keep_triton: bool, work: Path, dists_to_remove=None) -> dict:
    """Generate and check every stub into ``work``; touch nothing in ``sp``."""
    sp = Path(sp).resolve()
    dists = installed_dists(sp)
    names = list(REMOVED_DISTS if dists_to_remove is None else dists_to_remove)
    names += [] if keep_triton else [TRITON_DIST]
    missing = [n for n in names if _norm(n) not in dists]
    if missing:
        have = sorted(d for d in dists if d.startswith(("nvidia", "triton")))
        raise StubError(f"wheels to strip are not installed: {missing}; "
                        f"installed: {have}. A torch bump renamed them? "
                        f"Update REMOVED_DISTS in {Path(__file__).name}.")
    if "torch" not in dists:
        raise StubError(f"torch is not installed under {sp}")
    removed_files = []
    for n in names:
        removed_files.extend(f for f in dists[_norm(n)][2] if f.exists() or f.is_symlink())
    removed = {f.resolve() for f in removed_files if f.exists()}
    cache = {}
    kept, edges = import_closure(sp, removed, cache)

    elsewhere = defined_elsewhere(sp, kept)
    stubs, missing_cov = {}, {}
    for real_path, consumers in sorted(edges.items()):
        real = read_elf(real_path)
        soname = real.soname or real_path.name
        if soname != real_path.name:
            raise StubError(f"{real_path}: SONAME {soname} differs from the "
                            "file name the loader looks up; not handled")
        # Every closure object: a WEAK reference binds to NULL silently, which LD_BIND_NOW accepts.
        closure = list(kept.values())
        need = required_symbols(closure, soname, real, elsewhere)
        absent = [k for k, d in need.items() if d is None]
        if absent:
            raise StubError(f"{soname}: torch imports {len(absent)} symbols the "
                            f"real library does not define, e.g. {absent[:3]}")
        out = build_stub(soname, need, work)
        stub = read_elf(out)
        gap = check_coverage(closure, stub, soname, real, elsewhere)
        bad_needed = [n for n in stub.needed if not n.startswith(("libc.so", "ld-linux"))]
        if gap:
            missing_cov[soname] = gap
        if bad_needed:
            raise StubError(f"{soname} stub needs {bad_needed}; it must not")
        stubs[soname] = {"path": str(real_path.relative_to(sp)),
                         "stub": str(out),
                         "symbols": len(need),
                         "consumers": sorted(str(c.path.relative_to(sp)) for c in consumers),
                         "sha256": _sha256(out),
                         "real_bytes": real_path.stat().st_size}
    if missing_cov:
        detail = "; ".join(f"{s}: {len(g)} missing, e.g. {g[:5]}"
                           for s, g in sorted(missing_cov.items()))
        raise StubError(f"stub coverage check FAILED: {detail}")

    # Kept objects outside the closure needing a removed library get an empty stub at the path
    # their RPATH finds, so their dlopen fails on every base.
    removed_sonames = {p.name for p in removed}
    lazy, empty = {}, {}
    for p in shared_objects(sp):
        if p.resolve() in removed or p in kept:
            continue
        soname, needed, runpath = _dynamic(p)
        elf = Elf(p, soname, needed, runpath, [], {})
        gone = []
        for n in needed:
            dep = _resolve_needed(elf, n, sp)
            if dep is not None and dep.resolve() in removed:
                gone.append(n)
                if n not in stubs:
                    empty.setdefault(n, dep)
            elif dep is None and n in removed_sonames:
                gone.append(n)       # found on the system path only: reported
        if gone:
            lazy[str(p.relative_to(sp))] = sorted(gone)
    for soname, dep in sorted(empty.items()):
        out = build_stub(soname, {}, work)
        stubs[soname] = {"path": str(dep.relative_to(sp)), "stub": str(out),
                         "symbols": 0, "consumers": [], "empty": True,
                         "sha256": _sha256(out), "real_bytes": dep.stat().st_size}
    torch_version = dists["torch"][1]
    return {"torch": torch_version,
            "removed_dists": {n: dists[_norm(n)][1] for n in names},
            "removed_files": [os.path.relpath(f, sp) for f in removed_files],
            "removed_bytes": sum(f.stat().st_size for f in removed_files
                                 if f.is_file() and not f.is_symlink()),
            "stubs": stubs,
            "lazy_unloadable": lazy,
            # The objects the coverage check read: the stubs are good for these bytes.
            "closure": sorted(str(p.relative_to(sp)) for p in kept),
            "kept_triton": keep_triton}


def _bind_now_import(python: str, preload=(), site_packages=None) -> None:
    """``import torch`` with eager binding, then again with each stub preloaded RTLD_GLOBAL, so
    a stub that would win a binding elsewhere fails here, not in a worker. With
    ``site_packages``, ``python`` must import torch from there, or the check tested other files."""
    code = ("import torch, torch.cuda; "
            "x = torch.arange(8, dtype=torch.float32); "
            "assert float(x.sum()) == 28.0; print(torch.__version__); print(torch.__file__)")
    pre = ("import ctypes, sys\n"
           "for p in sys.argv[1:]: ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)\n")
    env = dict(os.environ, LD_BIND_NOW="1")
    for what, argv in (("", [python, "-c", code]),
                       (" with the stubs preloaded", [python, "-c", pre + code,
                                                      *map(str, preload)])):
        if what and not preload:
            continue
        r = subprocess.run(argv, capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise StubError(f"LD_BIND_NOW import of torch{what} FAILED with the "
                            f"stubs in place (rc {r.returncode}):\n{r.stderr[-3000:]}")
        if site_packages is not None and not what:
            lines = r.stdout.strip().splitlines()
            where = Path(lines[-1]).resolve() if lines else None
            if where is None or not _inside(where, Path(site_packages).resolve()):
                raise StubError(f"{python} imports torch from {where}, not from "
                                f"{site_packages}, so the import check did not test the stubs")


def apply(sp: Path, *, keep_triton: bool = False, python: str = sys.executable,
          import_check: bool = True, dists_to_remove=None) -> dict:
    sp = Path(sp).resolve()
    with tempfile.TemporaryDirectory(prefix="kbox-torch-stubs-") as tmp:
        result = plan(sp, keep_triton=keep_triton, work=Path(tmp),
                      dists_to_remove=dists_to_remove)
        stub_files = {s: Path(v["stub"]) for s, v in result["stubs"].items()}
        _install(sp, result, stub_files)
    if import_check:
        _bind_now_import(python, [sp / v["path"] for v in result["stubs"].values()
                                  if not v.get("empty")])
    problems = verify(sp)
    if problems:
        raise StubError("post-apply verify FAILED: " + "; ".join(problems))
    return result


def _install(sp: Path, result: dict, stub_files: dict) -> None:
    """Swap the planned files for the stubs and write the manifest; ``apply`` and
    ``apply_prebuilt`` share it, so both leave the same tree."""
    for rel in result["removed_files"]:
        p = sp / rel
        if p.is_symlink() or p.is_file():
            p.unlink()
    for soname, info in result["stubs"].items():
        dst = sp / info["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(stub_files[soname], dst)
        os.chmod(dst, 0o755)
        info["stub"] = info["path"]
    for rel in sorted({str(Path(r).parent) for r in result["removed_files"]},
                      key=len, reverse=True):
        d = Path(os.path.normpath(sp / rel))
        while d != sp and _inside(d, sp) and d.is_dir() and not any(d.iterdir()):
            d.rmdir()
            d = d.parent
    (sp / MANIFEST).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")


def verify(sp: Path, *, symbols: bool = True) -> list:
    """Re-check an applied tree without the real libraries: every stub is the manifest's file
    and every versioned reference into a stubbed library is exported. Returns problems.
    ``symbols=False`` keeps only the file checks, which need no ``readelf``."""
    sp = Path(sp).resolve()
    mf = sp / MANIFEST
    if not mf.is_file():
        return [f"no {MANIFEST} under {sp}"]
    man = json.loads(mf.read_text())
    problems = []
    stub_paths = {}
    for soname, info in man["stubs"].items():
        p = sp / info["path"]
        if not p.is_file():
            problems.append(f"{soname}: stub {p} is missing")
            continue
        if _sha256(p) != info["sha256"]:
            problems.append(f"{soname}: {p} is not the generated stub (sha256)")
        stub_paths[p.resolve()] = soname
    if symbols:
        cache = {}
        kept, edges = import_closure(sp, set(stub_paths), cache)
        for p in edges:
            soname = stub_paths[p.resolve()]
            gap = check_coverage(list(kept.values()), read_elf(p), soname, None)
            if gap:
                problems.append(f"{soname}: {len(gap)} versioned imports not "
                                f"exported, e.g. {gap[:5]}")
    for rel in man["removed_files"]:
        p = sp / rel
        if (p.exists() or p.is_symlink()) and p.resolve() not in stub_paths:
            problems.append(f"{rel} should have been removed")
    return problems


# ``export`` writes this beside the stubs it built; ``apply_prebuilt`` reads it.
PREBUILT_MANIFEST = "torch_stubs_prebuilt.json"
PREBUILT_FORMAT = "kernelbox-torch-stubs-prebuilt@1"


def _file_record(sp: Path, rel: str) -> dict:
    p = sp / rel
    if p.is_symlink():
        return {"path": rel, "symlink": os.readlink(p)}
    return {"path": rel, "sha256": _sha256(p), "size": p.stat().st_size}


# ``export`` also writes the kept set here, one ``name==version`` per line, for a lock.
KEPT_FILE = "kept.txt"


def _dist_files(sp: Path, dists: dict, names) -> dict:
    """``{name: [path under sp]}`` of the files each wheel's RECORD lists that are present."""
    return {n: [os.path.relpath(f, sp) for f in dists[_norm(n)][2]
                if f.exists() or f.is_symlink()] for n in names}


def _requires(info: Path) -> list:
    """The ``Requires-Dist`` values of a dist-info's METADATA headers."""
    out = []
    for line in (info / "METADATA").read_text(errors="replace").splitlines():
        if not line.strip():
            break
        if line.startswith("Requires-Dist:"):
            out.append(line.split(":", 1)[1].strip())
    return out


def kept_set(sp: Path, stripped) -> list:
    """``name==version`` of every distribution in ``sp`` that torch needs once the
    ``stripped`` ones are gone: torch's dependency closure, extras and markers evaluated for
    this site-packages' Python, never descending into a stripped dist. A dependency that is
    not installed refuses, so the set comes from a complete install. Needs ``packaging``
    (``export`` runs on the producer, not in the image)."""
    try:
        from packaging.requirements import Requirement
    except ImportError as exc:
        raise StubError("the kept set needs the packaging module (run export with a Python "
                        "that has it, e.g. the studio venv)") from exc
    sp = Path(sp).resolve()
    dists = installed_dists(sp)
    gone = {_norm(n) for n in stripped}
    env = {}
    m = re.search(r"python(\d+\.\d+)", str(sp))
    if m:
        env = {"python_version": m.group(1)}
    seen, missing = {}, []
    todo = [("torch", frozenset(), "the request")]
    while todo:
        name, extras, why = todo.pop()
        key = _norm(name)
        if key in gone:
            continue
        if key not in dists:
            missing.append(f"{name} (needed by {why})")
            continue
        done = seen.get(key)
        wanted = {""} | set(extras)
        new = wanted if done is None else wanted - done
        seen[key] = (done or set()) | wanted
        for raw in _requires(dists[key][0]):
            req = Requirement(raw)
            for extra in new:
                if req.marker is None:
                    hit = extra == ""
                else:
                    hit = req.marker.evaluate(dict(env, extra=extra))
                if hit:
                    todo.append((req.name, frozenset(req.extras), name))
                    break
    if missing:
        raise StubError(f"torch's dependencies are not all installed under {sp}, so the kept "
                        f"set would be short: {sorted(set(missing))[:8]}")
    return sorted(f"{k}=={dists[k][1]}" for k in seen)


def export(sp: Path, out_dir: Path, *, keep_triton: bool = False,
           dists_to_remove=None) -> dict:
    """Plan and build the stubs against the torch installed in ``sp`` (needs gcc and readelf;
    ``sp`` is not changed) and write them to ``out_dir`` with ``PREBUILT_MANIFEST``, so that
    ``apply_prebuilt`` can install them on a box that has neither tool. ``KEPT_FILE`` lists
    what an install needs beside them (``kept_set``), so the stripped wheels need never be
    downloaded."""
    sp = Path(sp).resolve()
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise StubError(f"{out_dir} is not empty; export writes into an empty directory")
    with tempfile.TemporaryDirectory(prefix="kbox-torch-stubs-") as tmp:
        result = plan(sp, keep_triton=keep_triton, work=Path(tmp),
                      dists_to_remove=dists_to_remove)
        kept = kept_set(sp, result["removed_dists"])
        out_dir.mkdir(parents=True, exist_ok=True)
        stubs = []
        for soname, info in sorted(result["stubs"].items()):
            shutil.copyfile(info["stub"], out_dir / soname)
            info["stub"] = info["path"]          # what apply() records once installed
            stubs.append({"soname": soname, "path": info["path"], "file": soname,
                          "sha256": _sha256(out_dir / soname),
                          "size": (out_dir / soname).stat().st_size})
    man = {"format": PREBUILT_FORMAT,
           "torch": {"name": "torch", "version": result["torch"]},
           "keep_triton": keep_triton,
           "dists": result["removed_dists"],
           # The stubs were checked against these torch objects, and they replace exactly
           # these files: apply_prebuilt refuses any other bytes.
           "closure": [_file_record(sp, rel) for rel in result["closure"]],
           "removed_files": [_file_record(sp, rel) for rel in result["removed_files"]],
           # Which wheel each file to remove belongs to, so an install that never had a
           # stripped wheel can be told from one that lost part of it.
           "dist_files": _dist_files(sp, installed_dists(sp), result["removed_dists"]),
           # torch's dependencies minus the stripped ones: an install needs these and no more.
           "kept": kept,
           "stubs": stubs,
           # The MANIFEST that apply() would write, so verify() reads both trees alike.
           "manifest": result}
    (out_dir / PREBUILT_MANIFEST).write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    (out_dir / KEPT_FILE).write_text("".join(f"{k}\n" for k in kept))
    return man


def _allowed(sp: Path, rel: str) -> Path:
    """``sp / rel``, refused unless it stays in site-packages or ``<prefix>/bin``, as
    ``installed_dists`` keeps a wheel's files."""
    p = Path(os.path.normpath(sp / rel))
    bindir = sp.parents[2] / "bin" if len(sp.parents) > 2 else None
    if not (_inside(p, sp) or (bindir and _inside(p, bindir))):
        raise StubError(f"prebuilt manifest names {rel!r}, outside {sp}")
    return p


# The one way out of site-packages a wheel's RECORD takes: a script in ``<prefix>/bin``.
_BIN_PREFIX = "../../../bin/"
_STUB_NAME = re.compile(r"lib[A-Za-z0-9_+-]+(\.[A-Za-z0-9_+-]+)*\.so(\.[0-9]+)*")


def _safe_rel(sp: Path, rel, *, bin_ok: bool = True) -> Path:
    """``sp / rel`` for a path the prebuilt manifest names, refused unless it is relative,
    has no ``.`` or ``..`` part (except a plain file under ``<prefix>/bin``, as triton's
    RECORD has), and lands, symlinks resolved, inside site-packages (or that bin dir)."""
    bad = not isinstance(rel, str) or not rel or "\\" in rel or "\0" in rel or rel.startswith("/")
    if not bad:
        rest = rel
        if bin_ok and rel.startswith(_BIN_PREFIX):
            rest = rel[len(_BIN_PREFIX):]
            bad = "/" in rest
        bad = bad or any(x in ("", ".", "..") for x in rest.split("/"))
    if bad:
        raise StubError(f"prebuilt manifest names an unsafe path {rel!r}")
    p = _allowed(sp, rel)
    roots = [sp] + ([sp.parents[2] / "bin"] if bin_ok and len(sp.parents) > 2 else [])
    real = Path(os.path.realpath(p.parent)) / p.name
    if not any(_inside(real, Path(os.path.realpath(r))) for r in roots):
        raise StubError(f"prebuilt manifest path {rel!r} resolves to {real}, outside {sp}")
    return p


def _checked_manifest(sp: Path, pre: dict, mf: Path) -> dict:
    """The nested ``manifest`` (what ``_install`` acts on and writes), refused unless every
    path in it is safe and it says exactly what the checked outer lists say: the same files
    to remove, the same stubs at the same paths with the same bytes."""
    try:
        result = pre["manifest"]
        removed = [r["path"] for r in pre["removed_files"]]
        outer = {st["soname"]: st for st in pre["stubs"]}
        inner = result["stubs"]
        for rec in pre["removed_files"] + pre["closure"]:
            _safe_rel(sp, rec["path"])
        for fs in (pre.get("dist_files") or {}).values():
            for rel in fs:
                _safe_rel(sp, rel)
        if len(outer) != len(pre["stubs"]) or len(set(removed)) != len(removed):
            raise StubError(f"{mf}: a stub or a file to remove is listed twice")
        if list(result["removed_files"]) != removed:
            raise StubError(f"{mf}: the files manifest.removed_files names differ from the "
                            "checked removed_files")
        if set(inner) != set(outer):
            raise StubError(f"{mf}: manifest.stubs and the checked stubs name different "
                            "libraries")
        for soname, st in outer.items():
            info = inner[soname]
            path = st["path"]
            _safe_rel(sp, path, bin_ok=False)
            if not (_STUB_NAME.fullmatch(soname) and Path(path).name == soname
                    and Path(st["file"]).name == st["file"] == soname):
                raise StubError(f"{mf}: stub {soname!r} is not a library name at {path!r}")
            if (info.get("path"), info.get("stub", path), info.get("sha256")) != (
                    path, path, st["sha256"]):
                raise StubError(f"{mf}: manifest.stubs[{soname!r}] differs from the checked "
                                "stub entry (path or sha256)")
            if path not in removed:
                raise StubError(f"{mf}: stub {soname} would be written at {path!r}, which is "
                                "not a file of a stripped wheel")
    except (KeyError, TypeError, AttributeError) as exc:
        raise StubError(f"{mf} is malformed: {exc!r}") from exc
    return result


def _mismatches(sp: Path, records) -> list:
    bad = []
    for rec in records:
        p = _safe_rel(sp, rec["path"])
        if "symlink" in rec:
            if not p.is_symlink() or os.readlink(p) != rec["symlink"]:
                bad.append(f"{rec['path']} (not the symlink to {rec['symlink']})")
        elif p.is_symlink() or not p.is_file():
            bad.append(f"{rec['path']} (missing)")
        elif p.stat().st_size != rec["size"] or _sha256(p) != rec["sha256"]:
            bad.append(f"{rec['path']} (other bytes)")
    return bad


def apply_prebuilt(sp: Path, prebuilt_dir: Path, *, python: str = sys.executable,
                   import_check: bool = True, stripped_absent: bool = False) -> dict:
    """Install the stubs ``export`` built, with Python alone (no gcc, no readelf). Before
    changing ``sp`` it refuses unless torch, the wheels to strip and every file the manifest
    names match it byte for byte; then it copies the stubs in, removes the files, writes
    ``MANIFEST`` and runs the eager-binding import check with ``python``, which must import
    torch from ``sp``. Rerunning it on a tree it already applied only rechecks.

    ``stripped_absent`` is for an install of torch plus the manifest's ``kept`` set only: a
    stripped wheel with no dist-info and none of its files is accepted (nothing to remove).
    One partly there (files without a dist-info, or a dist-info missing files) still
    refuses, and torch's own objects and the stubs are checked either way."""
    sp = Path(sp).resolve()
    src = Path(prebuilt_dir)
    mf = src / PREBUILT_MANIFEST
    try:
        pre = json.loads(mf.read_text())
    except (OSError, ValueError) as exc:
        raise StubError(f"cannot read the prebuilt manifest {mf}: {exc}") from exc
    if not isinstance(pre, dict) or pre.get("format") != PREBUILT_FORMAT:
        raise StubError(f"{mf} has format {pre.get('format') if isinstance(pre, dict) else None!r}"
                        f", not {PREBUILT_FORMAT}")
    # Before anything reads or writes sp: the one list of paths, checked.
    result = _checked_manifest(sp, pre, mf)
    preload = [sp / v["path"] for v in result["stubs"].values() if not v.get("empty")]

    if (sp / MANIFEST).exists():
        try:
            same = json.loads((sp / MANIFEST).read_text()) == result
        except ValueError:
            same = False
        problems = verify(sp, symbols=False) if same else []
        if same and not problems:
            # the stubs were checked against torch's bytes once; a rerun checks torch again too
            dists = installed_dists(sp)
            have = dists.get(_norm(pre["torch"]["name"]))
            if have is None or have[1] != pre["torch"]["version"]:
                problems = [f"{pre['torch']['name']} {have[1] if have else '(missing)'} is installed, "
                            f"not {pre['torch']['version']}"]
            else:
                problems = _mismatches(sp, pre["closure"])
        if not same or problems:
            raise StubError(f"{sp} already has other or damaged stubs applied ({MANIFEST}: "
                            f"{'; '.join(problems) or 'another manifest'}); reinstall torch")
        if import_check:
            _bind_now_import(python, preload, site_packages=sp)
        return result

    dists = installed_dists(sp)
    want = pre["torch"]
    have = dists.get(_norm(want["name"]))
    if have is None:
        raise StubError(f"{want['name']} is not installed under {sp}")
    if have[1] != want["version"]:
        raise StubError(f"{want['name']} {have[1]} is installed, but these stubs were built "
                        f"for {want['name']} {want['version']}")
    by_dist = pre.get("dist_files")
    if by_dist is not None and (set(by_dist) != set(pre["dists"]) or sorted(
            r for fs in by_dist.values() for r in fs) != sorted(
            r["path"] for r in pre["removed_files"])):
        raise StubError(f"{mf}: dist_files does not match dists and removed_files")
    if stripped_absent and by_dist is None:
        raise StubError(f"{mf} has no dist_files, so an absent wheel cannot be told from a "
                        "partly removed one; export it again")
    present = []
    for name, ver in sorted(pre["dists"].items()):
        d = dists.get(_norm(name))
        if d is None and stripped_absent:
            infos = [i.name for i in sp.glob("*.dist-info")
                     if _norm(i.name[:-len(".dist-info")].rsplit("-", 1)[0]) == _norm(name)]
            left = [r for r in by_dist[name] if os.path.lexists(_safe_rel(sp, r))]
            if infos or left:
                raise StubError(f"wheel to strip {name} is partly installed (no usable "
                                f"METADATA, but {infos[:1] or left[:3]} present); "
                                "reinstall it whole or remove it whole")
            continue
        if d is None or d[1] != ver:
            raise StubError(f"wheel to strip {name} is "
                            f"{'not installed' if d is None else d[1]}, but these stubs "
                            f"were built with {name} {ver}")
        present.append(name)
    listed = {r for fs in _dist_files(sp, dists, present).values() for r in fs}
    if by_dist is None:
        named = {r["path"] for r in pre["removed_files"]}
    else:
        named = {r for n in present for r in by_dist[n]}
    if listed != named:
        diff = sorted(listed ^ named)
        raise StubError(f"the wheels' RECORDs list {len(listed)} files to remove, the prebuilt "
                        f"manifest {len(named)}; they differ in {diff[:5]}")
    bad = _mismatches(sp, pre["closure"])
    if bad:
        raise StubError(f"torch under {sp} is another build than the stubs were checked "
                        f"against: {len(bad)} objects differ, e.g. {bad[:5]}")
    bad = _mismatches(sp, [r for r in pre["removed_files"] if r["path"] in named])
    if bad:
        raise StubError(f"{len(bad)} files to remove are not the ones the stubs were built "
                        f"against, e.g. {bad[:5]}")
    stub_files = {}
    for st in pre["stubs"]:
        f = src / st["file"]
        if not f.is_file() or f.stat().st_size != st["size"] or _sha256(f) != st["sha256"] \
                or st["sha256"] != result["stubs"][st["soname"]]["sha256"]:
            raise StubError(f"prebuilt stub {f} is missing or not the exported one (sha256)")
        stub_files[st["soname"]] = f
    if set(stub_files) != set(result["stubs"]):
        raise StubError(f"{mf}: the stub list and the manifest's stubs differ")

    _install(sp, result, stub_files)
    if import_check:
        _bind_now_import(python, preload, site_packages=sp)
    problems = verify(sp, symbols=False)
    if problems:
        raise StubError("post-apply verify FAILED: " + "; ".join(problems))
    return result


def default_site_packages() -> Path:
    import importlib.util
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        raise StubError("torch is not importable here")
    return Path(spec.origin).resolve().parent.parent


_REMOTE_SCRIPT = "/tmp/kbox_torch_stubs.py"


def image_commands(*, keep_triton: bool = False) -> list:
    """Shell commands for one image layer: write this module, apply, clean. The module rides
    inside the command (zlib+base64), so the layer's cache key is this file's content."""
    blob = base64.b64encode(zlib.compress(Path(__file__).read_bytes(), 9)).decode()
    write = ("python -c \"import base64,sys,zlib; open(sys.argv[2],'wb')"
             ".write(zlib.decompress(base64.b64decode(sys.argv[1])))\" "
             f"{blob} {_REMOTE_SCRIPT}")
    return [write,
            f"python {_REMOTE_SCRIPT} apply" + (" --keep-triton" if keep_triton else ""),
            f"rm -f {_REMOTE_SCRIPT}"]


# The last check, on the finished image with kernelbox installed: nothing later restored a
# stripped wheel or broke the closure.
FINAL_CHECK = "python -m kernelbox._torch_stubs verify --import"


def add_torch_stubs(image, *, keep_triton: bool = False):
    """``image`` plus one layer swapping the unused CUDA math wheels for checked stubs,
    right after the torch layers."""
    return image.run_commands(*image_commands(keep_triton=keep_triton))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("apply", "plan", "verify", "export", "apply-prebuilt"):
        p = sub.add_parser(name)
        p.add_argument("--site-packages", type=Path, default=None)
        if name in ("apply", "plan", "export"):
            p.add_argument("--keep-triton", action="store_true")
        if name in ("plan", "export"):
            p.add_argument("--out", type=Path, required=True)
        if name in ("apply", "apply-prebuilt"):
            p.add_argument("--no-import-check", action="store_true")
        if name == "apply-prebuilt":
            p.add_argument("--prebuilt", type=Path, required=True,
                           help=f"the directory export wrote ({PREBUILT_MANIFEST} and stubs)")
            p.add_argument("--python", default=sys.executable,
                           help="the interpreter that imports torch from --site-packages")
            p.add_argument("--stripped-absent", action="store_true",
                           help="accept stripped wheels that were never installed "
                                f"(torch installed with only the {KEPT_FILE} set)")
        if name == "verify":
            p.add_argument("--import", dest="import_check", action="store_true",
                           help="also the LD_BIND_NOW import (plain and stubs preloaded)")
            p.add_argument("--files-only", action="store_true",
                           help="only the stub and removed-file checks, without readelf")
    a = ap.parse_args(argv)
    try:
        sp = a.site_packages or default_site_packages()
        if a.cmd == "plan":
            res = plan(sp, keep_triton=a.keep_triton, work=a.out)
        elif a.cmd == "apply":
            res = apply(sp, keep_triton=a.keep_triton,
                        import_check=not a.no_import_check)
        elif a.cmd == "export":
            man = export(sp, a.out, keep_triton=a.keep_triton)
            res = man["manifest"]
            print(f"torch stubs: exported {len(res['stubs'])} stubs, {PREBUILT_MANIFEST} and "
                  f"{KEPT_FILE} ({len(man['kept'])} distributions) to {a.out}")
        elif a.cmd == "apply-prebuilt":
            res = apply_prebuilt(sp, a.prebuilt, python=a.python,
                                 import_check=not a.no_import_check,
                                 stripped_absent=a.stripped_absent)
        else:
            problems = verify(sp, symbols=not a.files_only)
            if not problems and a.import_check:
                man = json.loads((Path(sp) / MANIFEST).read_text())
                _bind_now_import(sys.executable,
                                 [Path(sp) / v["path"] for v in man["stubs"].values()
                                  if not v.get("empty")])
            for p in problems:
                print(f"verify: {p}", file=sys.stderr)
            print("verify: ok" if not problems else "verify: FAILED")
            return 1 if problems else 0
    except StubError as exc:
        print(f"torch stubs: REFUSED: {exc}", file=sys.stderr)
        return 2
    summary = {s: v["symbols"] for s, v in res["stubs"].items()}
    print(f"torch stubs: torch {res['torch']}: {len(res['stubs'])} stubs {summary}; "
          f"removed {len(res['removed_files'])} files, "
          f"{res['removed_bytes'] / 2**20:.0f} MiB; lazy-unloadable "
          f"{res['lazy_unloadable']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
