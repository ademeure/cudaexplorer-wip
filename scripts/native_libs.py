#!/usr/bin/env python3
"""The native libraries the Python code loads, and the check that each one loads.

    native_libs.py [--lib-dir DIR] [--only NAME,...]

At its switch's default, each of the five newer loaders (tracedec, idwalk, regflow, cudaparsers_ffi and viewerstore)
raises at first use when its library is missing or stale, naming the make target that builds it. The
stall walks' shared loader (cfgwalk and stallwalk, sass-isa/tools/stall/native_lib.py) falls back to
Python instead and logs "..., so Python runs" once, to a logger that shows nothing unless the process
set up logging of its own.
sassrw (sass_rw's classify and operand_roles, sassrw_native.py) falls back and logs the same way, and
timing (resolve.py through sass-isa/timing/_timing_native.py) falls back to Python without a line. So
this check is the loud part for those four and the early one for the rest. Every route that sets up a
checkout, a release, an image or a bundle builds or ships every library in LIBS and then runs this check.

The Rust scheduler's library (sass_sched_rs, loaded by sass-isa/tools/stall/sched_rs_bridge.py) is one of LIBS
whatever its switch's default is: while SASS_SCHED_RS is on the scheduler runs on it, and the bridge refuses
a library that is missing, of another ABI or built from other sources than the tree's, with no fallback to
Python. So every route builds, ships and checks it, and a missing or stale one is found here and not at the
first schedule.

It checks the libraries of the tree it sits in, as a consumer with the default settings loads them:
it first removes every library's switch and path variable (``lib_env``) from its environment, so
neither the caller's shell nor a serve's settings change the verdict, and then loads each library
through its own Python loader. A loader that refuses says why: no file, another ABI, or a port stamp
that no longer matches the sources beside it. ``--lib-dir DIR`` then points each path variable at
DIR/<file> (a bundle's set of natives). It prints one line per library and exits 1 when any does not
load, naming the make target that builds it. A stamp that still does not match after that build is a
stale port, which needs a fix in the crate, not a rebuild. This check never sees a service's own path
variable. When the file it names does not load, the five newer loaders raise at first use, while
cfgwalk's and stallwalk's log one line and run Python, sassrw's raises (an explicit path that
does not load is an error there), and timing's runs Python.
extra-tests/core/test_native_lib_lists.py holds the Makefile's and the studio image's lists to LIBS.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
#: where the loaders import from, core first: sass-isa/tools holds a link to core/rsi_core, and
#: rsi_core imported through it would look for libidwalk beside the link. sass-isa/timing (resolve.py) comes last,
#: and none of the others holds a module of that name.
PATHS = ("core", "studio/kernelscope/src", "sass-isa/tools/stall", "sass-isa/tools", "sass-isa/timing")


def _named(lib_env: str) -> str:
    """The file ``lib_env`` names, or "" when it is unset or blank (the loaders read blank as unset)."""
    return (os.environ.get(lib_env) or "").strip()


def _stall_walk(name: str) -> "str | None":
    import native_smoke                       # the stall walks' own check, which loads both of them and sassrw
    got = {n: (loaded, line) for n, loaded, line in native_smoke.libraries()}
    loaded, line = got[name]
    return None if loaded else line


def _tracedec() -> None:
    from lineinfo_split.sasstrace import native_library
    native_library()        # raises LibraryError, as sasstrace's first native decode would


def _idwalk() -> None:
    from rsi_core import idwalk
    idwalk.library()        # raises Unusable, as rsi_core.identity's first walk or hash would


def _regflow() -> "str | None":
    from regflow import regflow_native
    lib, why = regflow_native.library()   # its first pass raises Unusable with this reason
    return None if lib is not None else why


def _cudaparsers_ffi() -> None:
    from rsi_core import cudaparsers_native
    cudaparsers_native.library()    # raises NativeLibraryError, as the first native listing or line-table parse would


def _viewerstore() -> None:
    import viewerstore
    viewerstore.library()   # raises RuntimeError, as the store's first native use would (a changed BAKED constant too)


def _timing() -> "str | None":
    import resolve
    # as the default loads it, with resolve.py's stamp check: one built before an edit to resolve.py or contract.py
    # is stale
    lib, why = resolve.native_library()
    return None if lib is not None else why


def _sched_rs() -> None:
    import sched_rs_bridge
    sched_rs_bridge.library()   # raises FileNotFoundError or RuntimeError: no file, another ABI or another build stamp


class Lib(NamedTuple):
    stem: str           # the library is lib<stem>.so (lib<stem>.dylib on macOS)
    folder: str         # its crate or cargo workspace, from the repo root; the build writes target/release
    package: str        # cargo's -p in a workspace, "" for a single crate
    target: str         # the make target that builds it
    switch: str         # the on/off switch; "0" runs the Python twin
    lib_env: str        # the variable that names another library file
    loader: str         # the file of the module that loads it, from the repo root: exactly this file must load it
    load: Callable[[], "str | None"]   # loads it through its Python loader: None, or why not (or it raises why)

    @property
    def name(self) -> str:
        return "lib" + self.stem

    @property
    def loader_module(self) -> str:
        """The loader's module name, from the most specific import root (PATHS) that holds its file."""
        root = max((p for p in PATHS if self.loader.startswith(p + "/")), key=len)
        return self.loader[len(root) + 1:-len(".py")].replace("/", ".")

    @property
    def file(self) -> str:
        return f"lib{self.stem}.{'dylib' if sys.platform == 'darwin' else 'so'}"

    def path(self, root: Path = ROOT) -> Path:
        return root / self.folder / "target" / "release" / self.file


LIBS = (
    Lib("cfgwalk", "sass-isa/native/cfgwalk", "", "cfgwalk-native", "VB_NATIVE_WALK", "VB_NATIVE_LIB",
        "sass-isa/tools/stall/cfgwalk_native.py", lambda: _stall_walk("libcfgwalk")),
    Lib("stallwalk", "sass-isa/native/stallwalk", "", "stallwalk-native", "SASS_NATIVE_WALK", "SASS_NATIVE_WALK_LIB",
        "sass-isa/tools/stall/stallwalk_native.py", lambda: _stall_walk("libstallwalk")),
    Lib("tracedec", "studio/kernelscope/native/tracedec", "", "tracedec-native", "SASSTRACE_NATIVE",
        "SASSTRACE_NATIVE_LIB", "studio/kernelscope/src/lineinfo_split/sasstrace/_native.py", _tracedec),
    Lib("idwalk", "core/native/idwalk", "", "idwalk-native", "RSI_IDWALK_NATIVE", "RSI_IDWALK_LIB",
        "core/rsi_core/_idwalk.py", _idwalk),
    Lib("regflow", "sass-isa/native/regflow", "", "regflow-native", "REGFLOW_NATIVE", "REGFLOW_NATIVE_LIB",
        "sass-isa/tools/stall/regflow/regflow_native.py", _regflow),
    Lib("cudaparsers_ffi", "cudaparsers/ffi", "", "cudaparsers-ffi", "CUDAPARSERS_NATIVE", "CUDAPARSERS_NATIVE_LIB",
        "core/rsi_core/cudaparsers_native.py", _cudaparsers_ffi),
    # sass_rw's classify and operand_roles. It falls back to Python as the two stall walks do, and the same
    # check of theirs (native_smoke) loads it. It has four crates.io crates, which Cargo fetches on the
    # first build.
    Lib("sassrw", "sass-isa/native/sassrw", "", "sassrw-native", "SASSRW_NATIVE", "SASSRW_NATIVE_LIB",
        "sass-isa/tools/stall/sassrw_native.py", lambda: _stall_walk("libsassrw")),
    Lib("viewerstore", "sass-isa/native/viewerstore", "", "viewerstore-native", "VIEWER_NATIVE_STORE",
        "VIEWER_NATIVE_STORE_LIB", "sass-isa/tools/viewerstore.py", _viewerstore),
    # timing's law resolver. Its loader is resolve.py, which loads the _timing_native.py beside it by its
    # file path, and that file loads the library. The default runs Python where the library does not load
    Lib("timing", "sass-isa/native/timing", "", "timing-native", "TIMING_NATIVE", "TIMING_NATIVE_LIB",
        "sass-isa/timing/resolve.py", _timing),
    # the Rust scheduler's, a cargo workspace whose FFI crate is the library. The scheduler loads it while
    # SASS_SCHED_RS is on, so every checkout, release, image and bundle holds it. Its Cargo.lock names 69
    # crates.io crates, which Cargo fetches on the first build.
    Lib("sass_sched_rs", "sass-isa/sched_rs", "sass-sched-ffi", "sched-rs-native", "SASS_SCHED_RS",
        "SASS_SCHED_RS_NATIVE_LIB", "sass-isa/tools/stall/sched_rs_bridge.py", _sched_rs),
)
#: the ones the ISA viewer (sass-isa/viewer/serve.py, on /usr/bin/python3) loads, which a release checks with the
#: viewer's interpreter, and the rest with KernelScope's. KernelScope loads cfgwalk, stallwalk and sassrw too,
#: through the scheduler (SASS_ISA_STALL), with the same loaders. The viewer never calls rsi_core.identity's
#: walk_tree or batch_stat_digests, so never libidwalk, and it parses no listing or line table, so never
#: libcudaparsers_ffi (sass-isa/tools' build_ptx_correlation_from_cubins.py and corpus_disasm.py load it, but as
#: offline producers of the viewer's data, not in the serve). libtiming is checked with KernelScope's interpreter,
#: because its scheduler calls the timing law on every pass, and its stamp hashes the parse of resolve.py, which
#: another interpreter's parser may give otherwise. The viewer's timing law page loads it too, and where that stamp
#: does not match there, the page answers the same in Python.
VIEWER_LIBS = ("libcfgwalk", "libstallwalk", "libregflow", "libsassrw", "libviewerstore")


def check(lib_dir: "str | Path | None" = None, only: "set | None" = None) -> list:
    """[(lib, path, None or why it did not load)] for LIBS (``only``: those names instead), each loaded as a
    consumer with the default settings loads it: every switch and path variable is removed from the environment
    first, and with ``lib_dir`` every path variable is then set to DIR/<file>, all before the first load, because
    one loader (native_smoke's) loads three libraries."""
    for lib in LIBS:
        os.environ.pop(lib.switch, None)
        os.environ.pop(lib.lib_env, None)
    for rel in reversed(PATHS):     # this checkout's first, also ahead of another checkout already on the path
        p = str(ROOT / rel)
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    import rsi_core  # noqa: F401 -- from core/, before a loader puts sass-isa/tools ahead of it
    picked = [lib for lib in LIBS if not only or lib.name in only]
    if lib_dir:
        for lib in picked:
            # absolute: the shared loader hands ctypes str(Path(...)), and "./x.so" would become the bare name
            # "x.so", which dlopen looks up on the library path instead of in this folder
            os.environ[lib.lib_env] = os.path.join(os.path.abspath(lib_dir), lib.file)
    out = []
    for lib in picked:
        try:
            why = lib.load()
        except Exception as e:  # noqa: BLE001 -- a loader that raises is one that refused
            why = f"{type(e).__name__}: {e}"
        # a loader imported earlier from another checkout (one nested in this one too) would check that checkout's
        # library, not this one's
        where = getattr(sys.modules.get(lib.loader_module), "__file__", None)
        if why is None and (where is None or Path(where).resolve() != (ROOT / lib.loader).resolve()):
            why = f"its loader {lib.loader_module} is {where or 'not imported'}, not {ROOT / lib.loader}"
        out.append((lib, Path(_named(lib.lib_env) or lib.path()), why))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib-dir", help="check DIR/<file> rather than each crate's target/release")
    ap.add_argument("--only", default="", help="comma-separated library names, such as libidwalk")
    ap.add_argument("--list", action="store_true",
                    help="check nothing; print each library's folder, stem, cargo package (- for none) and the serve "
                         "whose interpreter a release checks it with (viewer or kscope), as the release and the side "
                         "deploy read this tree's own list")
    a = ap.parse_args(argv)
    if a.list:
        for lib in LIBS:
            print(lib.folder, lib.stem, lib.package or "-", "viewer" if lib.name in VIEWER_LIBS else "kscope")
        return 0
    only = {n for n in a.only.split(",") if n}
    unknown = only - {lib.name for lib in LIBS}
    if unknown:
        print(f"native libs: no library named {', '.join(sorted(unknown))}; the names are "
              f"{', '.join(lib.name for lib in LIBS)}")
        return 2
    results = check(a.lib_dir, only)
    for lib, path, why in results:
        if why is None:
            print(f"{lib.name}: loads with its stamp ({path})")
        else:
            print(f"{lib.name}: DOES NOT LOAD ({path}): {why}; build it with `make {lib.target}`, and if its "
                  "stamp still does not match, the port is stale and its crate needs the fix")
    bad = [lib.name for lib, _path, why in results if why is not None]
    if bad:
        print(f"native libs: FAIL: {', '.join(bad)} did not load (above)")
        return 1
    print(f"native libs: ok: {len(results)} of {len(results)} load with their stamps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
