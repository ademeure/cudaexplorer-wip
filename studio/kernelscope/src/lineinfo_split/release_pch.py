"""The release's own header precompile set: ``python -m lineinfo_split.release_pch <dir> --arch sm_120a``.

A new person's starting install parsed each of its kernels through a toolkit PCH of its own, built in
that kernel's directory, about 10.5 MiB each. The install is a child of the person's serve, started
anew, so it has none of the PCHs its warm template holds in memory (clang_setup.warm_public_pch), its
compat stubs land in its own temp directory (another path, so another key), and the install's shared
cache is not a person's to write.

So the release builds, for each arch it serves, the public PCH of a split parse into a directory of its
own, with the compat files its arguments name, at fixed paths there (clang_setup.build_release_pch). A
serve names that directory in LINEINFO_SPLIT_RELEASE_PCH, and a process whose view of the filesystem
keeps it read-only composes the same arguments and finds the PCH by its key (clang_setup._release_set).

The keys name the directory, so this runs where the set stays, once the release's toolkit and venv are
in place, with the environment its serve will have. It prints one line per arch. An arch it cannot
build is left out, and the exit status is 1, but the release goes on: without the set every process
keeps its own PCHs, as before it existed.

``--check`` builds nothing and writes nothing (the code-identity digest memo, its one possible write, is
turned off; a caller runs it with -B or PYTHONDONTWRITEBYTECODE): it prints one line saying, for each
arch, whether the set holds the entry a reader with this environment would use, by the readers' own
test (clang_setup.check_release_pch), and whether people's serves will read it. That they read it only
inside a view of their own, which keeps the set read-only, is the one part of the readers' test the
check leaves to the front, which probes for a view at its start (a probe writes), so the caller says it
with ``--view``: ``on``, or why it is off.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from . import clang_setup
from .tutorial_bundle import arch_number


def build(d: str, arches: list) -> int:
    built = 0
    for arch in arches:
        t0 = time.monotonic()
        number = arch_number(arch)
        try:
            path = clang_setup.build_release_pch(d, number * 10) if number else None
            why = "no public PCH serves it here"
        except Exception as exc:  # noqa: BLE001 - this arch is left out, and the release goes on
            path, why = None, f"{type(exc).__name__}: {exc}"
        took = time.monotonic() - t0
        if path is None:
            print(f"release pch: {arch}: none ({why[:300]}), {took:.1f} s", flush=True)
            continue
        built += 1
        print(f"release pch: {arch}: {os.path.getsize(path) / 2**20:.1f} MiB in {took:.1f} s "
              f"({os.path.basename(path)})", flush=True)
    return 0 if built == len(arches) else 1


def check_line(d: str, arches: list, view: "str | None") -> str:
    """The release check's one line about the set ``d`` (clang_setup.check_release_pch for each arch),
    with ``view``: "on" where people's serves get a view of their own, else why not, or None when
    nobody has looked. A person's serve uses the set only inside its view."""
    by = {}
    for arch in arches:
        number = arch_number(arch)
        try:
            state = clang_setup.check_release_pch(d, number * 10) if number else "not an arch"
        except Exception as exc:  # noqa: BLE001 - the check says it could not tell, and nothing more
            state = f"unknown ({type(exc).__name__})"
        by.setdefault(state, []).append(arch)
    entries = "; ".join(f"{state}: {' '.join(names)}" for state, names in by.items()) or "no arch named"
    matched = by.get("match", [])
    if view is None:
        return (f"release pch: entries: {entries}; whether people's serves read them is known once the "
                "front has probed for a namespace view at its start")
    if view != "on":
        return (f"release pch: people's serves fall back to private headers (no namespace view: {view}); "
                f"entries: {entries}")
    if len(matched) == len(arches) and arches:
        return f"release pch: people's serves use the set for every arch ({' '.join(matched)})"
    return (f"release pch: people's serves use the set for {' '.join(matched) or 'no arch'} and fall back "
            f"to private headers for the rest; entries: {entries}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir", help="the set's directory, at the release's final path")
    ap.add_argument("--arch", action="append", required=True, help="an arch the release serves (sm_120a); repeat")
    ap.add_argument("--check", action="store_true", help="build nothing: say whether the set serves each arch here")
    ap.add_argument("--view", help="with --check: 'on' where people's serves get a view, else why they do not")
    a = ap.parse_args(argv)
    if a.check:
        os.environ["RSI_IDENTITY_DIR"] = "off"     # no digest memo: the check writes nothing
        print(check_line(a.dir, a.arch, a.view), flush=True)
        return 0
    return build(a.dir, a.arch)


if __name__ == "__main__":
    sys.exit(main())
