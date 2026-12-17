# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Write licenses/rust-crates.txt: the notices of every third-party Rust crate in a shipped binary.

Run it with the Rust toolchain on PATH after a Cargo.lock changes. `--check` only compares the crate
list with the lock files, which needs no toolchain.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "licenses/rust-crates.txt"
TARGETS = ("x86_64-unknown-linux-gnu", "x86_64-unknown-linux-musl")      # the libraries, the assembler
NAMES = re.compile(r"(licen[cs]e|copying|copyright|notice|unlicense)", re.I)
HEADER = """Third-party Rust crates in CUDA Explorer's native tools and libraries
=====================================================================

The assembler, the cubin editor and the scheduler libraries are Rust programs. They are linked with
the crates below and with Rust's standard library, which is under MIT or Apache-2.0
(https://github.com/rust-lang/rust). The static assembler also holds musl libc, which is under MIT
(https://musl.libc.org). scripts/rust_notices.py writes this file.
"""


def workspaces():
    names = subprocess.run(["git", "ls-files", "*Cargo.lock"], cwd=ROOT, check=True, capture_output=True, text=True)
    return [ROOT / Path(name).parent for name in names.stdout.split()]


def locked():
    """(name, version) of every crate the lock files take from a registry."""
    return {(p["name"], p["version"]) for w in workspaces()
            for p in tomllib.loads((w / "Cargo.lock").read_text())["package"] if "source" in p}


def crates():
    """Every crate that a Linux build links, including the ones vendored in this repository."""
    found = {}
    for workspace in workspaces():
        for target in TARGETS:
            out = subprocess.run(["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", target],
                                 cwd=workspace, check=True, capture_output=True).stdout
            for p in json.loads(out)["packages"]:
                if p["source"] or "/vendor/" in p["manifest_path"]:
                    found[p["name"], p["version"]] = p
    return found


def main():
    if "--check" in sys.argv:
        listed = set(re.findall(r"^\* (\S+) (\S+) ", OUT.read_text(), re.M))
        if unknown := sorted(listed - locked() - {c for c in listed if c[0] == "serde_json"}):
            raise SystemExit(f"{OUT.name} lists crates that no lock file has: {unknown[:5]}. Run it again.")
        if not {"mimalloc", "serde"} <= {name for name, _ in listed}:
            raise SystemExit(f"{OUT.name} is incomplete. Run it again.")
        return
    texts, lines = {}, []
    for (name, version), p in sorted(crates().items()):
        # Some crates compile C code that has a licence of its own further down.
        files = [f for f in sorted(Path(p["manifest_path"]).parent.rglob("*")) if f.is_file() and NAMES.match(f.name)
                 and f.suffix not in (".rs", ".c", ".h", ".py", ".sh", ".html") and not {"tests", "target"} & set(f.parts)]
        lines.append(f"* {name} {version} ({p['license'] or 'see its licence file'}) {p['repository'] or ''}".rstrip())
        if not files:
            lines.append(f"  by {', '.join(p['authors']) or 'its authors'}, without a licence file of its own")
        for f in files:
            text = "\n".join(line.rstrip() for line in f.read_text(errors="replace").strip().splitlines())
            texts.setdefault(text, []).append(f"{name} {version}")
    body = [HEADER, *lines]
    for text, users in sorted(texts.items(), key=lambda item: item[1]):
        body += ["", "-" * 80, "Used by " + ", ".join(dict.fromkeys(users)), "-" * 80, "", text]
    OUT.write_text("\n".join(body) + "\n")
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(crates())} crates, {len(texts)} different texts.")


if __name__ == "__main__":
    main()
