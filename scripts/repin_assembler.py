# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Build a fork's Linux assembler and compare it with the pinned binary before changing any pins."""
from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tarfile
import tempfile

from rsi_core import distribution
from rsi_core.io import atomic_write_bytes
from rsi_core.sass_text import squash_ws

if __package__:
    from . import build_runtime as build
else:
    import build_runtime as build


ROOT = build.ROOT
ENGINE = "sass-isa/regen-rs"
PIN_FILES = ("DISTRIBUTION.json", "sass-isa/tools/ruler.py", "studio/kernelbox/python/kernelbox/modal_bins.py")
RECIPE = ("build_assembler.sh", "regen_build_static.sh", "build_runtime.py")
# deploy.py compares the Git ids of the same inputs with the recorded digest before it packs anything.
# The Rust and Zig versions in build_runtime.py change the binary too, so repin after changing them.
ASSEMBLER_INPUTS = (ENGINE, "scripts/build_assembler.sh", "scripts/regen_build_static.sh")
# Where each pin file keeps the assembler digest, as the path of keys into one top-level assignment.
REGISTRY = {"sass-isa/tools/ruler.py": ("GENERATIONS", "source", "sass"),
            "studio/kernelbox/python/kernelbox/modal_bins.py": ("PIN", "sass", "sha256")}
SOURCE_KEY = "assembler_source_sha256"


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def inputs():
    pins = {ROOT / name: (ROOT / name).read_bytes() for name in PIN_FILES}
    manifest = json.loads(pins[ROOT / PIN_FILES[0]])
    old = manifest["assembler_sha256"]
    require(re.fullmatch("[0-9a-f]{64}", old) and all(data.count(old.encode()) == 1 for data in pins.values()),
            "The three assembler pins disagree. Check git diff before proceeding.")
    directory = ROOT / "sass-isa/schemas"
    index = json.loads((directory / "MANIFEST.json").read_bytes())["arches"]
    require(index and sorted(index) == sorted(manifest["architectures"]) and manifest["cuda_only"]
            and all(distribution.cuda_only(a) for a in manifest["cuda_only"])
            and not any(distribution.cuda_only(a) for a in index),
            "The architecture lists disagree. Restore the matching release files.")
    for arch, expected in index.items():
        path = directory / arch / "MANIFEST.json"
        require(build.sha(path) == expected, f"Manifest mismatch for {arch}.")
        table = json.loads(path.read_bytes())
        require(table["arch"] == arch and {"schema.json", "witnesses.json"} <= table["files"].keys(),
                f"Incomplete schema for {arch}.")
        for name, entry in table["files"].items():
            require(build.sha(path.with_name(name)) == entry["sha256"], f"Changed table on {arch} in {name}.")
    return pins, manifest, index, build.source_key([ENGINE], RECIPE)


def source_digest():
    """The digest deploy.py computes once the staged assembler inputs are committed.

    The build reads the files on disk, so they must match the index: no unstaged or untracked changes.
    """
    def git(*args, env=None, data=None):
        return subprocess.run(["git", *args], cwd=ROOT, env=env, input=data, check=True, capture_output=True).stdout

    # Without --no-renames a staged rename takes two fields, and the second is a bare path.
    status = git("status", "--porcelain", "-z", "--no-renames", "--untracked-files=all", "--",
                 *ASSEMBLER_INPUTS).split(b"\0")
    require(not [row for row in status if row[1:2] not in (b"", b" ")],
            "Stage your assembler changes with git add -A sass-isa/regen-rs scripts first, "
            "so that the check builds what you will commit.")
    staged = git("ls-files", "-s", "-z", "--", *ASSEMBLER_INPUTS)
    with tempfile.TemporaryDirectory(prefix="assembler-index-") as tmp:
        # Start from HEAD so that a conflict elsewhere in the index does not matter.
        env = dict(os.environ, GIT_INDEX_FILE=os.path.join(tmp, "index"))
        git("read-tree", "HEAD", env=env)
        git("rm", "-r", "-q", "--cached", "--ignore-unmatch", "--", *ASSEMBLER_INPUTS, env=env)
        git("update-index", "-z", "--index-info", env=env, data=staged)
        tree = git("write-tree", env=env).decode().strip()
        return hashlib.sha256(git("ls-tree", "--full-tree", tree, "--", *ASSEMBLER_INPUTS, env=env)).hexdigest()


def compare(schema, reference, candidate):
    """Compare all public example words and reassemble every distinct decoded spelling."""
    arch = schema.parent.name
    rows = json.loads(schema.with_name("witnesses.json").read_bytes())["vks"]
    examples = schema.with_name("samples.json")
    samples = json.loads(examples.read_bytes()) if examples.exists() else {}
    require(samples.keys() - {"_meta"} <= rows.keys(), f"Unknown example variant for {arch}.")
    expected = {}
    for variant, row in rows.items():
        default = row["default"]
        words = [int(word, 16) for word in row["generated"]]
        texts = {int(ex["ic_hex"], 16): squash_ws(ex["disasm"])
                 for ex in samples.get(variant, {}).get("examples", [])}
        word = int(default["ic_hex"], 16)
        text = squash_ws(default["schema_sass"])
        require(texts.setdefault(word, text) == text and texts.keys() <= set(words),
                f"Example mismatch for {arch} {variant}.")
        for w in words:
            require(w not in expected, f"Repeated word for {arch} {variant}.")
            expected[w] = variant, texts.get(w)
    require(expected, f"No instruction examples for {arch}.")

    def both(task, args, data=b""):
        def run(binary):
            p = subprocess.run([binary, task, schema, *args], input=data, capture_output=True,
                               env=dict(os.environ, RAYON_NUM_THREADS="2"), timeout=600)
            require(p.returncode in (0, 1) and p.stdout, f"{binary} failed on {arch} {task}.")
            return p.returncode, p.stdout

        baseline, fresh = run(reference), run(candidate)
        if baseline != fresh:
            before, after = baseline[1].splitlines(), fresh[1].splitlines()
            first = next((i for i, pair in enumerate(zip(before, after)) if pair[0] != pair[1]),
                         min(len(before), len(after)))
            hint = (f"Output line {first + 1}: {before[first:first + 1]!r} vs {after[first:first + 1]!r}"
                    if before != after else f"Exit status {baseline[0]} vs {fresh[0]}")
            raise SystemExit(f"Different {task} results for {arch}. {hint}. No pin changed.")
        return fresh[1].decode().splitlines()

    output = both("decode", [], "".join(f"{w:032x}\n" for w in expected).encode())
    spellings = {}
    for line in output:
        w, key, text = line.split("\t", 2)
        variant, display = expected.pop(int(w, 16), (None, None))
        require(key == variant and text and (display is None or squash_ws(text) == display),
                f"Unexpected decode on {arch} for {w}.")
        spellings[text] = None
    require(not expected, f"Incomplete decode on {arch}.")
    assembly = both("assemble", list(spellings))
    passed = sum(bool(re.match(r"^[0-9a-f]{32}  ", line)) for line in assembly)
    refused = sum(line.startswith("FAIL:") for line in assembly)
    require(passed and passed + refused == len(spellings), f"Incomplete assembly on {arch}.")
    print(f"{arch} matched {len(output)} decodes and {passed} assemblies. "
          f"Both refused {refused} spelling{'s' if refused != 1 else ''}.", flush=True)


def check_held_out(directory, binary, targets):
    schema = directory / "unsupported.json"
    for arch in targets:
        sm = int(arch.removeprefix("sm_").removesuffix("a"))
        for target in ({"arch": arch}, {"arch": f"sm_{sm}"}, {"arch": sm},
                       {"_meta": {"arch": f"compute_{sm}f"}}):
            schema.write_text(json.dumps(target))
            for task, text in (("assemble", "NOP"), ("decode", "00000000000000000000000000000000")):
                p = subprocess.run([binary, task, schema, text], capture_output=True, timeout=10)
                require(p.returncode and b"supports CUDA compilation" in p.stderr,
                        f"Missing {task} refusal for {target}.")


def compile_binary(tmp, root):
    """Build root's assembler source with root's build scripts."""
    build.command(root / "scripts/build_assembler.sh", root / "scripts/regen_build_static.sh",
                  root / ENGINE, tmp / "sass", tmp / "build", tmp / "stripped")
    return tmp / "stripped"


def previous(tmp, expected):
    installed = build.TOOLS / "sass"
    if installed.is_file() and build.sha(installed) == expected:
        return installed
    tmp.mkdir()
    print("Rebuilding the previous assembler from Git history.", flush=True)
    # The commit that set the current pin, with the sources and build scripts it was built from.
    rev = subprocess.check_output(["git", "log", "-1", "--format=%H", f"-S{expected}", "--", PIN_FILES[0]],
                                  cwd=ROOT, text=True).strip()
    require(rev, "The pin has no Git history. Supply --reference PATH to the previous pinned executable.")
    archive = tmp / "source.tar"
    with archive.open("wb") as out:
        subprocess.run(["git", "archive", rev, "--", *ASSEMBLER_INPUTS], stdout=out, cwd=ROOT, check=True)
    with tarfile.open(archive) as tree:
        tree.extractall(tmp, filter="data")
    return compile_binary(tmp, tmp)


def new_pins(pins, old, new, recorded, source):
    """The pin files that change when both digests are replaced, with their new bytes.

    inputs() and main() check that each old digest occurs once in each file that holds it.
    """
    updated = {}
    for path, data in pins.items():
        changed = data.replace(old.encode(), new.encode()).replace(recorded.encode(), source.encode())
        if changed != data:
            updated[path] = changed
    info = json.loads(updated.get(ROOT / PIN_FILES[0], pins[ROOT / PIN_FILES[0]]))
    require(info["assembler_sha256"] == new and info[SOURCE_KEY] == source, "Check the pins in DISTRIBUTION.json.")
    for name, (variable, *keys) in REGISTRY.items():
        tree = ast.parse(updated.get(ROOT / name, pins[ROOT / name]))
        values = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                  and [getattr(target, "id", None) for target in node.targets] == [variable]]
        for key in keys:
            values = [value[key] for value in values]
        require(values == [new], f"Check the assembler digest in {variable} in {name}.")
    return updated


def write_pins(pins, updated):
    """Keep concurrent edits and restore this run's writes if any replacement fails."""
    attempted = []
    try:
        for path, changed in updated.items():
            def unchanged(path=path):
                require(path.read_bytes() == pins[path], f"{path.name} changed during the check. Retry.")

            unchanged()
            attempted.append(path)
            atomic_write_bytes(path, changed, keep_mode=0o644, before_replace=unchanged)
    except BaseException:
        # An interrupt can land between a write and the next line, so check each file this run tried.
        for path in attempted:
            def ours(path=path):
                require(path.read_bytes() == updated[path], f"{path.name} changed again. Check it with git diff.")

            try:
                if path.read_bytes() == updated[path]:
                    atomic_write_bytes(path, pins[path], keep_mode=0o644, before_replace=ours)
            except (OSError, SystemExit) as exc:
                print(f"Could not restore {path}: {exc}. Restore it with git checkout.")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="previously pinned static sass binary")
    parser.add_argument("--check", action="store_true", help="report only, and leave the pins unchanged")
    args = parser.parse_args()
    require((platform.system(), platform.machine()) == ("Linux", "x86_64"),
            "The installer builds its assembler on Linux x86-64. See docs/development.md.")
    (ROOT / ".local").mkdir(mode=0o700, exist_ok=True)
    lock = (ROOT / ".local/repin.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another repin is running in this checkout.") from None
    original = inputs()
    pins, manifest, arches, _ = original
    old = manifest["assembler_sha256"]
    recorded = manifest.get(SOURCE_KEY, "")
    require(re.fullmatch("[0-9a-f]{64}", recorded) and pins[ROOT / PIN_FILES[0]].count(recorded.encode()) == 1,
            f"Check {SOURCE_KEY} in DISTRIBUTION.json.")
    source = source_digest()
    if args.reference:
        require(args.reference.is_file() and build.sha(args.reference) == old,
                f"Use --reference PATH to the previously pinned Linux assembler with SHA-256 {old}.")
    with tempfile.TemporaryDirectory(prefix="assembler-") as tmp:
        tmp = Path(tmp)
        build.toolchain(tmp, build.command)
        os.environ.setdefault("CARGO_BUILD_JOBS", "4")
        reference = args.reference.resolve() if args.reference else previous(tmp / "before", old)
        require(reference.is_file() and build.sha(reference) == old,
                f"Use --reference PATH to the previously pinned Linux assembler with SHA-256 {old}.")
        print("Building the current checkout.", flush=True)
        candidate = compile_binary(tmp / "after", ROOT)
        new = build.sha(candidate)
        for arch in sorted(arches):
            compare(ROOT / "sass-isa/schemas" / arch / "schema.json", reference, candidate)
        check_held_out(tmp, candidate, manifest["cuda_only"])
        require(inputs() == original and source_digest() == source and build.sha(reference) == old
                and build.sha(candidate) == new, "Inputs changed during verification. Retry.")
        print(f"Checked the new Linux assembler with SHA-256 {new}.")
        print("The binary is unchanged." if old == new else f"The binary changed from SHA-256 {old}.")
        updated = new_pins(pins, old, new, recorded, source)
        if not updated:
            print("The pins are up to date.")
        elif args.check:
            print("Run again without --check to update the pins.")
        else:
            write_pins(pins, updated)
            print("Updated the pins. Review git diff and commit them with your source change.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Assembler check failed. {exc}") from None
