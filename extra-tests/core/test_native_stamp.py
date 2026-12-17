"""local.py's native stamp after a developer's own library build (scripts/build_runtime.py local_build).

`make timing-native` (any cargo build in the crate's own target dir) writes a library into its crate's
target/release and leaves .local/native.json behind. The test runner's `cargo test --release` does not: in one run it
left target/release/libtiming.so and libsass_sched_rs.so as they were, and replaced only cargo's own copies in deps/. The next start must take a library that its loader proves built from the
sources on disk, refresh the stamp and build nothing, and must still build when a difference is anything else.

The fake tree has one library crate (lib/a, whose "library" file begins with the digest of its src/, as a loader's stamp
would) and one binary. Its proof stands in for scripts/native_libs.py: the file must hold the digest of the
sources on disk.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ("build_runtime.py", "native_libs.py", "build_assembler.sh", "regen_build_static.sh")
LIB = "lib/a/target/release/liba.so"
LIBRARIES = [("lib/a", "liba.so", "")]


def _serve(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("native_stamp_serve", ROOT / "scripts" / "serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _digest(crate: Path) -> str:
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted((crate / "src").rglob("*.rs")))).hexdigest()


@pytest.fixture
def tree(tmp_path, monkeypatch):
    serve = _serve(monkeypatch)
    build = serve.build
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "TOOLS", tmp_path / "tools")
    for name in SCRIPTS:
        (tmp_path / "scripts").mkdir(exist_ok=True)
        (tmp_path / "scripts" / name).write_text(name)
    crate = tmp_path / "lib/a"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text("[package]\nname = 'a'\n")
    (crate / "Cargo.lock").write_text("lock 1\n")
    (crate / "src/lib.rs").write_text("pub fn a() {}\n")
    (tmp_path / "bin/Cargo.toml").parent.mkdir()
    (tmp_path / "bin/Cargo.toml").write_text("[package]\nname = 'bin'\n")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/sass").write_text("assembler")
    proved = []

    def loads(outputs, sources):
        """serve.prove_libraries with the fake loader in place of native_libs.py."""
        need = serve.library_changes(LIBRARIES, outputs, sources)
        proved.append(need)
        return need is not None and (not need or (tmp_path / LIB).read_text().startswith(_digest(crate)))

    def library(extra=""):
        out = tmp_path / LIB
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(_digest(crate) + extra)

    def start():
        """True when the start builds: local_build's own answer, and a build that writes the library."""
        outputs = [tmp_path / "tools/sass", tmp_path / LIB]
        with build.local_build("native", {"lib/a", "bin"}, SCRIPTS, outputs, None, prove=loads) as required:
            if required:
                library()
        return required

    library()
    assert start()                     # the first start builds and writes the stamp
    assert not start()                 # and the next builds nothing
    proved.clear()
    return tmp_path, crate, library, start, proved


def test_a_make_target_after_an_edit_needs_no_native_build(tree):
    root, crate, library, start, proved = tree
    (crate / "src/lib.rs").write_text("pub fn a() { let _ = 1; }\n")
    library()                          # make a-native: cargo rebuilt the library from the edited sources
    assert not start() and proved == [{"liba.so"}]
    stamp = json.loads((root / ".local/native.json").read_text())
    assert stamp["outputs"][LIB] == hashlib.sha256((root / LIB).read_bytes()).hexdigest()
    proved.clear()
    assert not start() and proved == []      # the refreshed stamp answers alone


def test_a_crates_own_cargo_build_of_unchanged_sources_needs_no_native_build(tree):
    root, crate, library, start, proved = tree
    library(extra="\nbuilt in the crate's own target dir")   # other bytes, the same sources (make, cargo build)
    assert not start() and proved == [{"liba.so"}]


def test_a_library_older_than_its_sources_is_rebuilt(tree):
    root, crate, library, start, proved = tree
    (crate / "src/lib.rs").write_text("pub fn a() { let _ = 2; }\n")   # edited, never rebuilt
    assert start() and proved == [{"liba.so"}]


@pytest.mark.parametrize("path", ["lib/a/Cargo.lock", "bin/Cargo.toml", "scripts/build_runtime.py"])
def test_a_change_no_loader_proves_is_rebuilt(tree, path):
    root, crate, library, start, proved = tree
    (root / path).write_text("changed\n")
    library(extra="\nrebuilt")
    assert start() and proved == [None]


def test_a_changed_binary_is_rebuilt(tree):
    root, crate, library, start, proved = tree
    (root / "tools/sass").write_text("another assembler")
    assert start() and proved == [None]


def test_a_stamp_without_its_files_still_takes_a_rebuilt_library_of_unchanged_sources(tree):
    root, crate, library, start, proved = tree
    stamp = root / ".local/native.json"
    old = json.loads(stamp.read_text())
    del old["files"]                   # a stamp written before the files were kept
    stamp.write_text(json.dumps(old))
    library(extra="\nrebuilt")
    assert not start() and proved == [{"liba.so"}]
    assert "files" in json.loads(stamp.read_text())      # and the refreshed stamp keeps them


def test_a_stamp_without_its_files_gains_them_at_the_next_start(tree):
    root, crate, library, start, proved = tree
    stamp = root / ".local/native.json"
    old = json.loads(stamp.read_text())
    del old["files"]
    stamp.write_text(json.dumps(old))
    assert not start() and proved == []
    assert "files" in json.loads(stamp.read_text())


def test_which_changes_are_a_librarys_own(monkeypatch):
    serve = _serve(monkeypatch)
    # as native() reads `native_libs.py --list`, which prints "-" for a crate that is no workspace
    libs = [("sass-isa/native/timing", "libtiming.so", "-"), ("cudaparsers/ffi", "libcudaparsers_ffi.so", "-"),
            ("sass-isa/sched_rs", "libsass_sched_rs.so", "sass-sched-ffi")]
    own = serve.library_changes
    assert own(libs, {"sass-isa/native/timing/target/release/libtiming.so"}, set()) == {"libtiming.so"}
    assert own(libs, set(), {"sass-isa/native/timing/src/a/b.rs"}) == {"libtiming.so"}
    assert own(libs, set(), {"cudaparsers/ffi/src/lib.rs"}) == {"libcudaparsers_ffi.so"}
    assert own(libs, set(), {"sass-isa/sched_rs/crates/sass-ir/src/lib.rs"}) == {"libsass_sched_rs.so"}
    assert own(libs, set(), {"cudaparsers/fuzz/corpus/0a1b", "sass-isa/regen-rs/fuzz/Cargo.lock"}) == set()
    for path in ("cudaparsers/src/lib.rs",                      # cuda-edit's and the ffi's dependency
                 "sass-isa/native/timing/build.rs", "sass-isa/native/timing/REF_SHA",
                 "sass-isa/native/timing/src/table.json", "sass-isa/sched_rs/crates/sass-ir/Cargo.toml"):
        assert own(libs, set(), {path}) is None, path
    assert own(libs, {"studio/kernelbox/build/modal-bins/sass"}, set()) is None
