"""What each Modal installation packs, read from the Git index without contacting Modal.

uv run deploy.py check packs the committed tree the same way. These tests run on a dirty checkout too.
"""
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path, folder):
    """Import a script by path. Its own imports resolve from FOLDER for the duration."""
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(folder))


deploy = load("cx_deploy", ROOT / "deploy.py", ROOT)
repin = load("cx_repin_assembler", ROOT / "scripts/repin_assembler.py", ROOT / "scripts")


@pytest.fixture(scope="module")
def tracked():
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    return {name: ("100644", "0" * 40) for name in names if name}


def packed(tracked, kernelbox_only):
    return set(deploy.deployment_files(tracked, kernelbox_only=kernelbox_only))


@pytest.mark.tree_scan
def test_every_named_native_input_and_helper_exists(tracked):
    for prefix in deploy.NATIVE:
        assert any(name.startswith(prefix) for name in tracked), prefix
    for name in deploy.RECORD_HELPERS:
        assert name in tracked, name


@pytest.mark.tree_scan
@pytest.mark.parametrize("kernelbox_only", [False, True])
def test_both_modes_carry_the_compiler_scheduler_and_tables(tracked, kernelbox_only):
    files = packed(tracked, kernelbox_only)
    for prefix in ("scheduler/", "sass-isa/schemas/", "sass-isa/regen-rs/", "cudaparsers/",
                   "studio/kernelbox/python/", "studio/kerneltools/python/", "core/rsi_core/"):
        assert any(name.startswith(prefix) for name in files), prefix
    assert {"DISTRIBUTION.json", "LICENSE", "THIRD_PARTY_NOTICES.md", *deploy.BOOTSTRAP} <= files


@pytest.mark.tree_scan
@pytest.mark.parametrize("kernelbox_only", [False, True])
def test_local_only_files_stay_on_the_computer(tracked, kernelbox_only):
    tree = {
        **tracked,
        "AGENTS.md": ("100644", "0" * 40),
        "agent-wiki/playbook/01-sol-architecture.md": ("100644", "0" * 40),
    }
    files = packed(tree, kernelbox_only)
    assert not [n for n in files if n.startswith(("docs/", "tests/", "extra-tests/", ".github/", "uarch-wiki/", "agent-wiki/",
                                               "measured/uarch-wiki-raw/"))]
    assert not {"deploy.py", "local.py", "cx.py", "README.md", "AGENTS.md"} & files


@pytest.mark.tree_scan
def test_only_everything_carries_the_browser_and_corpus(tracked):
    full, box = packed(tracked, False), packed(tracked, True)
    for name in ("studio/kernelscope/webui/app.js", "sass-isa/viewer/gallery/catalog.json.zst"):
        assert name in full and name not in box


def test_deploy_and_the_repin_digest_the_same_assembler_sources():
    assert deploy.ASSEMBLER_INPUTS == repin.ASSEMBLER_INPUTS
    if subprocess.check_output(["git", "status", "--porcelain", "--", *repin.ASSEMBLER_INPUTS], cwd=ROOT):
        pytest.skip("The assembler sources have uncommitted changes.")
    assert repin.source_digest() == deploy.assembler_source("HEAD")


def test_the_repin_digest_accepts_a_staged_rename_and_refuses_unstaged_edits(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    for name in ("sass-isa/regen-rs/src/old.rs", *repin.ASSEMBLER_INPUTS[1:]):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    git("add", "-A")
    git("commit", "-q", "-m", "start")
    monkeypatch.setattr(repin, "ROOT", tmp_path)
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    git("mv", "sass-isa/regen-rs/src/old.rs", "sass-isa/regen-rs/src/new.rs")
    predicted = repin.source_digest()
    git("commit", "-q", "-m", "rename")
    assert predicted == deploy.assembler_source("HEAD")
    (tmp_path / "sass-isa/regen-rs/src/new.rs").write_text("changed")
    with pytest.raises(SystemExit, match="Stage your assembler changes"):
        repin.source_digest()


def test_a_repin_rewrites_each_pin_once_and_nothing_when_up_to_date():
    pins, manifest, _, _ = repin.inputs()
    old, recorded = manifest["assembler_sha256"], manifest[repin.SOURCE_KEY]
    assert repin.new_pins(pins, old, old, recorded, recorded) == {}
    source_only = repin.new_pins(pins, old, old, recorded, "b" * 64)
    assert list(source_only) == [ROOT / "DISTRIBUTION.json"]
    updated = repin.new_pins(pins, old, "a" * 64, recorded, "b" * 64)
    assert sorted(updated) == sorted(pins)
    for path, data in updated.items():
        assert data.count(b"a" * 64) == 1 and old.encode() not in data, path
    # A registry that holds another digest while a comment holds the pin is refused.
    ruler = ROOT / "sass-isa/tools/ruler.py"
    stale = dict(pins)
    stale[ruler] = pins[ruler].replace(old.encode(), b"c" * 64) + f"# {old}\n".encode()
    with pytest.raises(SystemExit, match="GENERATIONS"):
        repin.new_pins(stale, old, "a" * 64, recorded, "b" * 64)
