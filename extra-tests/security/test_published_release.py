"""How an install recognises a published release, and what it does when the release cannot be used.

No Modal: deploy.py is imported with a stand-in for the modal package, and the restore of
NVIDIA's files runs against a tiny archive on disk."""
from argparse import Namespace
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import types
import zipfile

import pytest

from rsi_core.release_records import PUBLISHED_RECORDS, git_tree, tree_digest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "testing"))
from module_clock import Clock  # noqa: E402  (a fake clock for one module, not for every module)
KBOX, STUDIO = PUBLISHED_RECORDS


def load_deploy():
    """deploy.py with a stand-in modal package, which the code under test never calls."""
    saved = {name: sys.modules.get(name) for name in ("modal", "zstandard")}
    sys.modules["modal"] = types.SimpleNamespace(is_local=lambda: True)
    if saved["zstandard"] is None:
        sys.modules["zstandard"] = types.ModuleType("zstandard")
    try:
        spec = importlib.util.spec_from_file_location("deploy_under_test", ROOT / "deploy.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def load_file(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


deploy = load_deploy()
studio_prebuilt = load_file("studio_prebuilt_under_test", "studio/cloud/studio_prebuilt.py")
from kernelbox import _modal_prebuilt  # noqa: E402

nvidia_parts = load_file("nvidia_parts_under_test", "scripts/nvidia_parts.py")


def load_publish():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        return load_file("publish_images_under_test", "scripts/publish_images.py")
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def git(repo, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.com")
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
                          env=env).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """A small repository with two commits of history."""
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    (path / "a.py").write_text("print(1)\n")
    (path / "docs").mkdir()
    (path / "docs/b.md").write_text("b\n")
    git(path, "add", ".")
    git(path, "commit", "-qm", "one")
    (path / "run.sh").write_text("echo hi\n")
    git(path, "add", ".")
    git(path, "commit", "-qm", "two")
    return path


def commit_all(path, message="change"):
    git(path, "add", "-A")
    git(path, "commit", "-qm", message)


def add_records(path, records):
    for rel, data in zip(PUBLISHED_RECORDS, records):
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text(json.dumps(data))


# --- The tree digest ------------------------------------------------------------------------

def test_the_digest_ignores_history_and_the_records(repo, tmp_path):
    digest = tree_digest(git_tree(repo))
    # One squashed commit with the same files, as the public repository is created.
    squashed = tmp_path / "squashed"
    squashed.mkdir()
    git(squashed, "init", "-q", "-b", "main")
    git(repo, "archive", "HEAD", "-o", str(tmp_path / "tree.tar"))
    with tarfile.open(tmp_path / "tree.tar") as tar:
        tar.extractall(squashed, filter="tar")
    commit_all(squashed, "the only commit")
    assert git(squashed, "rev-parse", "HEAD") != git(repo, "rev-parse", "HEAD")
    assert tree_digest(git_tree(squashed)) == digest
    # A shallow clone.
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow))
    assert tree_digest(git_tree(shallow)) == digest
    # Copying both records into the tree, as a release does.
    add_records(repo, [{"commit": "0" * 40}, {"commit": "0" * 40}])
    commit_all(repo, "records")
    assert tree_digest(git_tree(repo)) == digest


def test_a_later_fix_to_a_guide_keeps_the_published_images(repo):
    digest = tree_digest(git_tree(repo))
    (repo / "docs/b.md").write_text("clearer\n")
    (repo / "README.md").write_text("new\n")
    (repo / "deploy.py").write_text("print('fixed')\n")
    commit_all(repo, "guides")
    assert tree_digest(git_tree(repo)) == digest


@pytest.mark.parametrize("change", ["edit", "mode", "rename", "add", "remove", "symlink"])
def test_any_other_change_changes_the_digest(repo, change):
    digest = tree_digest(git_tree(repo))
    if change == "edit":
        (repo / "a.py").write_text("print(2)\n")
    elif change == "mode":
        (repo / "run.sh").chmod(0o755)
    elif change == "rename":
        (repo / "a.py").rename(repo / "c.py")
    elif change == "add":
        (repo / "studio").mkdir()
        (repo / "studio/new.json").write_text("{}")
    elif change == "remove":
        (repo / "run.sh").unlink()
    else:
        (repo / "a.py").unlink()
        (repo / "a.py").symlink_to("run.sh")
    commit_all(repo)
    assert tree_digest(git_tree(repo)) != digest


def test_the_digest_covers_this_checkout_quickly():
    """The real repository: every tracked file, and a stable answer."""
    entries = git_tree(ROOT)
    assert len(entries) > 1000
    assert tree_digest(entries) == tree_digest(dict(reversed(list(entries.items()))))


# --- deploy.py's decision -------------------------------------------------------------------

def ask(**more):
    return Namespace(**{"source": False, "kernelbox_only": False, "cpu_only": False, "gpu": None, **more})


def decide(monkeypatch, items, records, args=None):
    """published_release for a HEAD with ``items`` whose records hold ``records`` (bytes or data)."""
    def show(_, spec):
        name = spec.split(":", 1)[1]
        data = records[PUBLISHED_RECORDS.index(name)]
        return data if isinstance(data, bytes) else json.dumps(data).encode()
    monkeypatch.setattr(deploy, "git", show)
    return deploy.published_release("f" * 40, items, args or ask())


ITEMS = {"a.py": ("100644", "1" * 40), "run.sh": ("100755", "2" * 40),
         KBOX: ("100644", "3" * 40), STUDIO: ("100644", "4" * 40)}
SOURCE = "c" * 40


def good():
    tree = tree_digest(ITEMS)
    return [{"commit": SOURCE, "tree_sha256": tree, "images": {"gpu": {}}},
            {"commit": SOURCE, "tree_sha256": tree, "image": "x@sha256:", "seed_arch": "sm_89"}]


def test_deploy_and_the_digest_leave_out_the_same_records():
    assert deploy.RELEASE_RECORDS == PUBLISHED_RECORDS


def test_a_matching_tree_installs_the_published_images(monkeypatch):
    release, why = decide(monkeypatch, ITEMS, good())
    assert why is None and release == {"commit": SOURCE, "tree_sha256": tree_digest(ITEMS)}


@pytest.mark.parametrize("case, reason", [
    ("source", "--source"),
    ("no records", "not a published release"),
    ("one record", "not a published release"),
    ("not json", "cannot be read"),
    ("a list", "cannot be read"),
    ("commits differ", "do not describe one release"),
    ("trees differ", "do not describe one release"),
    ("no tree", "do not describe one release"),
    ("short commit", "do not describe one release"),
    ("tree changed", "differ from the published release"),
])
def test_everything_else_builds_from_source(monkeypatch, case, reason):
    items, records, args = dict(ITEMS), good(), ask()
    if case == "source":
        args = ask(source=True)
    elif case == "no records":
        del items[KBOX], items[STUDIO]
    elif case == "one record":
        del items[STUDIO]
    elif case == "not json":
        records[0] = b"{"
    elif case == "a list":
        records[1] = [records[1]]
    elif case == "commits differ":
        records[1]["commit"] = "d" * 40
    elif case == "trees differ":
        records[1]["tree_sha256"] = "0" * 64
    elif case == "no tree":
        del records[0]["tree_sha256"], records[1]["tree_sha256"]
    elif case == "short commit":
        records[0]["commit"] = records[1]["commit"] = "c" * 12
    else:
        items["a.py"] = ("100644", "9" * 40)
    release, why = decide(monkeypatch, items, records, args)
    assert release is None and reason in why


def test_another_card_pulls_the_images_and_says_how_to_rebuild_the_examples(monkeypatch):
    cards = {"L4": "sm_89", "H100": "sm_90a"}
    assert deploy.seed_note(ask(gpu="L4"), cards, "sm_89") is None
    assert deploy.seed_note(ask(), cards, "sm_89") is None
    assert deploy.seed_note(ask(gpu="H100", kernelbox_only=True), cards, "sm_89") is None
    note = deploy.seed_note(ask(gpu="H100"), cards, "sm_89")
    assert "built for the L4" in note and "Build" in note and "H100" in note and "\n" not in note
    # The card's choice no longer decides between published images and a source build.
    assert decide(monkeypatch, ITEMS, good(), ask(gpu="H100"))[1] is None


def test_a_failed_published_install_names_the_source_build(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["deploy.py", "--gpu", "H100"])
    assert deploy.source_command() == "uv run deploy.py --gpu H100 --source"
    assert "uv run deploy.py --source" in nvidia_parts.RESTORE_ADVICE


# --- The checks inside the installer --------------------------------------------------------

def kbox_record(tree, commit=SOURCE):
    image = {"ref": "ghcr.io/example/cudaexplorer-gpu@sha256:" + "a" * 64, "manifest_sha256": "b" * 64,
             "checks": dict.fromkeys(_modal_prebuilt.CHECKS, 0), "bases": {"base": "x", "switches": {}},
             "toolkit": "13.5.0", "restore": True}
    return {"schema": _modal_prebuilt.SCHEMA, "commit": commit, "tree_sha256": tree, "secret": None,
            "pins": {"modal_bins": {}, "bundle_pins_sha256": "c" * 64},
            "images": {label: image | {"ref": image["ref"].replace("-gpu@", f"-{label}@")}
                       for label in _modal_prebuilt.LABELS + _modal_prebuilt.OPTIONAL_LABELS}}


def studio_record(tree, commit=SOURCE):
    return {"format": studio_prebuilt.FORMAT, "commit": commit, "tree_sha256": tree,
            "image": "ghcr.io/example/cudaexplorer-studio@sha256:" + "a" * 64, "manifest_sha256": "b" * 64,
            "checks": dict.fromkeys(studio_prebuilt.CHECKS, 0), "package": "full", "secret": None,
            "restore": True}


@pytest.mark.parametrize("bad", [None, "", "0" * 63, "G" * 64, 7])
def test_records_without_a_tree_digest_are_refused(bad):
    with pytest.raises(_modal_prebuilt.PrebuiltError, match="tree_sha256"):
        _modal_prebuilt.parse_record(kbox_record(bad))
    with pytest.raises(studio_prebuilt.PrebuiltError, match="tree_sha256"):
        studio_prebuilt.parse_record(studio_record(bad))
    assert _modal_prebuilt.parse_record(kbox_record("e" * 64))["tree_sha256"] == "e" * 64
    assert studio_prebuilt.parse_record(studio_record("e" * 64))["tree_sha256"] == "e" * 64


def test_a_record_must_say_that_its_images_are_restored_and_name_every_one():
    """An unrestored image has no CUDA, and run_harness needs the gpu-full image."""
    kbox, studio = kbox_record("e" * 64), studio_record("e" * 64)
    del kbox["images"]["mcp"]["restore"], studio["restore"]
    with pytest.raises(_modal_prebuilt.PrebuiltError, match="mcp.restore"):
        _modal_prebuilt.parse_record(kbox)
    with pytest.raises(studio_prebuilt.PrebuiltError, match="restore"):
        studio_prebuilt.parse_record(studio)
    kbox = kbox_record("e" * 64)
    del kbox["images"]["gpu-full"]
    with pytest.raises(_modal_prebuilt.PrebuiltError, match="gpu-full is missing"):
        _modal_prebuilt.parse_record(kbox)


def test_a_published_image_keeps_the_baked_tables_and_drops_installer_caches(tmp_path):
    for name in ("root/.cache/uv/wheel", "root/.cache/pip/wheel", "root/.cache/cudaexplorer/sassrw/table"):
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).write_text("x")
    kept = {entry if isinstance(entry, str) else entry[0]
            for entry in nvidia_parts.walk(str(tmp_path), set(nvidia_parts.CACHES))}
    assert any(p.endswith("cudaexplorer/sassrw/table") for p in kept)
    assert not any("/uv" in p or "/pip" in p for p in kept)


@pytest.mark.parametrize("parse, problems, rel, make", [
    (_modal_prebuilt.parse_record, _modal_prebuilt.tree_problems, KBOX, kbox_record),
    (studio_prebuilt.parse_record, studio_prebuilt.tree_problems, STUDIO, studio_record),
])
def test_a_checkout_is_the_release_by_its_files(repo, parse, problems, rel, make):
    tree = tree_digest(git_tree(repo))
    record = make(tree, commit="d" * 40)            # a commit this clone has never seen
    add_records(repo, [kbox_record(tree), studio_record(tree)])
    commit_all(repo, "records")
    assert problems(repo, parse(record), rel) == []
    (repo / "a.py").write_text("print(3)\n")
    commit_all(repo)
    assert any("differ" in p for p in problems(repo, parse(record), rel))


@pytest.mark.parametrize("parse, problems, make", [
    (_modal_prebuilt.parse_record, _modal_prebuilt.tree_problems, kbox_record),
    (studio_prebuilt.parse_record, studio_prebuilt.tree_problems, studio_record),
])
def test_an_installer_must_name_the_release_and_its_tree(tmp_path, parse, problems, make):
    record = parse(make("e" * 64))
    marker = tmp_path / "INSTALLER.json"
    for info, ok in (({"commit": "f" * 40, "release_grade": True, "release_commit": SOURCE,
                       "release_tree": "e" * 64}, True),
                     ({"commit": "f" * 40, "release_grade": True, "release_commit": SOURCE,
                       "release_tree": "0" * 64}, False),
                     ({"commit": "f" * 40, "release_grade": True, "release_commit": "d" * 40,
                       "release_tree": "e" * 64}, False),
                     ({"commit": "f" * 40, "release_grade": False}, False)):
        marker.write_text(json.dumps(info))
        assert (problems(tmp_path, record) == []) is ok, info


# --- Restoring NVIDIA's files ---------------------------------------------------------------

def sha(data):
    return hashlib.sha256(data).hexdigest()


def fake_sources(tmp_path):
    """A wheel and a tarball standing in for NVIDIA's downloads, and the restore list naming them."""
    lib, tool = b"\x7fELF a library", b"#!/bin/sh\necho tool\n"
    wheel = tmp_path / "nvidia_fake-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("nvidia/fake/lib/libfake.so.1", lib)
        z.writestr("nvidia/fake/unused.txt", b"not needed")
    tarball = tmp_path / "fake-redist.tar.gz"
    with tarfile.open(tarball, "w:gz") as tar:
        info = tarfile.TarInfo("fake/bin/tool")
        info.size, info.mode = len(tool), 0o755
        tar.addfile(info, io.BytesIO(tool))
    spec = {"format": "cudaexplorer/nvidia-restore@2",
            "sources": [{"kind": "wheel", "url": wheel.as_uri(), "sha256": sha(wheel.read_bytes())},
                        {"kind": "tar", "url": tarball.as_uri(), "sha256": sha(tarball.read_bytes())}],
            "files": [{"path": "usr/lib/python3/nvidia/fake/lib/libfake.so.1", "mode": 0o644, "sha256": sha(lib),
                       "source": 0, "member": "nvidia/fake/lib/libfake.so.1"},
                      {"path": "opt/fake/bin/tool", "mode": 0o755, "sha256": sha(tool), "source": 1,
                       "member": "fake/bin/tool"}]}
    return spec, {"lib": lib, "tool": tool}


def run_restore(tmp_path, spec, monkeypatch):
    monkeypatch.setattr(nvidia_parts, "time", Clock(sleep=lambda s: None))
    monkeypatch.setattr(nvidia_parts.shutil, "which", lambda name: None)     # no ldconfig here
    path = tmp_path / "restore.json"
    path.write_text(json.dumps(spec))
    root = tmp_path / "image"
    root.mkdir(exist_ok=True)
    monkeypatch.setattr(nvidia_parts, "restore",
                        lambda spec_path, _real=nvidia_parts.restore: _real(spec_path, root=str(root)))
    nvidia_parts.main(["restore", "--spec", str(path)])
    return root


def test_the_restore_puts_each_file_back_checked(tmp_path, monkeypatch):
    spec, data = fake_sources(tmp_path)
    root = run_restore(tmp_path, spec, monkeypatch)
    assert (root / "usr/lib/python3/nvidia/fake/lib/libfake.so.1").read_bytes() == data["lib"]
    tool = root / "opt/fake/bin/tool"
    assert tool.read_bytes() == data["tool"] and tool.stat().st_mode & 0o777 == 0o755
    assert not (root / "usr/lib/python3/nvidia/fake/unused.txt").exists()


def test_the_restore_writes_the_bytecode_the_build_had(tmp_path, monkeypatch):
    """The images set PYTHONDONTWRITEBYTECODE, so the restore compiles what the export left out."""
    spec, _ = fake_sources(tmp_path)
    spec["files"].append({"path": "usr/lib/python3/nvidia/fake/mod.py", "mode": 0o644,
                          "sha256": sha(b"x = 1\n"), "source": 0, "member": "nvidia/fake/mod.py"})
    with zipfile.ZipFile(tmp_path / "nvidia_fake-1.0-py3-none-any.whl", "a") as z:
        z.writestr("nvidia/fake/mod.py", b"x = 1\n")
    spec["sources"][0]["sha256"] = sha((tmp_path / "nvidia_fake-1.0-py3-none-any.whl").read_bytes())
    spec["bytecode"] = ["usr/lib/python3/nvidia/fake/mod.py", "usr/lib/python3/not/there.py"]
    root = run_restore(tmp_path, spec, monkeypatch)
    assert [p.name.split(".")[0] for p in (root / "usr/lib/python3/nvidia/fake/__pycache__").iterdir()] == ["mod"]


def test_the_restore_rebuilds_each_record_exactly(tmp_path, monkeypatch):
    """The verifier names its tools by RECORD, so an install must hold the build's, byte for byte."""
    info, meta = "fake-1.0.dist-info", b"Name: fake\n"
    wheel = tmp_path / "fake-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr(f"{info}/METADATA", meta)
        z.writestr(f"{info}/RECORD", f"fake/b.so,sha256=x,1\n{info}/METADATA,sha256=y,2\nfake/a.so,sha256=z,3\n{info}/RECORD,,\n")
    installed = {"INSTALLER": "uv", "REQUESTED": "", "RECORD":
                 f"{info}/INSTALLER,sha256=i,2\n{info}/METADATA,sha256=y,2\n{info}/RECORD,,\nfake/a.so,sha256=z,3\nfake/b.so,sha256=x,1\n"}
    build = tmp_path / "build" / info
    build.mkdir(parents=True)
    for name, text in installed.items():
        (build / name).write_text(text)
    rels = [f"{info}/{name}" for name in installed]
    files = {rel: ["f", 0o644, sha((tmp_path / "build" / rel).read_bytes()), 0] for rel in rels}
    files[f"{info}/METADATA"] = ["f", 0o644, sha(meta), len(meta)]
    sources = [{"kind": "wheel", "url": wheel.as_uri(), "sha256": sha(wheel.read_bytes())}]
    texts, records = nvidia_parts.installer_files(str(tmp_path / "build"), rels, sources, files,
                                                  {sha(meta): (0, f"{info}/METADATA")})
    assert not any("fake/a.so" in str(line) for line in records[0]["lines"])     # the wheel's lines stay out
    spec = {"format": "cudaexplorer/nvidia-restore@2", "sources": sources, "installer": texts, "records": records,
            "files": [{"path": f"{info}/METADATA", "mode": 0o644, "sha256": sha(meta), "source": 0,
                       "member": f"{info}/METADATA"}]}
    root = run_restore(tmp_path, spec, monkeypatch)
    assert {name: (root / info / name).read_text() for name in installed} == installed


@pytest.mark.parametrize("fault, cause", [
    ("server down", "download file:"),
    ("archive changed", "not the pinned"),
    ("member missing", "lacks"),
    ("file changed", "does not match the build's sha256"),
    ("unknown list", "not a restore list"),
    ("broken response", "IncompleteRead"),
])
def test_a_failed_restore_says_why_and_how_to_build_from_source(tmp_path, monkeypatch, fault, cause):
    spec, _ = fake_sources(tmp_path)
    if fault == "server down":
        spec["sources"][1]["url"] = (tmp_path / "gone.tar.gz").as_uri()
    elif fault == "archive changed":
        spec["sources"][1]["sha256"] = "0" * 64
    elif fault == "member missing":
        spec["files"][1]["member"] = "fake/bin/withdrawn"
    elif fault == "unknown list":
        spec["format"] = "something else"
    elif fault == "broken response":
        def cut(url, sha256, dest):
            raise nvidia_parts.http.client.IncompleteRead(b"", 32)
        monkeypatch.setattr(nvidia_parts, "download", cut)
    else:
        spec["files"][0]["sha256"] = "0" * 64
    with pytest.raises(SystemExit) as stop:
        run_restore(tmp_path, spec, monkeypatch)
    message = str(stop.value.code)
    assert message.startswith("error: could not fetch NVIDIA's files")
    assert cause in message and "uv run deploy.py --source" in message


# --- verify ---------------------------------------------------------------------------------

@pytest.fixture
def check_install(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return load_file("check_install_under_test", "scripts/check_install.py")


def test_verify_accepts_the_release_a_squashed_clone_installs(repo, check_install, capsys):
    tree = tree_digest(git_tree(repo))
    add_records(repo, [{"commit": SOURCE, "tree_sha256": tree}, {"commit": SOURCE, "tree_sha256": tree}])
    commit_all(repo, "records")
    head = git(repo, "rev-parse", "HEAD")
    assert check_install.published_source(repo, head) == SOURCE
    stamp = {"commit": SOURCE, "dirty": False, "stamped": True}
    check_install.check_commit("studio", stamp, (head, SOURCE))
    assert "published release cccccccccccc" in capsys.readouterr().out
    check_install.check_commit("router", dict(stamp, commit=head), (head, SOURCE))
    with pytest.raises(check_install.CheckFailed, match="different commit"):
        check_install.check_commit("router", dict(stamp, commit="d" * 40), (head, SOURCE))
    # Any other change: the release's commit is no longer this checkout's.
    (repo / "a.py").write_text("print(4)\n")
    commit_all(repo)
    head = git(repo, "rev-parse", "HEAD")
    assert check_install.published_source(repo, head) is None
    with pytest.raises(check_install.CheckFailed, match="different commit"):
        check_install.check_commit("studio", stamp, head)


# --- publish_images.py ----------------------------------------------------------------------

def test_a_record_describes_only_the_commit_its_run_built(tmp_path, monkeypatch):
    publish = load_file("publish_images_under_test", "scripts/publish_images.py")
    run = tmp_path / "r1"
    run.mkdir()
    (run / "build.json").write_text(json.dumps({"commit": "a" * 40, "tree_sha256": "e" * 64,
                                                "seed_card": "L4", "seed_arch": "sm_89"}))
    args = Namespace(out=str(tmp_path), run="r1", commit="b" * 40, labels=[], secret=None, public=True,
                     repo="ghcr.io/example/cudaexplorer")
    with pytest.raises(SystemExit, match="built aaaaaaaaaaaa, not bbbbbbbbbbbb"):
        publish.cmd_record(args)
    monkeypatch.setattr(publish.shutil, "which", lambda name: "/usr/bin/" + name)
    with pytest.raises(SystemExit, match="built aaaaaaaaaaaa, not bbbbbbbbbbbb"):
        publish.cmd_push(args)
    with pytest.raises(SystemExit, match="run build"):
        publish.cmd_record(Namespace(**{**vars(args), "run": "r2"}))


def test_a_run_is_built_once(tmp_path, monkeypatch):
    publish = load_file("publish_images_under_test", "scripts/publish_images.py")
    (tmp_path / "r1").mkdir()
    (tmp_path / "r1" / "build.json").write_text("{}")
    monkeypatch.setattr(publish, "release_commit", lambda: "a" * 40)
    with pytest.raises(SystemExit, match="built before"):
        publish.cmd_build(Namespace(out=str(tmp_path), run="r1", env="cx-release"))


def test_the_python_standard_library_is_not_nvidias(tmp_path):
    publish = load_file("publish_images_under_test", "scripts/publish_images.py")
    shared = b"# the Python project's file, which an NVIDIA archive also bundles\n" * 20
    index = tmp_path / "index.json.gz"
    with gzip.open(index, "wt") as f:
        json.dump({"sources": [{"url": "https://developer.download.nvidia.com/x/nsight.tar.xz"}],
                   "members": {sha(shared): [0, "nsight/python/lib/python3.12/encodings/__init__.py"]}}, f)
    layer = tmp_path / "layer-0.tar.gz"
    with tarfile.open(layer, "w:gz") as tar:
        for name in ("usr/local/lib/python3.12/encodings/__init__.py",
                     "usr/local/lib/python3.12/site-packages/x/__init__.py", "opt/nvidia/nsight/x.py"):
            info = tarfile.TarInfo(name)
            info.size = len(shared)
            tar.addfile(info, io.BytesIO(shared))
    report = publish.check_layers([str(layer)], [str(index)])
    assert [line.split(" = ")[0] for line in report["python_stdlib"]] == [
        "usr/local/lib/python3.12/encodings/__init__.py"]
    assert sorted(line.split(" = ")[0] for line in report["nvidia_bytes"]) == [
        "opt/nvidia/nsight/x.py", "usr/local/lib/python3.12/site-packages/x/__init__.py"]


def test_a_failed_restore_leaves_no_download_behind(tmp_path, monkeypatch):
    spec, _ = fake_sources(tmp_path)
    spec["sources"][1]["sha256"] = "0" * 64
    made = []
    real = nvidia_parts.tempfile.mkdtemp
    monkeypatch.setattr(nvidia_parts.tempfile, "mkdtemp",
                        lambda **kw: made.append(real(**{**kw, "dir": str(tmp_path)})) or made[-1])
    with pytest.raises(SystemExit):
        run_restore(tmp_path, spec, monkeypatch)
    assert made and not any(os.path.exists(path) for path in made)


# --- The check before a push ----------------------------------------------------------------

def test_the_check_fails_nvidia_files_the_exporter_kept(tmp_path):
    """The check does not trust the exporter: NVIDIA's names and folders fail even when no archive matches."""
    publish = load_publish()
    bundled = b"\x7fELF NVIDIA's assembler, as Triton's wheel bundles it" * 40
    index = tmp_path / "index.json.gz"
    with gzip.open(index, "wt") as f:
        json.dump({"sources": [{"url": "https://download.pytorch.org/whl/triton-3.5.0-cp312-linux_x86_64.whl"}],
                   "members": {sha(bundled): [0, "triton/backends/nvidia/bin/ptxas"]}}, f)
    site = "usr/local/lib/python3.12/site-packages"
    planted = {
        f"{site}/triton/backends/nvidia/bin/ptxas-blackwell": bundled,     # Triton's copy of NVIDIA's bytes
        f"{site}/x/bin/tool": bundled,                                      # the same bytes, renamed elsewhere
        "opt/app/libnvperf_host.so": b"changed bytes",
        "opt/app/libcusparseLt.so.0": b"changed bytes",
        "opt/app/include/cuda.h": b"changed header",
        f"{site}/cuda/bindings/__pycache__/driver.cpython-312.pyc": b"compiled NVIDIA source",
        f"{site}/nvidia/cu13/lib/libsomething.so": b"changed bytes",
        f"{site}/torch/__pycache__/a.cpython-312.pyc": b"compiled PyTorch source",
        "usr/lib/python3/dist-packages/nvidia/b.so": b"changed bytes",
        "usr/local/cuda/include/anything.h": b"changed header",
    }
    kept = {f"{site}/x/ours.py": b"print('ours')\n", f"{site}/torch/__init__.py": b"# kernelbox torch stub\n",
            "usr/local/cuda/lib64/stubs/libcuda.so": b"our stub", "usr/local/cuda/empty.txt": b"",
            "usr/include/linux/cuda.h": b"the Linux kernel's header"}
    layer = tmp_path / "layer-0.tar.gz"
    with tarfile.open(layer, "w:gz") as tar:
        for name, data in {**planted, **kept}.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    report = publish.check_layers([str(layer)], [str(index)])
    failed = {line.split(" = ")[0] for key in publish.FAILURES for line in report[key]}
    assert failed == set(planted)
    assert not report["pytorch_bytes"]


def test_a_push_takes_only_the_layers_that_were_checked(tmp_path):
    publish = load_publish()
    layer = tmp_path / "layer-00.tar.gz"
    layer.write_bytes(b"checked")
    (tmp_path / "meta.json").write_text(json.dumps({"layers": [{"digest": "sha256:" + sha(b"checked")}], "extra_layers": []}))
    assert publish.layer_digests(tmp_path) == ["sha256:" + sha(b"checked")]
    layer.write_bytes(b"cut off")
    with pytest.raises(SystemExit, match="not the exported ones"):
        publish.layer_digests(tmp_path)


def test_the_restore_compiles_the_packages_it_fetched(tmp_path):
    source = tmp_path / "pkg.py"
    source.write_text("x = 1\n")
    nvidia_parts.compile_bytecode([str(source)])
    assert list((tmp_path / "__pycache__").glob("pkg.*.pyc"))


def test_every_image_carries_the_notices():
    notices = _modal_prebuilt.notices()
    assert {"LICENSE", "THIRD_PARTY_NOTICES.md", "licenses/rust-crates.txt", "OPERATING_SYSTEM_SOURCES.txt"} <= set(notices)
    subprocess.run([sys.executable, str(ROOT / "scripts/rust_notices.py"), "--check"], check=True)


# --- Signing in after an install ------------------------------------------------------------

def test_the_sign_in_link_holds_a_one_time_code_and_never_the_owner_token(monkeypatch, capsys):
    data = {"studio": {"owner": "owner-token-value"}, "urls": "web  https://me--cudaexplorer.modal.run/  (viewer https://x.run/isa/)"}
    asked = []

    class Reply(io.BytesIO):
        status = 200

    class Opener:
        def open(self, request, timeout):
            asked.append(request)
            return Reply(b'{"code": "1797451947.abcdefghijklmnop.signature", "expires_s": 600}')
    monkeypatch.setattr(deploy.urllib.request, "build_opener", lambda *handlers: Opener())
    monkeypatch.setattr(deploy, "to_clipboard", lambda text: True)
    deploy.show_sign_in(data, "")
    out = capsys.readouterr().out
    assert "https://me--cudaexplorer.modal.run/_kg/login#code=1797451947.abcdefghijklmnop.signature" in out
    assert "clipboard" in out and "owner-token-value" not in out
    assert asked[0].full_url == "https://me--cudaexplorer.modal.run/_kg/api/login-code"
    assert asked[0].get_header("Authorization") == "Bearer owner-token-value"
    assert deploy.NoRedirect().redirect_request(None, None, 302, "", {}, "https://elsewhere.example/") is None


def test_idle_changes_only_how_long_the_ide_stays_up(monkeypatch, capsys):
    data = {"studio": {"owner": "owner-token-value"}, "urls": "web  https://a.run/"}
    asked, settings = [], {"warm_minutes": 3}

    def ask(data, path, body=None):
        asked.append((path, body))
        settings.update({k: v for k, v in (body or {}).items() if k in settings})
        return {"settings": dict(settings), "settings_rev": 7}
    monkeypatch.setattr(deploy, "ask_studio", ask)
    deploy.set_idle(data, None, "")
    assert asked == [("status", None)] and "stays up for 3 minutes" in capsys.readouterr().out
    deploy.set_idle(data, 10, " --env lab")
    assert asked[-1] == ("settings", {"warm_minutes": 10, "if_rev": 7})
    assert "stays up for 10 minutes" in capsys.readouterr().out
    monkeypatch.setattr(deploy, "ask_studio", lambda *a: None)
    with pytest.raises(SystemExit, match="nothing changed"):
        deploy.set_idle(data, 10, "")


def test_a_studio_that_does_not_answer_leaves_a_command_to_try_again(monkeypatch, capsys):
    class Opener:
        def open(self, request, timeout):
            raise OSError("no answer")
    monkeypatch.setattr(deploy.urllib.request, "build_opener", lambda *handlers: Opener())
    monkeypatch.setattr(deploy, "time", Clock(sleep=lambda s: None))
    deploy.show_sign_in({"studio": {"owner": "x"}, "urls": "web  https://a.run/"}, " --env lab")
    assert "uv run deploy.py open --env lab" in capsys.readouterr().out


@pytest.mark.parametrize("kernelbox_only, env, wanted", [
    (False, "cudaexplorer", ["deploy.py open ", "deploy.py stop ", "deploy.py restart ", "cx.py config"]),
    (False, "lab", ["deploy.py open --env lab", "cx.py --env lab config"]),
    (True, "cudaexplorer-kbox", ["deploy.py stop --kernelbox-only", "cx.py --kernelbox-only config"])])
def test_an_install_ends_with_the_commands_for_later(capsys, kernelbox_only, env, wanted):
    args = Namespace(kernelbox_only=kernelbox_only, env=env)
    suffix = (" --kernelbox-only" if kernelbox_only else "") + (f" --env {env}" if env == "lab" else "")
    deploy.show_commands(args, suffix)
    out = capsys.readouterr().out
    assert all(text in out for text in wanted) and ("deploy.py open" in out) is not kernelbox_only
