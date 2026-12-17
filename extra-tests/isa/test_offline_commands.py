"""Commands a contributor runs without a GPU: search.py paging, preparing the offline ISA Viewer,
and the Rust builds on a computer without Cargo."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "sass-isa"))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


search_cli = load("isa_search_cli", ROOT / "sass-isa/search.py")
launcher = load("local_launcher", ROOT / "local.py")


def page(offset, ids, total=5):
    results = [dict(id=i, arch="sm_89", function=f"k{i}", matches=1) for i in ids]
    return dict(total_kernels=total, total_matches=total * 2, offset=offset, results=results)


@pytest.mark.parametrize("offset, ids, expected", [
    (0, [1, 2], ["5 kernels, 10 matches (showing 1-2)", "More: add --offset 2"]),
    (2, [3, 4], ["5 kernels, 10 matches (showing 3-4)", "More: add --offset 4"]),
    (4, [5], ["5 kernels, 10 matches (showing 5-5)"]),
    (0, [1, 2, 3, 4, 5], ["5 kernels, 10 matches"]),
    (9, [], ["5 kernels, 10 matches", "--offset 9 is past the last kernel."]),
    (0, [], ["5 kernels, 10 matches", "Try a shorter pattern or remove a filter."]),
])
def test_a_page_says_which_kernels_it_shows_and_how_to_get_the_next(capsys, offset, ids, expected):
    search_cli.show_matches(page(offset, ids))
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if not line.startswith("#")] == expected
    assert [line.split()[0] for line in lines if line.startswith("#")] == [f"#{i}" for i in ids]


@pytest.mark.parametrize("argv, message", [
    (["--stats", "--offset", "2"], "search filters and --show need a pattern"),
    (["LDG", "--offset", "-1"], "--offset must be between 0 and 1000000"),
    (["LDG", "--offset", "1000001"], "--offset must be between 0 and 1000000"),
])
def test_offset_is_checked_before_any_data_is_opened(capsys, argv, message):
    with pytest.raises(SystemExit) as stop:
        search_cli.main(argv, root=Path("/nonexistent"))
    assert stop.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("offline", [False, True])
def test_prepare_caches_the_environment_the_plain_start_runs(monkeypatch, offline):
    # uv keys a script's cached environment on its inline metadata, so both commands must name the same script.
    calls = []
    monkeypatch.setattr(launcher.shutil, "which", lambda name: "/fake/uv")
    monkeypatch.setattr(launcher.subprocess, "call", lambda cmd, env: calls.append(cmd) or 0)
    monkeypatch.setattr(launcher.os, "execve", lambda path, cmd, env: calls.append(cmd))
    from scripts import dedicated
    monkeypatch.setattr(dedicated, "check_ports", lambda ports: None)
    for prepare in (True, False):
        args = SimpleNamespace(data=None, demos=False, courses=False, rebuild=False, verbose=False, port=None, viewer_port=None,
                               sass=None, prepare=prepare, offline=offline)
        launcher.reference(args, None)
    serve = str(ROOT / "sass-isa/viewer/serve.py")
    flags = ["--offline", "--no-python-downloads"] if offline else []
    assert calls[0] == ["/fake/uv", "sync", *flags, "--script", serve]
    assert calls[1][:4 + len(flags)] == ["/fake/uv", "run", *flags, "--script", serve]
    assert "--reference-only" in calls[1]


@pytest.mark.skipif(not shutil.which("make"), reason="needs make")
@pytest.mark.parametrize("target", ["tools", "check-tools", "native-libs", "sass-native"])
def test_a_rust_build_without_cargo_says_what_to_install(target):
    # A make that runs this test passes its own variables down, so drop them.
    env = {k: v for k, v in os.environ.items() if k not in {"MAKEFLAGS", "MFLAGS", "MAKELEVEL", "CARGO"}}
    done = subprocess.run(["make", "-C", str(ROOT), target, "CARGO=/nonexistent/cargo"], env=env,
                          capture_output=True, text=True, timeout=30)
    assert done.returncode != 0
    assert "https://rustup.rs" in done.stdout and "docs/assembler.md" in done.stdout, done.stdout + done.stderr
    assert "No such file" not in done.stderr
