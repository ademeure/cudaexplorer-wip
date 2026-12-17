"""The fork server that keeps nvdisasm loaded: without it every SASS patch starts nvdisasm several times over."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from rsi_core import nvdisasm
from rsi_core.nvdisasm import daemon

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "core/native/nvdisasm_forkserver"


def test_word_calls_look_for_the_fork_server_of_this_checkout(monkeypatch):
    monkeypatch.delenv("NVDISASM_WARM", raising=False)
    assert Path(nvdisasm.forkserver_dir()) == HERE
    assert all((HERE / source).is_file() for sources in daemon._NVFS_SOURCES.values() for source in sources)
    monkeypatch.setenv("NVDISASM_WARM", "0")
    assert nvdisasm.forkserver_dir() is None


def test_the_studio_image_builds_it_after_the_last_copy_of_its_sources():
    text = (ROOT / "studio/cloud/_app_image.py").read_text()
    assert text.index("core/native/nvdisasm_forkserver/build.sh") > text.rindex(".add_local_dir(")


@pytest.mark.skipif(os.uname().sysname != "Linux" or not shutil.which("cc"), reason="needs Linux and a C compiler")
def test_a_fresh_build_is_the_one_word_calls_use(tmp_path, monkeypatch):
    folder = shutil.copytree(HERE, tmp_path / "forkserver", ignore=shutil.ignore_patterns("*.so", "nvdisasm_warm"))
    subprocess.run(["bash", folder / "build.sh"], check=True, capture_output=True)
    monkeypatch.setenv("NVDISASM_WARM", str(folder))
    monkeypatch.setattr(daemon, "_warm_memo", {})
    wrapper, env = daemon.forkserver_wrapper_and_env("/usr/bin/nvdisasm")
    assert Path(wrapper) == folder / "nvdisasm_warm" and env["NVFS_REAL_NVDISASM"] == "/usr/bin/nvdisasm"
