"""Run each node script in webui_js/, which checks the KernelScope page's plain JavaScript logic without a browser."""
from pathlib import Path
import shutil
import subprocess
import pytest

SCRIPTS = sorted((Path(__file__).parent / "webui_js").glob("*.js"))


@pytest.mark.tree_scan
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("script", SCRIPTS, ids=[s.stem for s in SCRIPTS])
def test_webui_script(script):
    done = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
