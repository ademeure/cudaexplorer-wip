"""The SASS-identity gate on real production kernels: llm.c, 55/55. The corpus is eleven of the
dev/cuda files that examples/llmc carries, with their shared header and llm.c's licence. It needs nvcc."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "studio" / "kernelscope"
LLMC = ROOT / "examples" / "llmc"
EXPECT = ROOT / "scripts" / "ci_expect_llmc.txt"
FILES = ("common.h", "gelu_forward.cu", "gelu_backward.cu", "layernorm_forward.cu",
         "layernorm_backward.cu", "matmul_forward.cu", "attention_forward.cu",
         "softmax_forward.cu", "adamw.cu", "residual_forward.cu", "encoder_forward.cu",
         "crossentropy_forward.cu")


def corpus(tmp_path):
    """The gate's corpus in ``tmp_path``: ci_verify reads every .cu of a folder, and dev_cuda has more."""
    for name in FILES:
        shutil.copyfile(LLMC / "dev_cuda" / name, tmp_path / name)
    shutil.copyfile(LLMC / "LICENSE", tmp_path / "LICENSE")
    return tmp_path


def test_the_fixture_corpus_is_complete():
    empty = [f for f in FILES if not (LLMC / "dev_cuda" / f).is_file() or (LLMC / "dev_cuda" / f).stat().st_size == 0]
    assert not empty, f"llm.c files missing or empty: {empty}"
    assert (LLMC / "LICENSE").is_file(), "the MIT notice must stay next to the llm.c files"
    assert EXPECT.is_file() and EXPECT.stat().st_size > 0


def test_llmc_kernels_split_to_identical_sass(tmp_path):
    if shutil.which("nvcc") is None:
        pytest.skip("the gate compiles every kernel, which needs nvcc")
    fixtures = corpus(tmp_path)
    # lineinfo_split imports rsi_core, so keep the core path that tests/extra.py sets
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT.parents[1] / "core")]),
               LINEINFO_SPLIT_PARSE_MODE=os.environ.get("LINEINFO_SPLIT_PARSE_MODE", "shim"))
    r = subprocess.run([sys.executable, "-u", "scripts/ci_verify.py", "sm_89", str(fixtures), str(EXPECT)],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-6000:]
    stages = dict(re.findall(r"== \[(file|tree)\] \d+/\d+ files, (\d+/\d+) device kernels fully "
                             r"SASS-identical", out))
    assert stages == {"file": "55/55", "tree": "55/55"}, out[-6000:]
    assert "PASS: all 55 pinned device kernels" in out, out[-6000:]
