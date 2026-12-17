"""sass_vtrace reads a cubin's ELF with the compile toolkit's cuobjdump, not whatever PATH names first.

An older toolkit's `cuobjdump -elf` refuses a cubin built by a newer one ("Unrecognized opcode"), so a
shell whose PATH still names an older toolkit's bin/ first would turn KernelScope's vtrace tests red. The
resolver's order is rsi_core.toolkit.cuda_tool's; this pins that both
ELF readers use it.
"""
from pathlib import Path

import pytest

import sass_vtrace as VT
from rsi_core import toolkit

# what the parameter and register-count readers parse out of `cuobjdump -elf`
ELF = """\
.nv.info.k
\tAttribute:\tEIATTR_PARAM_CBANK
\tFormat:\tEIFMT_SVAL
\tValue:\t0x2 0x80380
\tAttribute:\tEIATTR_KPARAM_INFO
\tFormat:\tEIFMT_SVAL
\tValue:\tIndex : 0x0\tOrdinal : 0x0\tOffset  : 0x0\tSize    : 0x8
.text.k
\tfunction: k register count: 12
"""


def _bin(d: Path, out: str) -> None:
    d.mkdir(parents=True)
    (d / "cuobjdump").write_text(f"#!/bin/sh\n/bin/cat <<'X'\n{out}X\n")
    (d / "cuobjdump").chmod(0o755)


@pytest.fixture
def stale_path(tmp_path, monkeypatch):
    """PATH names a cuobjdump that fails like an older toolkit's on a newer cubin; the toolkit's prints ELF."""
    stale = tmp_path / "cuda-old" / "bin"
    stale.mkdir(parents=True)
    (stale / "cuobjdump").write_text("#!/bin/sh\necho 'Unrecognized opcode 10' >&2; exit 1\n")
    (stale / "cuobjdump").chmod(0o755)
    _bin(tmp_path / "cuda" / "bin", ELF)
    for name in ("CUOBJDUMP", "CUDA_BIN", "CUDA_HOME", "CUDA_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", str(stale))
    monkeypatch.setattr(toolkit, "ROOT", str(tmp_path / "cuda"))
    return tmp_path


def test_param_cbank_reads_with_the_toolkit_cuobjdump(stale_path):
    assert VT.kernel_param_cbank(str(stale_path / "k.cubin"), "k") == (0x380, {0: (0x0, 0x8)})


def test_a_missing_cuobjdump_is_refused_by_name(stale_path, monkeypatch):
    monkeypatch.setattr(toolkit, "cuda_tool", lambda name, override=None: None)
    with pytest.raises(VT.VTraceError, match="could not find cuobjdump"):
        VT.kernel_param_cbank(str(stale_path / "k.cubin"), "k")


def _tool(d: Path, name: str) -> str:
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("#!/bin/sh\n")
    (d / name).chmod(0o755)
    return str((d / name).resolve())


def test_the_selftests_find_cuda_off_path(stale_path, monkeypatch, capsys):
    """_gpu_ready resolves each tool as the selftests run it, so a toolkit off PATH is no skip,
    and the selftests' own cubin reads use the toolkit's cuobjdump, not PATH's."""
    import sass_vtrace_selftest as ST
    root = stale_path / "cuda" / "bin"
    monkeypatch.setenv("PATH", str(stale_path / "empty"))
    monkeypatch.setattr(VT, "CE_DEFAULT", _tool(stale_path / "ce", "cuda-edit"))
    monkeypatch.setenv("NVDISASM", _tool(stale_path / "oracle", "nvdisasm"))
    nvcc = _tool(root, "nvcc")
    assert VT._gpu_ready(need_gpu=False), capsys.readouterr().out
    assert VT._nvcc() == nvcc
    monkeypatch.setenv("PATH", str(stale_path / "cuda-old" / "bin"))
    assert ST._cuobjdump() == str((root / "cuobjdump").resolve())
    monkeypatch.setattr(toolkit, "cuda_tool", lambda name, override=None: None)
    assert not VT._gpu_ready(need_gpu=False)
    assert "SKIP: could not find nvcc" in capsys.readouterr().out


def test_a_bad_cuobjdump_override_is_no_skip(stale_path, monkeypatch):
    _tool(stale_path / "cuda" / "bin", "nvcc")
    monkeypatch.setenv("NVDISASM", _tool(stale_path / "oracle", "nvdisasm"))
    monkeypatch.setenv("CUOBJDUMP", str(stale_path / "missing"))
    with pytest.raises(ValueError, match=r"\$CUOBJDUMP does not name an executable file"):
        VT._gpu_ready(need_gpu=False)


def test_a_bad_nvdisasm_override_is_no_skip(stale_path, monkeypatch):
    """rsi_core.nvdisasm refuses a $NVDISASM that names no executable, never skips it,
    so _gpu_ready raises rather than letting the selftests pass on SKIP."""
    from rsi_core import nvdisasm as nvd
    _tool(stale_path / "cuda" / "bin", "nvcc")
    monkeypatch.setenv("NVDISASM", str(stale_path / "missing-nvdisasm"))
    with pytest.raises(nvd.Unavailable):
        VT._gpu_ready(need_gpu=False)
