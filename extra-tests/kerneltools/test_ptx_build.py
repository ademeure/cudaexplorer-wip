"""The ptxas build cache of the timing kernels (kerneltools.ptx_build).

The cache keys each cubin on the ptxas that built it, so a ptxas rewritten in place misses, and
rsi_core.identity's mark_used and sweep bound it like the repo's other persisted caches. A stand-in
ptxas, a small shell script, writes an ELF magic and a marker, so the test needs no CUDA.
"""
import os
import stat
from pathlib import Path

from kerneltools import ptx_build

PTX = "// PTX text the stand-in ptxas never reads\n"


def _fake_ptxas(path: Path, marker: str) -> None:
    """Write a stand-in ptxas at ``path`` that puts the ELF magic and ``marker`` in its -o file."""
    path.write_text("#!/bin/sh\n"
                    'while [ "$1" != "-o" ]; do shift; done\n'
                    f"printf '\\177ELF{marker}' > \"$2\"\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_a_ptxas_rewritten_in_place_misses_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    exe = tmp_path / "ptxas"
    _fake_ptxas(exe, "one")
    assert ptx_build.ptx_cubin("sm_90a", PTX, "test", ptxas=str(exe)) == b"\x7fELFone"
    st = exe.stat()
    _fake_ptxas(exe, "two, rebuilt")                       # the same path, rewritten in place
    os.utime(exe, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert ptx_build.ptx_cubin("sm_90a", PTX, "test", ptxas=str(exe)) == b"\x7fELFtwo, rebuilt"


def test_a_cache_hit_is_marked_used_and_the_directory_is_swept(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    exe = tmp_path / "ptxas"
    _fake_ptxas(exe, "one")
    ptx_build.ptx_cubin("sm_90a", PTX, "test", ptxas=str(exe))
    d = Path(ptx_build._cache_dir())
    assert (d / "_swept").is_file()                        # a root's first sweep starts its clock
    [cubin] = list(d.glob("*.cubin"))
    old = cubin.stat().st_mtime_ns - 3 * 86_400 * 10 ** 9
    os.utime(cubin, ns=(old, old))
    assert ptx_build.ptx_cubin("sm_90a", PTX, "test", ptxas=str(exe)) == b"\x7fELFone"
    assert cubin.stat().st_mtime_ns > old                   # the hit marked the cubin used


def test_a_bare_ptxas_name_is_found_on_path(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _fake_ptxas(bindir / "ptxas", "from PATH")
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.chdir(tmp_path)                            # no ./ptxas here, so only PATH finds it
    assert ptx_build.ptx_cubin("sm_90a", PTX, "test", ptxas="ptxas") == b"\x7fELFfrom PATH"


def test_under_an_epoch_an_explicit_ptxas_outside_its_root_is_refused(tmp_path, monkeypatch):
    """A caller's ptxas= is held to the epoch's root like the resolved one."""
    import pytest
    from rsi_core import toolkit

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "cuda-99.1"
    (root / "bin").mkdir(parents=True)
    monkeypatch.setattr(toolkit, "EPOCH", "99.1")
    monkeypatch.setattr(toolkit, "ROOT", str(root))
    exe = tmp_path / "ptxas"
    _fake_ptxas(exe, "outside")
    with pytest.raises(ptx_build.DitherError, match="outside toolkit epoch 99.1's root"):
        ptx_build.ptx_cubin("sm_90a", PTX, "test", ptxas=str(exe))
    _fake_ptxas(root / "bin" / "ptxas", "inside")
    assert ptx_build.ptx_cubin("sm_90a", PTX, "test", ptxas=str(root / "bin" / "ptxas")) == b"\x7fELFinside"
    os.unlink(root / "bin" / "ptxas")
    os.symlink(exe, root / "bin" / "ptxas")         # a root entry linked out refuses as a DitherError
    with pytest.raises(ptx_build.DitherError, match="outside toolkit epoch 99.1's root"):
        ptx_build._ptxas()
