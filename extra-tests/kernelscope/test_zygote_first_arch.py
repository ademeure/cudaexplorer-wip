"""The arch a serve's first warm parent loads alone (serve/zygote.py, partial_arch): the workspace's newest
inline-SASS kernel's where it is one the serve warms, else the serve's own. Reading it never blocks and never
happens where the serve warms its own arch alone."""
import json
import os
import threading
import types

from lineinfo_split.serve import zygote as zyg


def _kernel(workdir, name, arch, mtime, blocks=1):
    os.makedirs(os.path.join(workdir, name))
    path = os.path.join(workdir, name, f"{name}.inline_sass.json")
    with open(path, "w") as f:
        json.dump({"blocks": blocks, "arch": arch}, f)
    os.utime(path, (mtime, mtime))


def test_the_first_arch_leads_and_the_serves_own_stays_last(monkeypatch):
    monkeypatch.setenv("KSCOPE_ZYGOTE_EXTRA_ARCHS", "sm_100a sm_120a")
    assert zyg.warm_order("sm_89", first="sm_120a") == ("sm_120a", "sm_100a", "sm_89")
    # spelled another way, it is still the one arch
    assert zyg.warm_order("sm_89", first="sm_100") == ("sm_100a", "sm_120a", "sm_89")


def test_without_a_first_arch_or_with_one_not_warmed_the_serves_own_leads(monkeypatch):
    monkeypatch.setenv("KSCOPE_ZYGOTE_EXTRA_ARCHS", "sm_100a sm_120a")
    assert zyg.warm_order("sm_89") == ("sm_89", "sm_100a", "sm_120a")
    assert zyg.warm_order("sm_89", first="sm_90a") == ("sm_89", "sm_100a", "sm_120a")


def test_a_persons_zygote_still_warms_its_own_arch_alone(monkeypatch):
    monkeypatch.setenv("KSCOPE_ZYGOTE_EXTRA_ARCHS", "sm_100a sm_120a")
    assert zyg.warm_order("sm_120a", personal=True, first="sm_100a") == ("sm_120a",)


def test_the_first_arch_is_the_newest_inline_sass_kernels(tmp_path):
    workdir = str(tmp_path)
    _kernel(workdir, "old", "sm_120a", 1_000)
    _kernel(workdir, "new", "sm_100a", 2_000)
    _kernel(workdir, "newest_without_blocks", "sm_89", 3_000, blocks=0)
    assert zyg.first_arch(types.SimpleNamespace(workdir=workdir)) == "sm_100a"


def test_an_empty_or_missing_workspace_names_no_first_arch(tmp_path):
    assert zyg.first_arch(types.SimpleNamespace(workdir=str(tmp_path))) is None
    assert zyg.first_arch(types.SimpleNamespace(workdir=str(tmp_path / "gone"))) is None
    assert zyg.first_arch(types.SimpleNamespace()) is None


def _first_arch_soon(workdir):
    out = []
    t = threading.Thread(target=lambda: out.append(zyg.first_arch(types.SimpleNamespace(workdir=workdir))),
                         daemon=True)
    t.start()
    t.join(5)
    return t.is_alive(), out


def test_a_fifo_manifest_never_blocks_the_first_arch(tmp_path):
    """The manifest was opened and read whole, so a FIFO held the serve's start until a writer came."""
    (tmp_path / "k").mkdir()
    fifo = tmp_path / "k" / "k.inline_sass.json"
    os.mkfifo(fifo)
    try:
        blocked, out = _first_arch_soon(str(tmp_path))
        assert not blocked and out == [None]
    finally:
        # let a reader the old code left behind see EOF
        try:
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass


def test_a_name_that_is_no_arch_is_no_first_arch(tmp_path):
    """A 4,301-digit arch: canonical_arch raised ValueError on it in the warm parent."""
    (tmp_path / "k").mkdir()
    (tmp_path / "k" / "k.inline_sass.json").write_text(json.dumps({"blocks": 1, "arch": "sm_" + "9" * 4301}))
    assert _first_arch_soon(str(tmp_path)) == (False, [None])


def test_a_serve_without_extra_archs_reads_no_manifest(tmp_path, monkeypatch):
    monkeypatch.delenv("KSCOPE_ZYGOTE_EXTRA_ARCHS", raising=False)
    read = []
    monkeypatch.setattr(zyg, "first_arch", lambda srv: read.append(srv))
    assert zyg.partial_arch(types.SimpleNamespace(arch="sm_89", workdir=str(tmp_path))) is None
    assert read == []


def test_the_first_arch_leads_a_serve_with_extra_archs(tmp_path, monkeypatch):
    monkeypatch.setenv("KSCOPE_ZYGOTE_EXTRA_ARCHS", "sm_100a sm_120a")
    _kernel(str(tmp_path), "k", "sm_120a", 1_000)
    assert zyg.partial_arch(types.SimpleNamespace(arch="sm_89", workdir=str(tmp_path))) == "sm_120a"
