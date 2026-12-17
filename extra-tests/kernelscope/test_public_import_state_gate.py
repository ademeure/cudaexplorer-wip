"""A public serve never runs a saved state of an import as a compare's reference (or any other saved-state run): its
cubin is bytes a person uploaded. serve/patches.py public_import_state_refusal, met first in frozen_version_gate. With
fakes for the version store, so no GPU, ptxas or real import is needed."""
import os
import sys
import types
from unittest import mock

import pytest

from lineinfo_split import starting_kernels, versions
from lineinfo_split.serve import ref_stamp
from lineinfo_split.serve.run import prepare

SHA = "ab" * 32
VID = "v_" + "1" * 24
# the saved state of an import: what versions.version_descriptor writes for an artifact of origin "import"
DESC = {"id": VID, "label": "imp__vadd", "lineage": {"kind": "import"}, "hashes": {"cubin_sha256": SHA},
        "capabilities": {"source_recompilable": False}, "target": {"kernel": "imp__vadd", "arch": "sm_120a"},
        "resources": {"artifact": "imp__vadd.json"}}


@pytest.fixture(autouse=True)
def libclang():
    """The gate reads public_switch from the serve module, which imports libclang. Without libclang a stub stands in
    for these tests only, and every module imported under it is dropped afterwards, so no later test sees the stub."""
    try:
        import clang.cindex  # noqa: F401
    except ImportError:
        before = set(sys.modules)
        sys.modules["clang"] = mock.MagicMock()
        sys.modules["clang.cindex"] = sys.modules["clang"].cindex
        yield
        for name in set(sys.modules) - before:
            del sys.modules[name]
    else:
        yield

@pytest.fixture
def cfg(tmp_path, monkeypatch):
    data, work = tmp_path / "data", tmp_path / "work"
    data.mkdir()
    work.mkdir()
    uploaded = data / "uploaded.cubin"
    uploaded.write_bytes(b"\x7fELF the bytes a person uploaded")
    monkeypatch.setattr(versions, "resolve_snapshot", lambda data_dir, tok, kernel=None: (DESC, {"ok": True}))
    monkeypatch.setattr(versions, "resource_path",
                        lambda data_dir, desc, what: str(uploaded) if what == "cubin" else None)
    monkeypatch.setattr(ref_stamp, "marker_twin_why", lambda *a, **k: None)
    # raising=False: the same file runs on a tree without the gate, where it shows the hole
    monkeypatch.setattr(starting_kernels, "shipped_cubins", lambda: frozenset(), raising=False)
    return types.SimpleNamespace(data_dir=str(data), workdir=str(work), uploaded=str(uploaded))


def _reference(cfg):
    return prepare._reference_version(cfg, "my_cuda_kernel", VID, None)


def test_a_public_serve_refuses_an_imports_saved_state_as_a_reference(cfg, monkeypatch):
    """Without the gate, the reference path handed the import's uploaded cubin to the run as side 0."""
    monkeypatch.setenv("KSCOPE_PUBLIC", "1")
    got, refusal = _reference(cfg)
    assert got is None, "a public serve would run the uploaded cubin %s as the reference" % (got and got[0])
    assert refusal[0] == 403 and refusal[1]["code"] == "public_import", refusal


def test_positive_control_the_reference_runs_off_a_public_serve_and_for_a_shipped_starting_kernel(cfg, monkeypatch):
    """Off a public serve a person's own import may be a reference, as before; on one, a release starting kernel's
    own shipped cubin still may."""
    monkeypatch.delenv("KSCOPE_PUBLIC", raising=False)
    got, refusal = _reference(cfg)
    assert refusal is None and got[0] == cfg.uploaded, refusal
    monkeypatch.setenv("KSCOPE_PUBLIC", "1")
    monkeypatch.setattr(starting_kernels, "shipped_cubins", lambda: frozenset({SHA}), raising=False)
    got, refusal = _reference(cfg)
    assert refusal is None and got[0] == cfg.uploaded, refusal


def test_positive_control_an_edit_of_a_shipped_starting_kernel_goes_on_to_the_verification_gate(cfg, monkeypatch):
    """An edit of a release starting kernel (demo_triton_dsl's verified SASS edit) is not refused here: its bytes are
    made from the release's own cubin, and the verification gate after this one judges them as before."""
    monkeypatch.setenv("KSCOPE_PUBLIC", "1")
    edit = dict(DESC, id="v_" + "3" * 24, lineage={"kind": "sass-patch", "base_version_id": VID},
                hashes={"cubin_sha256": "cd" * 32})
    monkeypatch.setattr(versions, "descriptor_of", lambda data_dir, vid, kernel=None: DESC if vid == VID else None)
    monkeypatch.setattr(starting_kernels, "shipped_cubins", lambda: frozenset({SHA}), raising=False)
    from lineinfo_split.serve import patches
    assert patches.public_import_state_refusal(cfg, edit, "run") is None


def test_an_edit_made_from_an_import_is_refused_too(cfg, monkeypatch):
    """A saved state whose lineage reaches an import (an edit of one) is an import's too."""
    monkeypatch.setenv("KSCOPE_PUBLIC", "1")
    edit = dict(DESC, id="v_" + "2" * 24, lineage={"kind": "sass-patch", "base_version_id": VID})
    monkeypatch.setattr(versions, "descriptor_of", lambda data_dir, vid, kernel=None: DESC if vid == VID else None)
    from lineinfo_split.serve import patches
    refusal = patches.public_import_state_refusal(cfg, edit, "run")
    assert refusal is not None and refusal[1]["code"] == "public_import", refusal


def test_positive_control_an_ordinary_kernels_saved_state_runs_as_a_reference_on_a_public_serve(cfg, monkeypatch):
    """A saved state of a kernel that was never imported (a source build: no import in its lineage, no import record)
    still runs as a reference on a public serve, so the gate does not refuse every saved state there."""
    monkeypatch.setenv("KSCOPE_PUBLIC", "1")
    built = dict(DESC, label="my_cuda_kernel", lineage={"kind": "build"},
                 capabilities={"source_recompilable": True},
                 target={"kernel": "my_cuda_kernel", "arch": "sm_120a"},
                 resources={"artifact": "my_cuda_kernel.json"})
    monkeypatch.setattr(versions, "resolve_snapshot", lambda data_dir, tok, kernel=None: (built, {"ok": True}))
    got, refusal = _reference(cfg)
    assert refusal is None and got[0] == cfg.uploaded, refusal


def test_a_state_whose_own_cubin_is_a_shipped_one_runs(cfg, monkeypatch):
    """A state made from an import whose own bytes are a release starting kernel's cubin, by its sha256, runs as
    that kernel's cubin would. Any other state made from the import is refused."""
    monkeypatch.setenv("KSCOPE_PUBLIC", "1")
    from lineinfo_split.serve import patches
    shipped = "ef" * 32
    edit = dict(DESC, id="v_" + "5" * 24, lineage={"kind": "sass-patch", "parent_id": VID},
                hashes={"cubin_sha256": shipped})
    monkeypatch.setattr(versions, "descriptor_of", lambda data_dir, vid, kernel=None: DESC if vid == VID else None)
    assert patches.public_import_state_refusal(cfg, edit, "run")[1]["code"] == "public_import"
    monkeypatch.setattr(starting_kernels, "shipped_cubins", lambda: frozenset({shipped}), raising=False)
    assert patches.public_import_state_refusal(cfg, edit, "run") is None


@pytest.mark.parametrize("import_run, state, runs", [("1", "ours", True), ("0", "ours", False),
                                                     ("1", "uploaded", False)])
def test_with_imports_run_as_our_build_only_that_build_runs(cfg, monkeypatch, import_run, state, runs):
    """A public serve that runs imports (KSCOPE_IMPORT_RUN=1) runs each as our own ptxas build of its PTX. The saved
    state whose cubin is that build runs; the state of the uploaded cubin, or any state with the switch off, is
    refused."""
    from lineinfo_split.serve import import_ops, patches
    monkeypatch.setenv("KSCOPE_PUBLIC", "1")
    monkeypatch.setenv("KSCOPE_IMPORT_RUN", import_run)
    ours = "cd" * 32
    marker = {"cubin_sha256": ours, "ours": {"cubin_sha256": ours}}
    monkeypatch.setattr(versions, "holder_of", lambda data_dir, desc: "imp__vadd")
    monkeypatch.setattr(import_ops, "read_marker", lambda workdir, kernel: marker if kernel == "imp__vadd" else None)
    desc = dict(DESC, hashes={"cubin_sha256": ours if state == "ours" else SHA})
    refusal = patches.public_import_state_refusal(cfg, desc, "run")
    assert (refusal is None) is runs, refusal
    if not runs:
        assert refusal[1]["code"] == "public_import", refusal
