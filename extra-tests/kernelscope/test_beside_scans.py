"""A build's dependency scans start with the request, beside the compile, and only the run-entries prewarm waits
for phase A's view (docs/perf/EDIT_LOOP.md section 12).

A scan that starts after the compile cannot see a file the compile read and that is gone by the time it looks: the
file is missing from its rows, every check after it looks only at the files it names, and the memo would then map
the old cubin to an input set without the header. These tests drive the real _key_memo,
scans, finalize_memo and record checks with a compiler whose dependency list follows the files on disk."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from lineinfo_split import nvtools
from lineinfo_split.serve import buildmemo, phased, recompile_persist, recompile_phased, recompile_prepare


SOURCE = '#if __has_include("inc/optional.cuh")\n#include "inc/optional.cuh"\n#endif\n__global__ void k() {}\n'


@pytest.fixture
def kernel(tmp_path, monkeypatch):
    """A one-file build's source with a header beside it, and a compiler whose dependency list is whatever exists
    when it runs, as nvcc's is."""
    src = tmp_path / "work" / "k.cu"
    header = src.parent / "inc" / "optional.cuh"
    header.parent.mkdir(parents=True)
    src.write_text(SOURCE)
    header.write_text("#define SCALE 3\n")
    ran = []

    def listed():
        ran.append(time.monotonic())
        return [str(src)] + ([str(header)] if header.exists() else [])
    monkeypatch.setattr(nvtools, "scan_dependencies", lambda *a, **kw: listed())
    monkeypatch.setattr(nvtools, "device_dependencies", lambda *a, **kw: (listed(), ""))
    monkeypatch.setattr(buildmemo, "toolchain_identified", lambda: (True, ""))
    monkeypatch.setattr(buildmemo, "build_material", lambda **kw: dict(kw))
    monkeypatch.setattr(buildmemo, "memo_key", lambda material: "key")
    time.sleep(0.05)            # the files predate the request, as a header saved before the edit does
    return SimpleNamespace(src=src, header=header, ran=ran, workdir=tmp_path / "data")


def _phased_prep(src, monkeypatch, tmp_path):
    """prep as prepare_build leaves it for a phased one-file request, up to the memo key."""
    monkeypatch.setattr(recompile_prepare.nvrtc_path, "begin_build", lambda path: None)
    monkeypatch.setattr(recompile_prepare.nvrtc_path, "memo_identity", lambda choice, arch: None)
    prep = {"name": "k", "arch": "sm_89", "src_path": str(src), "tree_form": False, "project_root": None,
            "relpaths": None, "main_rel": None, "nvcc_flags": [], "scan_nvcc_flags": [], "includes_abs": [],
            "defines": None, "include_dirs": [], "verify_mode": "full", "library_depth": 0, "posted_tree": None,
            "build_kw": {"lineinfo_mode": None, "lineinfo_files": None, "split_salvage": None, "split_focus": None,
                         "verify_kernels": None, "split_builtins": None}}
    return prep


def test_a_header_removed_during_phase_a_refuses_the_memo_and_the_beside_record(kernel, monkeypatch, tmp_path):
    cfg = SimpleNamespace(workdir=str(kernel.workdir), data_dir=str(kernel.workdir))
    prep = _phased_prep(kernel.src, monkeypatch, tmp_path)
    recompile_prepare._key_memo(cfg, prep, time.time())
    assert prep["deps_async"] is not None and prep.get("beside_scan") is not None    # a fresh source's two scans
    time.sleep(0.4)             # both compiles read the header while phase A runs
    assert len(kernel.ran) == 2, "a dependency scan waited instead of starting with the request"
    kernel.header.unlink()      # and it is removed before phase A's view is out
    recompile_prepare.finalize_memo(prep)
    assert [r[0] for r in prep["deps"]] == ["inc/optional.cuh", "k.cu"]
    # the record step's check (recompile_persist._record_memo) refuses the mapping, so no later build reuses it
    assert "inc/optional.cuh" in buildmemo.inputs_moved(prep["deps"], prep["deps_root"])
    beside, why = recompile_persist._files_beside(prep)
    assert beside is None and "inc/optional.cuh" in why and "was removed" in why


def _prep(name="k"):
    return {"name": name, "entries_held": True, "supersede_seq": 0}


def test_the_held_prewarm_starts_once(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(recompile_phased, "_prewarm_entries", lambda prep: ran.append(prep["name"]))
    cfg = SimpleNamespace(workdir=str(tmp_path))
    prep = _prep()
    recompile_phased.start_held_prewarm(prep, cfg)
    recompile_phased.start_held_prewarm(prep, cfg)
    assert ran == ["k"]
    # a build whose phase A never launched (a memo hit, a refusal) held no prewarm
    recompile_phased.start_held_prewarm(dict(_prep(), entries_held=False), cfg)
    recompile_phased.start_held_prewarm({"name": "x"}, cfg)
    recompile_phased.start_held_prewarm(None, cfg)
    assert ran == ["k"]


def test_a_superseded_build_starts_no_prewarm(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(recompile_phased, "_prewarm_entries", lambda prep: ran.append(prep["name"]))
    cfg = SimpleNamespace(workdir=str(tmp_path))
    phased.mark_supersede(cfg.workdir, "k")
    recompile_phased.start_held_prewarm(_prep(), cfg)
    assert ran == []


def test_the_switch_starts_the_prewarm_with_the_build(monkeypatch):
    monkeypatch.delenv("KSCOPE_BESIDE_AFTER_A", raising=False)
    assert recompile_phased._prewarm_after_view()
    monkeypatch.setenv("KSCOPE_BESIDE_AFTER_A", "0")
    assert not recompile_phased._prewarm_after_view()


def test_impl_digest_is_read_once_in_a_sealed_image(monkeypatch):
    calls = []
    real = buildmemo._impl_digest_now
    monkeypatch.setattr(buildmemo, "_impl_digest_now", lambda: calls.append(1) or real())
    monkeypatch.setattr(buildmemo, "_IMPL_SEALED", [])
    monkeypatch.delenv("KBOX_IDENTITY_WATCH", raising=False)
    first = buildmemo.impl_digest()
    assert buildmemo.impl_digest() == first and len(calls) == 2
    monkeypatch.setenv("KBOX_IDENTITY_WATCH", "sealed")
    assert buildmemo.impl_digest() == first and buildmemo.impl_digest() == first and len(calls) == 3
