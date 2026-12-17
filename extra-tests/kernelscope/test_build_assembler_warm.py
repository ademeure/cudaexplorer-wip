"""A build with __sass__ blocks starts the inline-SASS engine's assembler server beside its compile
(serve/recompile_prepare.py:_start_assembler_beside): once per worker and arch, only for real blocks once every
check of the pre-pass passed, and never where warm-ups are off or the box is busy."""


def _assembler_starts(monkeypatch):
    from lineinfo_split.serve import background_work, op_worker
    from lineinfo_split.serve import recompile_prepare as rp
    started = []
    monkeypatch.setattr(background_work, "start_warm_up", lambda name, fn, *a: started.append(a))
    monkeypatch.delenv("KERNELSCOPE_NO_PREWARM", raising=False)
    monkeypatch.setattr(op_worker, "_box_busy", lambda: False)
    if hasattr(rp, "_ASSEMBLER_BESIDE"):
        monkeypatch.setattr(rp, "_ASSEMBLER_BESIDE", set())
    return rp, started


def test_repeated_builds_start_one_assembler_warm_up(monkeypatch):
    """Each build started another thread, which a silent server left waiting, blocking teardown."""
    rp, started = _assembler_starts(monkeypatch)
    for _ in range(4):
        rp._start_assembler_beside("sm_120a")
    assert started == [("sm_120a",)]


def test_no_assembler_warm_up_where_warm_ups_are_off(monkeypatch):
    """The warm-up ignored KERNELSCOPE_NO_PREWARM and the busy box."""
    rp, started = _assembler_starts(monkeypatch)
    from lineinfo_split.serve import op_worker
    monkeypatch.setenv("KERNELSCOPE_NO_PREWARM", "1")
    rp._start_assembler_beside("sm_120a")
    monkeypatch.delenv("KERNELSCOPE_NO_PREWARM")
    monkeypatch.setattr(op_worker, "_box_busy", lambda: True)
    rp._start_assembler_beside("sm_120a")
    assert started == []


def test_a_build_without_blocks_starts_no_assembler(tmp_path, monkeypatch):
    """A source with __sass__ only in a comment gave a pre-pass result with zero blocks, and the build
    still started an assembler, before its include and staleness checks."""
    rp, started = _assembler_starts(monkeypatch)
    from lineinfo_split.serve import inline_sass_build
    src = tmp_path / "k.cu"
    src.write_text("// __sass__ in a comment only\n")
    monkeypatch.setattr(inline_sass_build, "inline_sass_prepass",
                        lambda *a, **k: ({"blocks": 0, "manifests": [{}]}, None))
    monkeypatch.setattr(rp, "_stale_prepass", lambda *a, **k: None)
    prep = {"src_path": str(src), "main_rel": "k.cu", "tree_form": False, "project_root": str(tmp_path),
            "relpaths": [], "arch": "sm_120a", "name": "k", "include_dirs": []}
    assert rp._prepass(None, prep, {}) is None
    assert started == []
