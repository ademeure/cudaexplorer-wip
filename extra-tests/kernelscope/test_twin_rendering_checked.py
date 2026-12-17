"""A twin's -gi -hex listing rendered from the other twin's is checked by nvdisasm's own pass before it is final.

twin_listing.render_listing follows printing rules learned from nvdisasm's output, which is no proof from the bytes,
so only a build's first view, which the page shows as pending, may read a rendering that nvdisasm has not checked.
Every other reader (the final artifact, the save, a later op) waits for nvdisasm's own pass of the rendered cubin, a
difference replaces the rendering and is reported, and the door's store gets nvdisasm's listing, never the rendering.
Here a renderer and an nvdisasm that disagree are injected into the real publication path: the twin table, the derived listings and the door's answers."""
from __future__ import annotations

import hashlib

import pytest

from lineinfo_split import nvtools, nvtools_disasm, twin_listing
from rsi_core import nvdisasm as nvd

ORIGINAL, RENDERED, REAL = "ORIGINAL -gi -hex\n", "RENDERED\n", "NVDISASM'S OWN\n"
GI_HEX = ("-gi", "-hex")


@pytest.fixture
def twins(tmp_path, monkeypatch):
    """A declared twin pair in the process's own tables, whose original's -gi -hex listing the door holds, a
    renderer that answers RENDERED and an nvdisasm whose own pass of the split answers REAL."""
    oc, sc = tmp_path / "orig.cubin", tmp_path / "split.cubin"
    oc.write_bytes(b"\x7fELF original")
    sc.write_bytes(b"\x7fELF split")
    o, s = oc.read_bytes(), sc.read_bytes()
    sha = lambda b: hashlib.sha256(b).hexdigest()       # noqa: E731
    monkeypatch.setattr(nvtools, "_scope", lambda: nvtools._PROCESS)
    monkeypatch.setattr(nvd, "identity", lambda exe=None: nvd.Identity("/fake/nvdisasm", "v", "0" * 64, "tag", ""))
    for name in ("_DERIVED", "_TWINS"):
        monkeypatch.setattr(nvtools, name, type(getattr(nvtools, name))())
    monkeypatch.setattr(nvtools, "_TWIN_CHECKS", type(nvtools._TWIN_CHECKS)())
    nvtools._TWINS[sha(o)] = ("original", str(sc), sha(s))
    nvtools._TWINS[sha(s)] = ("split", str(oc), sha(o))
    monkeypatch.setattr(twin_listing, "render_listing", lambda listing, a, b: RENDERED if listing == ORIGINAL else None)
    runs, stored = [], {o: ORIGINAL}        # the door holds the original's listing, which the warm-up ran

    def door(src, *flags, exe=None, make=None, **kw):
        data = src if isinstance(src, bytes) else open(src, "rb").read()
        if make is not None and (text := make("tag", hashlib.sha256(data).digest())) is not None:
            stored[data] = text                 # a producer's answer is filed as nvdisasm's own
            return nvd.Outcome(text)
        runs.append(data)
        stored[data] = REAL if data == s else ORIGINAL
        return nvd.Outcome(stored[data])
    monkeypatch.setattr(nvd, "disasm", door)
    monkeypatch.setattr(nvd, "stored", lambda data, *flags, **kw: stored.get(data) if flags == GI_HEX else None)
    monkeypatch.setattr(nvd, "cache_on", lambda: True)
    monkeypatch.setattr(nvd, "answered_by", lambda: "run")
    # a box of two CPUs, where the check waits for the first view to be out, so the view's read is the rendering
    monkeypatch.setattr(nvtools_disasm, "_spare_cpus", lambda: False)
    return {"sc": str(sc), "split": s, "runs": runs, "stored": stored}


def _provisional():
    return nvtools.provisional_twin_listings()


def test_only_the_first_view_reads_an_unchecked_rendering_and_a_difference_replaces_it(twins, capfd):
    # the first view, which the page shows as pending, may show the rendering
    with _provisional():
        assert _listing(twins["sc"]) == RENDERED
    # the final artifact: nvdisasm's own pass of the split ran, and its listing replaced the rendering
    assert _listing(twins["sc"]) == REAL
    assert twins["runs"] == [twins["split"]]
    assert twins["stored"].get(twins["split"]) == REAL, "the door's store holds something else than nvdisasm's own"
    reports = nvtools.settle_twin_listings(twins["sc"])
    assert len(reports) == 1 and "differed from nvdisasm's own" in reports[0]
    assert "[twin]" in capfd.readouterr().err
    assert _listing(twins["sc"]) == REAL and twins["runs"] == [twins["split"]]     # kept, not run again


def test_a_rendering_nvdisasm_agrees_with_is_kept_and_costs_one_pass(twins, monkeypatch):
    monkeypatch.setattr(twin_listing, "render_listing", lambda listing, a, b: REAL if listing == ORIGINAL else None)
    with _provisional():
        assert _listing(twins["sc"]) == REAL
    nvtools.start_twin_checks(twins["sc"])
    assert nvtools.settle_twin_listings(twins["sc"]) == []
    assert _listing(twins["sc"]) == REAL and twins["runs"] == [twins["split"]]


def test_a_failed_check_leaves_the_rendering_unread(twins, monkeypatch):
    real_door = nvd.disasm

    def failing(src, *flags, **kw):
        if (src if isinstance(src, bytes) else open(src, "rb").read()) == twins["split"]:
            return nvd.Outcome(None, "exit:1", "nvdisasm said no", 1)
        return real_door(src, *flags, **kw)
    monkeypatch.setattr(nvd, "disasm", failing)
    with _provisional():
        assert _listing(twins["sc"]) == RENDERED
    with pytest.raises(nvtools.DisasmError):
        _listing(twins["sc"])                   # the reader's own pass fails as nvdisasm's, never the rendering
    reports = nvtools.settle_twin_listings(twins["sc"])
    assert len(reports) == 1 and "was not used" in reports[0]


def _listing(cubin):
    """The split's -gi -hex listing as every reader asks for it."""
    return nvtools.nvdisasm_raw(cubin, GI_HEX)


def test_with_spare_cpus_the_check_starts_as_the_rendering_is_made(twins, monkeypatch):
    monkeypatch.setattr(nvtools_disasm, "_spare_cpus", lambda: True)
    with _provisional():
        _listing(twins["sc"])
    nvtools.settle_twin_listings(twins["sc"])   # waits for that check, starts none
    assert twins["runs"] == [twins["split"]]


def test_a_check_a_stopped_op_ended_runs_again_for_the_next_reader(twins, monkeypatch):
    real_door, stopped = nvd.disasm, [True]

    def cancelled(src, *flags, **kw):
        if stopped[0] and (src if isinstance(src, bytes) else open(src, "rb").read()) == twins["split"]:
            return nvd.Outcome(None, "timeout", "", None)
        return real_door(src, *flags, **kw)
    monkeypatch.setattr(nvd, "disasm", cancelled)
    monkeypatch.setattr(nvtools_disasm, "_op_stopped", lambda: stopped[0])
    with _provisional():
        assert _listing(twins["sc"]) == RENDERED
    assert nvtools.settle_twin_listings(twins["sc"]) == []      # the stopped op waits for nothing and says nothing
    stopped[0] = False                                           # a later op reads the listing
    assert _listing(twins["sc"]) == REAL and twins["runs"] == [twins["split"]]


@pytest.fixture
def parsed(monkeypatch):
    """A parser whose rows name the listing they came from, and a row copy that keeps them."""
    monkeypatch.setattr(nvtools, "parse_disasm", lambda text, **kw: [text])
    monkeypatch.setattr(nvtools_disasm, "_row_copy", lambda row: row)
    monkeypatch.delenv("KSCOPE_RECORDS_MEMO", raising=False)
    monkeypatch.setattr(nvtools, "_PARSED", type(nvtools._PARSED)())


def _rows(cubin):
    """The split's parsed -gi -hex rows as the first view and the final artifact ask for them."""
    return nvtools.disasm(cubin, include_labels=True, encodings=True, inline_info=True)


@pytest.mark.parametrize("batch", [False, True], ids=["process cache", "batch cache"])
def test_the_parsed_rows_of_an_unchecked_rendering_are_never_kept(twins, parsed, monkeypatch, batch):
    if batch:
        from rsi_core import serve_mode
        memos = {}
        monkeypatch.setattr(serve_mode, "process_memos", lambda: False)
        monkeypatch.setattr(serve_mode, "memo", lambda name, default=None: memos.setdefault(name, {}))
        monkeypatch.setattr(nvtools_disasm, "_scope", lambda: nvtools._PROCESS)
    with _provisional():
        assert _rows(twins["sc"]) == [RENDERED]
    assert _rows(twins["sc"]) == [REAL]             # the final artifact's rows are nvdisasm's own


def test_a_failed_check_leaves_no_parsed_rows_of_the_rendering(twins, parsed, monkeypatch):
    real_door = nvd.disasm

    def failing(src, *flags, **kw):
        if (src if isinstance(src, bytes) else open(src, "rb").read()) == twins["split"]:
            return nvd.Outcome(None, "exit:1", "nvdisasm said no", 1)
        return real_door(src, *flags, **kw)
    monkeypatch.setattr(nvd, "disasm", failing)
    with _provisional():
        assert _rows(twins["sc"]) == [RENDERED]
    with pytest.raises(nvtools.DisasmError):
        _rows(twins["sc"])


def test_a_build_joins_the_checks_it_started(twins, monkeypatch):
    real_door, threads = nvd.disasm, []

    def slow(src, *flags, **kw):
        threads.append(__import__("threading").current_thread())
        __import__("time").sleep(0.3)
        return real_door(src, *flags, **kw)
    monkeypatch.setattr(nvd, "disasm", slow)
    with nvtools.owned_twin_checks():
        with _provisional():
            _listing(twins["sc"])
        nvtools.start_twin_checks(twins["sc"])
    assert threads and not any(t.is_alive() for t in threads), "a twin check ran on after its build"


def test_a_stopped_caller_starts_no_check(twins, monkeypatch):
    with _provisional():
        _listing(twins["sc"])
    monkeypatch.setattr(nvtools_disasm, "_op_stopped", lambda: True)
    assert nvtools.settle_twin_listings(twins["sc"]) == []
    nvtools.start_twin_checks(twins["sc"])
    assert twins["runs"] == [], "a check started for an op that had stopped"


def test_an_unforeseen_error_in_the_check_is_a_failed_check(twins, monkeypatch):
    def full(*a, **kw):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(nvtools, "bounded_pass", full)
    monkeypatch.setattr(nvtools_disasm, "_ADMISSION_WAIT_S", 0.0)
    monkeypatch.setenv("KSCOPE_NVDISASM_TIMEOUT_S", "2")
    with _provisional():
        _listing(twins["sc"])
    t = __import__("time").monotonic()
    reports = nvtools.settle_twin_listings(twins["sc"])
    assert __import__("time").monotonic() - t < 1.5
    assert len(reports) == 1 and "No space left on device" in reports[0]


def test_the_pass_count_tells_an_unchecked_rendering_from_a_checked_listing(twins, monkeypatch):
    counted = []
    monkeypatch.setattr(nvtools_disasm, "_note_pass", lambda flags, how, gen, total=None: counted.append(how))
    with _provisional():
        _listing(twins["sc"])
    _listing(twins["sc"])
    assert counted[0] == "rendered" and "checked" in counted[1:], counted
