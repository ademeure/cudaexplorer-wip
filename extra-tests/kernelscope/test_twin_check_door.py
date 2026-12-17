"""The twin check runs nvdisasm itself, through the real listing door, and dies with the build that started it.

Only nvdisasm's actual run is fed in here (daemon._run_bytes, which counts each run and honours the caller's cancel);
the door's memo, its SQLite store, its producers and its answer kinds are the real ones. A stall-only listing that a
producer made and the door filed under the same key as a run must never pass for nvdisasm's own answer to a check,
a cancelled build must start no check, and a build's end must stop the checks it started."""
from __future__ import annotations

import contextlib
import hashlib
import threading
import time

import pytest

from lineinfo_split import nvtools, nvtools_disasm, pipeline, twin_listing
from rsi_core import nvdisasm as nvd
from rsi_core import serve_mode
from rsi_core.nvdisasm import admission, daemon, nvbinary, store

ORIGINAL, RENDERED, REAL, STALL = "ORIGINAL -gi -hex\n", "RENDERED\n", "NVDISASM'S OWN\n", "STALL-ONLY RENDERING\n"
GI_HEX = ("-gi", "-hex")


@pytest.fixture
def door(tmp_path, monkeypatch):
    """A declared twin pair and the real door over a fake nvdisasm run: the original lists as ORIGINAL, the split
    as REAL. ``block`` makes the split's run wait until its caller is cancelled."""
    oc, sc = tmp_path / "orig.cubin", tmp_path / "split.cubin"
    oc.write_bytes(b"\x7fELF original")
    sc.write_bytes(b"\x7fELF split")
    o, s = oc.read_bytes(), sc.read_bytes()
    ident = nvbinary.Identity("/fake/nvdisasm", "Build cuda_13.5", "cd" * 32, "tag", "banner")
    monkeypatch.setattr(nvbinary, "_refuse_if_off", lambda: None)
    monkeypatch.setattr(nvbinary, "path", lambda exe=None: ident.path)
    monkeypatch.setattr(nvbinary, "_identity", lambda exe=None: (("st",), ident))
    monkeypatch.setattr(nvbinary, "_same_binary", lambda st_key, p: True)
    monkeypatch.setattr(daemon, "_warm_mode", lambda binp: None)
    monkeypatch.setenv("NVDISASM_CACHE_DB", str(tmp_path / "door.sqlite"))
    monkeypatch.setattr(store, "cache_on", lambda: True)
    monkeypatch.setattr(nvd, "cache_on", lambda: True)
    monkeypatch.setattr(serve_mode, "process_memos", lambda: True)
    monkeypatch.setattr(store, "_memo", serve_mode.LastUse(lock=lambda: store._lock))
    runs, block = [], threading.Event()

    def run_bytes(binp, flags, data, warm, run, ready_only=False):
        cancel = admission.cancel_event()
        while data == s and block.is_set() and not (cancel is not None and cancel.is_set()):
            time.sleep(0.01)
        if cancel is not None and cancel.is_set():
            raise nvbinary.Cancelled("cancelled")
        runs.append((data, tuple(flags)))
        return (REAL if data == s else ORIGINAL),
    monkeypatch.setattr(daemon, "_run_bytes", run_bytes)
    sha = lambda b: hashlib.sha256(b).hexdigest()       # noqa: E731
    for name in ("_DERIVED", "_TWINS", "_TWIN_CHECKS", "_PARSED"):
        monkeypatch.setattr(nvtools, name, type(getattr(nvtools, name))())
    nvtools._TWINS[sha(o)] = ("original", str(sc), sha(s))
    nvtools._TWINS[sha(s)] = ("split", str(oc), sha(o))
    monkeypatch.setattr(twin_listing, "render_listing", lambda listing, a, b: RENDERED if listing == ORIGINAL else None)
    monkeypatch.setattr(nvtools_disasm, "_spare_cpus", lambda: False)
    assert nvd.disasm(o, *GI_HEX) == ORIGINAL          # the warm-up's pass of the original, which the door keeps
    return {"oc": str(oc), "sc": str(sc), "split": s, "runs": runs, "block": block}


def _split_runs(door):
    return [r for r in door["runs"] if r == (door["split"], GI_HEX)]


def test_a_listing_a_producer_made_never_answers_the_check(door, monkeypatch):
    # the split has a sibling that differs in scheduling bits alone, so the door's producer can render a stall-only
    # listing of it, which the door would file as it files a run
    split = door["split"]
    monkeypatch.setattr(nvtools_disasm, "_ctrl_maker",
                        lambda cubin, ask, data: (lambda tag, digest: STALL) if data == split else None)
    with nvtools.provisional_twin_listings():
        assert nvtools.nvdisasm_raw(door["sc"], GI_HEX) == RENDERED
    reports = nvtools.settle_twin_listings(door["sc"])
    assert len(_split_runs(door)) == 1, "the check took an answer nvdisasm did not run"
    assert nvtools.nvdisasm_raw(door["sc"], GI_HEX) == REAL
    assert len(reports) == 1 and "differed from nvdisasm's own" in reports[0]


def test_a_cancelled_build_starts_no_check_when_it_lists_its_pair(door, monkeypatch):
    with nvtools.provisional_twin_listings():
        nvtools.nvdisasm_raw(door["sc"], GI_HEX)
    monkeypatch.setattr(nvtools, "declare_twins", lambda oc, sc: True)
    with contextlib.suppress(Exception):
        pipeline._disassemble_pair(door["oc"], door["sc"], cancel=lambda: True)
    time.sleep(0.2)
    assert _split_runs(door) == [], "a check ran for a build that was already cancelled"


def test_a_build_s_end_stops_the_checks_it_started(door):
    door["block"].set()                                 # the split's run lasts until it is cancelled
    t = time.monotonic()
    with nvtools.owned_twin_checks():
        with nvtools.provisional_twin_listings():
            nvtools.nvdisasm_raw(door["sc"], GI_HEX)
        nvtools.start_twin_checks(door["sc"])
        time.sleep(0.1)
    assert time.monotonic() - t < 3.0, "the build's end waited out its check"
    alive = [th for th in threading.enumerate() if th.name == nvtools.TWIN_CHECK_THREAD]
    assert not alive, "a twin check ran on after its build"
    door["block"].clear()                               # a later reader runs the check again, to its end
    assert nvtools.nvdisasm_raw(door["sc"], GI_HEX) == REAL
