"""The oracle gate inside KernelScope's gate_listing: a caller's whole-cubin pass that refused the bytes, or could
not run, is never overridden in the same gate call by a word-mode acceptance, a rendering or a listing the door
already holds, and an nvdisasm that ran out of memory judged nothing (GateNotRun), so no caller records the bytes as
failed. The last tests go through the real door (its memo, store, producers and answer kinds), with only nvdisasm's
run faked and counted."""
from __future__ import annotations

import hashlib

import pytest

from kerneltools.sassedit import ctrl_delta, edit_cli
from rsi_core import nvdisasm as nvd
from rsi_core import serve_mode
from rsi_core.nvdisasm import daemon, nvbinary, store

DATA = b"\x7fELF" + bytes(range(60)) * 4


@pytest.fixture
def own_pass(monkeypatch):
    """The own pass's world: a known binary, a variant the word rule would accept, and the -g -hex run a test sets."""
    seen = {"accepts": 0, "makes": [], "cached": [], "error": None, "words_accept": True}

    def disasm(data, *flags, timeout=None, make=None, cache=True):
        seen["makes"].append(make)
        seen["cached"].append(cache)
        if seen["error"] is not None:
            raise seen["error"]
        return "LISTING"
    monkeypatch.setattr(nvd, "identity_key", lambda: ("tag", "binary"))
    monkeypatch.setattr(nvd, "disasm", disasm)
    monkeypatch.setattr(nvd, "kept_listing", lambda: False)
    monkeypatch.setattr(ctrl_delta, "judge", lambda data, ruler: (lambda tag, digest: "RENDERED", lambda text: None))
    monkeypatch.setattr(ctrl_delta, "accepts",
                        lambda data, binary: seen.__setitem__("accepts", seen["accepts"] + 1) or seen["words_accept"])
    return seen


@pytest.mark.parametrize("error", [nvd.Error("nvdisasm -g -hex failed", tag="error-lines", stderr="nvdisasm error"),
                                   nvd.Error("nvdisasm -g -hex timed out", tag="run-timeout")])
def test_a_failed_whole_pass_is_never_overridden_by_word_readings(own_pass, error):
    own_pass["error"] = error
    with edit_cli.gate_listing(lambda src: False):          # the caller's -gi -hex pass refused or could not run
        bad = edit_cli.oracle_gate(DATA)
    assert bad and own_pass["accepts"] == 0 and own_pass["makes"] == [None] and own_pass["cached"] == [False]
    assert isinstance(bad, edit_cli.GateNotRun) == (error.tag == "run-timeout")


def test_kernelboxs_own_gate_keeps_its_word_rule(own_pass):
    """With no caller's listing, KernelBox's gate accepts an instruction variant by its words, as in the release before."""
    assert edit_cli.oracle_gate(DATA) is None and own_pass["accepts"] == 1 and own_pass["makes"] == []


def test_an_allocation_failure_judged_nothing(own_pass):
    own_pass["words_accept"] = False                            # so the -g -hex run judges, with or without a caller
    own_pass["error"] = nvd.Error("nvdisasm -g -hex failed (rc=1)", tag="exit", returncode=1,
                                  stderr="nvdisasm fatal : Memory allocation failure")
    with edit_cli.gate_listing(lambda src: False):
        bad = edit_cli.oracle_gate(DATA)
    assert isinstance(bad, edit_cli.GateNotRun) and "Memory allocation failure" in bad
    own_pass["error"] = nvd.Error("nvdisasm -g -hex failed (rc=1)", tag="exit", returncode=1,
                                  stderr="nvdisasm error : Unrecognized operation")
    with edit_cli.gate_listing(lambda src: False):
        bad = edit_cli.oracle_gate(DATA)
    assert bad and not isinstance(bad, edit_cli.GateNotRun)     # a real rejection stays one


def test_a_gate_that_judged_nothing_never_says_nvdisasm_rejected(monkeypatch, tmp_path):
    from kerneltools.sassedit import verdict
    said = []
    monkeypatch.setattr(edit_cli, "oracle_gate", lambda tmp: edit_cli.GateNotRun("nvdisasm timed out"))
    monkeypatch.setattr(edit_cli._session, "refuse", lambda words, **kw: said.append(words))
    monkeypatch.setattr(verdict, "text_sections", lambda data: [])
    monkeypatch.setattr(verdict, "write_cubin", lambda out, data, gate=None, **kw: gate(str(tmp_path / "x")))
    assert edit_cli.gated_write(str(tmp_path / "out.cubin"), DATA) == "nvdisasm timed out"
    assert said and said[0].startswith("error: the oracle gate could not judge") and "rejects" not in said[0]
    assert edit_cli.gate_refusal_words("nvdisasm error : bad") == "nvdisasm rejects the patched encoding"


STALL, REFUSED = "A STALL-ONLY RENDERING\n", "nvdisasm error : Unrecognized operation at address 0x0010"


@pytest.fixture
def door(tmp_path, monkeypatch):
    """The real listing door over a fake nvdisasm run, which refuses DATA and counts every run."""
    ident = nvbinary.Identity("/fake/nvdisasm", "Build cuda_13.5", "cd" * 32, "tag", "banner")
    monkeypatch.setattr(nvbinary, "_refuse_if_off", lambda: None)
    monkeypatch.setattr(nvbinary, "path", lambda exe=None: ident.path)
    monkeypatch.setattr(nvbinary, "_identity", lambda exe=None: (("st",), ident))
    monkeypatch.setattr(nvbinary, "_same_binary", lambda st_key, p: True)
    monkeypatch.setattr(nvd, "identity_key", lambda exe=None: ("tag", ("st",)))
    monkeypatch.setattr(daemon, "_warm_mode", lambda binp: None)
    monkeypatch.setenv("NVDISASM_CACHE_DB", str(tmp_path / "door.sqlite"))
    monkeypatch.setattr(store, "cache_on", lambda: True)
    monkeypatch.setattr(nvd, "cache_on", lambda: True)
    monkeypatch.setattr(serve_mode, "process_memos", lambda: True)
    monkeypatch.setattr(store, "_memo", serve_mode.LastUse(lock=lambda: store._lock))
    runs = []

    def run_bytes(binp, flags, data, warm, run, ready_only=False):
        runs.append((hashlib.sha256(data).hexdigest()[:8], tuple(flags)))
        raise nvbinary.Error("nvdisasm -g -hex printed error lines", tag="error-lines", stderr=REFUSED)
    monkeypatch.setattr(daemon, "_run_bytes", run_bytes)
    return runs


def test_a_listing_the_door_holds_never_answers_the_pass_after_a_refusal(door):
    """An earlier gate's producer filed a stall-only rendering of DATA's -g -hex listing in the door. When the
    caller's whole pass then refuses DATA, the gate's own pass is nvdisasm's run, which refuses it too."""
    assert nvd.disasm(DATA, "-g", "-hex", make=lambda tag, digest: STALL) == STALL
    assert nvd.answered_by() == "made" and door == []
    assert nvd.disasm(DATA, "-g", "-hex") == STALL and door == []      # what the cached fallback read
    with edit_cli.gate_listing(lambda src: False):
        bad = edit_cli.oracle_gate(DATA)
    assert bad and "0x0010" in bad and not isinstance(bad, edit_cli.GateNotRun)
    assert door == [(hashlib.sha256(DATA).hexdigest()[:8], ("-g", "-hex"))]     # nvdisasm itself ran


def test_kernelboxs_own_gate_still_reads_the_door(door):
    """With no caller's pass, KernelBox's gate asks the door as before, so its listings still serve later readers."""
    assert nvd.disasm(DATA, "-g", "-hex", make=lambda tag, digest: STALL) == STALL
    assert edit_cli.oracle_gate(DATA) is None and door == []


def test_a_resize_whose_gate_judged_nothing_never_says_nvdisasm_rejected(monkeypatch):
    """A resize whose fresh oracle check could not run (GateNotRun) refuses with words that say nothing was judged."""
    import contextlib
    from kerneltools.sassedit import resize, service
    monkeypatch.setattr(resize, "resize_cubin", lambda *a, **k: (b"new", {}))
    monkeypatch.setattr(edit_cli, "gated_by", lambda fact, data: False)
    monkeypatch.setattr(edit_cli, "oracle_gate_bytes", lambda data: edit_cli.GateNotRun("Memory allocation failure"))
    with pytest.raises(ValueError) as refused:
        service.resize(DATA, "k", 0, "NOP", None, None, None, None, None, None, None, lock=contextlib.nullcontext())
    assert str(refused.value).startswith("the oracle gate could not judge the resized encoding")
    assert edit_cli.gate_refusal_words("nvdisasm error : bad", "edited") == "nvdisasm rejects the edited encoding"
