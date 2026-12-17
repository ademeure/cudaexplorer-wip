"""An inline SASS patch that changes an instruction without changing the cubin's length: its -gi -hex listing can be
rendered from the cubin before it and one word-mode call (kerneltools ctrl_delta.render_variant). The oracle gate
only compares such a rendering with nvdisasm's own whole-cubin pass, which decides
(lineinfo_split.nvtools_disasm.lists_clean). These tests hold the row placement, hold that the gate's verdict is
always that pass, and compare renderings with nvdisasm's own listings where nvcc and nvdisasm are installed."""
from __future__ import annotations

import hashlib
import os
import random
import shutil
import subprocess
import sys
import threading
import types

import pytest

from kerneltools.sassedit import ctrl_delta as cd, edit_cli
from lineinfo_split import nvtools_disasm as nvdis
from rsi_core import ctrl, nvdisasm as nvd


def _row(addr, text, low, high, col=72, lead="        ", at=27):
    head = f"{lead}/*{addr:04x}*/"
    head += " " * (at - len(head)) + text
    return [head + " " * (col - len(head)) + "/* 0x%016x */" % low, " " * col + "/* 0x%016x */" % high]


def _listing(rows):
    lines = ["\t.section\t.text.k,\"ax\",@progbits"]
    for addr, text, word in rows:
        lines += _row(addr, text, word & (1 << 64) - 1, word >> 64)
    return "\n".join(lines + [""])


OLD = (2 << 64) | 1
NEW = (6 << 64) | 5
ROWS = [(0x00, "IADD3 R1, R2, R3, RZ ;", OLD),
        (0x10, "IMAD.WIDE.U32 R10, R11, c[0x0][0x210], R12 ;", (4 << 64) | 3),
        (0x20, "EXIT ;", (8 << 64) | 7)]


def test_a_changed_row_takes_the_new_text_at_the_old_column_and_both_new_halves():
    text = _listing(ROWS)
    got = cd._place(text, [(".text.k", 0, OLD, NEW)], [((20, "IADD3 R1, R2, R3, RZ ;"), (20, "IADD3 R9, R2, R3, RZ ;"))])
    assert got == _listing([(0x00, "IADD3 R9, R2, R3, RZ ;", NEW)] + ROWS[1:])


def test_a_new_predicate_moves_the_text_as_far_as_word_mode_moved_it():
    text = _listing(ROWS)
    got = cd._place(text, [(".text.k", 0, OLD, NEW)],
                    [((20, "IADD3 R1, R2, R3, RZ ;"), (16, "@P0 IADD3 R1, R2, R3, RZ ;"))])
    want = _listing(ROWS).split("\n")
    want[1:3] = _row(0, "@P0 IADD3 R1, R2, R3, RZ ;", 5, 6, at=23)
    assert got == "\n".join(want)


@pytest.mark.parametrize("readings, pairs", [
    # word mode's old row is not the listing's: its formatting cannot be trusted for the new one
    ([((20, "IADD3 R1, R2, R3, RZ;"), (20, "IADD3 R9, R2, R3, RZ ;"))], [(".text.k", 0, OLD, NEW)]),
    # the old word is not the one the listing holds there
    ([((20, "IADD3 R1, R2, R3, RZ ;"), (20, "IADD3 R9, R2, R3, RZ ;"))], [(".text.k", 0, OLD + 1, NEW)]),
    # the new row would be the longest, which moves every hex comment
    ([((20, "IADD3 R1, R2, R3, RZ ;"), (20, "IMAD.WIDE.U32 R10, R11, c[0x0][0x210], R12, R13 ;"))],
     [(".text.k", 0, OLD, NEW)]),
    # no row at that offset
    ([((20, "IADD3 R1, R2, R3, RZ ;"), (20, "IADD3 R9, R2, R3, RZ ;"))], [(".text.k", 0x40, OLD, NEW)]),
])
def test_a_row_that_cannot_be_placed_exactly_renders_nothing(readings, pairs):
    assert cd._place(_listing(ROWS), pairs, readings) is None


def test_the_longest_row_changing_renders_nothing():
    old = ROWS[1][2]
    got = cd._place(_listing(ROWS), [(".text.k", 0x10, old, NEW)],
                    [((20, ROWS[1][1]), (20, "IADD3 R1, R2, R3, RZ ;"))])
    assert got is None


# ---- the oracle gate's verdict is nvdisasm's own pass, whatever a rendering says ----------------------------

DATA = b"\x7fELF" + bytes(range(60)) * 4


class _Gate:
    """lists_clean's world, faked: a renderer that renders every variant, a door that holds nothing, and the gate's
    own whole-cubin pass (nvtools.bounded_pass), whose answer and timing a test sets."""

    def __init__(self, monkeypatch):
        self.answer = {"text": "RENDERED"}
        self.passes, self.notes, self.kept, self.rendered, self.bases = [], [], [], [], []
        self.release = threading.Event()
        self.release.set()
        self.tag, self.scope, self.binaries = "tag", nvdis._PROCESS, None
        nv = nvdis._nv()
        se = types.SimpleNamespace(
            ctrl_render_variant=lambda data, tag, held: self.rendered.append((bytes(data), tag)) or "RENDERED",
            ctrl_render=lambda data, tag, held, hexed: self.bases.append(held(self.base)) or None,
            ctrl_keep_listed=lambda data: self.kept.append(bytes(data)),
            ctrl_warm_words=lambda data, text: None)
        self.base = DATA
        monkeypatch.setattr(nv, "_sassedit", lambda: se)
        monkeypatch.setitem(sys.modules, "kerneltools.sassedit", se)
        monkeypatch.setattr(nv, "refusal_key", lambda *a: a)
        monkeypatch.setattr(nv, "refused_before", lambda key: False)
        monkeypatch.setattr(nv, "remember_refusal", lambda key, bound: None)
        monkeypatch.setattr(nv, "nvdisasm_bounds", lambda cubin: (1024, 5.0))
        monkeypatch.setattr(nv, "bounded_pass", self._pass)
        monkeypatch.setattr(nvdis, "_scope", lambda: self.scope)
        monkeypatch.setattr(nvdis, "_derived_key", lambda data, flags, scope: (
            (hashlib.sha256(data).hexdigest(), self.tag, flags, scope), "/bin/nvdisasm"))
        monkeypatch.setattr(nvdis._nvd, "stored", lambda *a, **kw: None)
        monkeypatch.setattr(nvdis._nvd, "identity_key",
                            lambda: self.binaries.pop(0) if self.binaries else ("tag", "binary"))
        monkeypatch.setattr(nvdis, "_note_pass", lambda flags, how, gen, total=None: self.notes.append(how))
        monkeypatch.setenv(nvdis.VARIANT_ENV, "1")

    def _pass(self, src, ask, data=None, exe=None):
        self.release.wait(5)
        self.passes.append((bytes(src) if isinstance(src, (bytes, bytearray)) else src, ask))
        a = self.answer
        return nvd.Outcome(a.get("text"), a.get("error"), a.get("stderr", "")), None, 1024, 5.0


@pytest.fixture
def gate(monkeypatch):
    return _Gate(monkeypatch)


def test_the_gate_answers_only_once_nvdisasms_own_pass_has(gate):
    """A rendered instruction variant is accepted only by nvdisasm's own whole-cubin pass, which the gate waits
    for, so the history's "passed", the verification store, KernelBox's verdict store, the version and any run,
    all of which follow the gate, follow that pass."""
    gate.release.clear()
    out = []
    t = threading.Thread(target=lambda: out.append(nvdis.lists_clean(DATA)))
    t.start()
    t.join(0.3)
    assert t.is_alive() and out == []            # the rendering alone accepts nothing
    gate.release.set()
    t.join(5)
    assert out == [True] and gate.passes == [(DATA, nvdis._GI_HEX)]
    assert gate.rendered and gate.notes == ["render-agreed"]


def test_a_refused_pass_refuses_the_gate_whatever_the_rendering_said(gate):
    """When nvdisasm refuses bytes whose words word mode read as legal, the gate refuses them, so the gate's own
    -g -hex pass then quotes nvdisasm and the engine refuses the patch as before the rendering: no saved version
    labelled exact-disassembly and no reply that says both failed and verified."""
    gate.answer = {"text": "PARTLY", "error": "error-lines",
                   "stderr": "nvdisasm error : Unrecognized operation at address 0x0010"}
    assert nvdis.lists_clean(DATA) is False
    assert gate.notes == ["render-refused"] and gate.kept == []
    key = (hashlib.sha256(DATA).hexdigest(), "tag", nvdis._GI_HEX, nvdis._PROCESS)
    assert nvdis._derived_get(key) is None       # nothing of the rendering is kept for the snapshot to read


def test_an_outage_is_no_verdict_and_a_retry_runs_a_real_pass(gate):
    """A busy or missing nvdisasm answers False, so the gate's own pass judges the bytes in line, and one that
    cannot run either is GateNotRun, which records no failure. Nothing of the outage is kept: a retry gets a real
    pass."""
    gate.answer = {"error": "admission-timeout"}
    assert nvdis.lists_clean(DATA) is False and "admission-timeout" in edit_cli._NOT_RUN_TAGS
    gate.answer = {"text": "RENDERED"}
    assert nvdis.lists_clean(DATA) is True and len(gate.passes) == 2


def test_no_rendering_is_ever_a_base_while_its_pass_runs(gate):
    """A stall-only variant of a rendered variant reads its base's listing among the derived listings; while the
    base's pass runs that listing is not there, so the stall-only rendering cannot inherit unchecked text."""
    gate.release.clear()
    t = threading.Thread(target=lambda: nvdis.lists_clean(DATA))
    t.start()
    t.join(0.3)
    key = (hashlib.sha256(DATA).hexdigest(), "tag", nvdis._GI_HEX, nvdis._PROCESS)
    assert nvdis._derived_get(key) is None
    assert nvdis._ctrl_rendered(DATA + b"stall", nvdis._GI_HEX, "tag", nvdis._PROCESS) is None
    assert gate.bases == [None] and t.is_alive()
    gate.release.set()
    t.join(5)


def test_a_refusal_never_turns_into_an_acceptance_after_other_patches(gate):
    """Seventeen later variants pass; the refused bytes still meet nvdisasm's own pass again, never a table that
    forgot them."""
    gate.answer = {"error": "error-lines", "stderr": "nvdisasm error"}
    assert nvdis.lists_clean(DATA) is False
    gate.answer = {"text": "RENDERED"}
    for i in range(17):
        assert nvdis.lists_clean(DATA + bytes([i])) is True
    gate.answer = {"error": "error-lines", "stderr": "nvdisasm error"}
    assert nvdis.lists_clean(DATA) is False and len(gate.passes) == 19


def test_another_owner_or_nvdisasm_never_reuses_a_judgement(gate):
    """A pass under one owner's scope or one nvdisasm binary answers for no other."""
    assert nvdis.lists_clean(DATA) is True
    gate.tag = "another-binary"
    assert nvdis.lists_clean(DATA) is True
    gate.tag, gate.scope = "tag", object()
    assert nvdis.lists_clean(DATA) is True
    assert len(gate.passes) == 3 and [t for _d, t in gate.rendered] == ["tag", "another-binary", "tag"]


def test_the_switch_off_renders_nothing_and_keeps_nothing(gate, monkeypatch):
    """Off by default: no rendering and no bytes kept for KernelBox's stall-only renderings by lists_clean itself,
    so the gate is main's."""
    monkeypatch.delenv(nvdis.VARIANT_ENV)
    assert nvdis.lists_clean(DATA) is True
    assert gate.rendered == [] and gate.kept == [] and gate.notes == []
    monkeypatch.setenv(nvdis.VARIANT_ENV, "1")
    assert nvdis.lists_clean(DATA) is True and gate.kept == [DATA]


def test_a_pass_whose_binary_was_replaced_meanwhile_accepts_nothing(gate):
    """lists_clean reads nvdisasm's identity before and after its pass, as the gate's own pass does, so a binary
    replaced mid-pass leaves the verdict to the gate's own pass under the binary in use now."""
    gate.binaries = [("tag", "old binary"), ("tag", "new binary")]
    assert nvdis.lists_clean(DATA) is False and len(gate.passes) == 1
    assert nvdis.lists_clean(DATA) is True                      # the same binary throughout


def test_the_snapshots_liveness_pass_starts_beside_the_gate_on_two_slots(monkeypatch):
    """The gate's pass takes one nvdisasm slot and the snapshot's liveness pass the other, so a box with two slots,
    a Modal container's, starts the liveness pass beside the gate instead of after the apply."""
    from lineinfo_split import nvtools
    from lineinfo_split.serve import edit
    warmed = []
    monkeypatch.setattr(nvd, "slots", lambda: 2)
    monkeypatch.setattr(nvtools, "warm_disasm", lambda cubin, flags: warmed.append((cubin, flags)))
    edit._warm_with_room("k.cubin", flags=nvtools.PLR_FLAGS)
    assert warmed == [("k.cubin", nvtools.PLR_FLAGS)]
    monkeypatch.setattr(nvd, "slots", lambda: 1)
    edit._warm_with_room("k.cubin", flags=nvtools.PLR_FLAGS)
    assert len(warmed) == 1


def test_a_liveness_listing_of_refused_bytes_authorises_nothing(gate, monkeypatch):
    """The snapshot's liveness pass, which starts beside the gate on two slots, may store its listing of bytes the
    gate then refuses. Nothing that judges reads it: the gate asks for -gi -hex and -g -hex, no listing derives
    from a liveness listing, and refused bytes are never kept as a sibling for a rendering. The door keys it by
    those bytes' sha256 and nvdisasm's identity, so it is read only for those bytes, whose snapshot never runs."""
    monkeypatch.setattr(nvdis._nvd, "stored",
                        lambda data, *flags, **kw: "LIVENESS" if tuple(flags) == nvdis.PLR_FLAGS else None)
    gate.answer = {"error": "error-lines", "stderr": "nvdisasm error"}
    assert nvdis.lists_clean(DATA) is False and gate.kept == []
    for want in (nvdis._GI_HEX, ("-g", "-hex"), ("-g",), ("-gi",), ()):
        assert nvdis.derive_listing("LIVENESS", nvdis.PLR_FLAGS, want) is None


# ---- renderings against nvdisasm's own listings -----------------------------------------------------------

def _nvcc():
    home = os.environ.get("CUDA_HOME")
    return (os.path.join(home, "bin", "nvcc") if home else None) or shutil.which("nvcc")


KERNEL = r"""
extern "C" __global__ void k(const float* __restrict__ a, float* __restrict__ b, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.f;
    for (int j = i; j < n; j += gridDim.x * blockDim.x) acc = fmaf(a[j], s, acc * 0.5f) + __sinf(a[j]);
    if (i < n) b[i] = acc;
}
"""


@pytest.mark.skipif(not _nvcc() or not shutil.which("nvdisasm") and not os.environ.get("NVDISASM"),
                    reason="needs nvcc and nvdisasm")
@pytest.mark.parametrize("arch", ["sm_89", "sm_100a", "sm_120a"])
def test_renderings_match_nvdisasms_own_listings(tmp_path, arch, monkeypatch):
    monkeypatch.setenv("NVDISASM_CACHE_DB", str(tmp_path / "nvd.sqlite"))
    src = tmp_path / "k.cu"
    src.write_text(KERNEL)
    out = tmp_path / "k.cubin"
    r = subprocess.run([_nvcc(), "-cubin", f"-arch={arch}", "-lineinfo", "-O3", str(src), "-o", str(out)],
                       capture_output=True, text=True, timeout=120)
    if r.returncode:
        pytest.skip(f"nvcc cannot build for {arch}: {r.stderr[-200:]}")
    from rsi_core.nvdisasm import daemon, nvbinary
    if daemon.forkserver_wrapper_and_env(nvbinary.path(None)) is None:
        # without it no word decoder is running, so nothing renders and every variant takes the whole pass
        pytest.skip("the nvdisasm fork server is not built from its current sources here "
                    "(bash core/native/nvdisasm_forkserver/build.sh)")
    data = out.read_bytes()
    tag = nvd.identity().tag
    whole = nvd.disasm(data, "-gi", "-hex", cache=False)
    held = {data: whole}
    cd._gated().clear()
    cd._keep(data, cd._target(whole), tag, True)
    name, off, size = cd._sections(data)[0][0]
    # an uncached word call starts the fork-server decoder, which the rendering's word call needs up
    nvd.words([data[off:off + 16]], arch, cache=False)
    rng, rendered = random.Random(7), 0
    for _ in range(40):
        at = off + 16 * rng.randrange(size // 16)
        ow = int.from_bytes(data[at:at + 16], "little")
        nw = ow & ~(0xFF << 16) | (rng.randrange(0, 32) << 16)
        new = bytearray(data)
        new[at:at + 16] = nw.to_bytes(16, "little")
        new = bytes(new)
        if new == data:
            continue
        text = cd.render_variant(new, tag, held.get)
        own = nvd.disasm(new, "-gi", "-hex", cache=False, soft=True)
        if text is not None:
            rendered += 1
            assert own.error is None and own.text == text
        if own.error is None:
            data, held[new] = new, own.text
            cd._keep(new, cd._target(own.text), tag, True)
    assert rendered >= 10
    cd._gated().clear()
