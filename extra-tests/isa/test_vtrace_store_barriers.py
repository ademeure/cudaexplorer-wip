"""sass_vtrace: an injected store keeps its registers until it has read them, and a
dump that tore is refused, never read short.

A store reads its address and data registers when the memory pipe takes it, which can
be many cycles after issue. The dump blocks used to be bare stall-8 words, so the next
dump's IMAD.WIDE, or the kernel's own next instruction, could rewrite a register that a
store had not read yet. On sm_120a silicon (RTX PRO 6000; saxpy on 2 CTAs x 2 warps;
KernelScope crossval, 2026-09-26) the header store after the `IMAD.WIDE R2` dump, in the
second warp of each CTA, read its address after the next dump had rewritten it. The
header landed in the next slot, and the decoder ended those warps' streams at the hole,
five records short: crossval saw 0 instances of both LDGs there.

The oracle is the repo's own barrier verifier (tools/stall/verify_barriers.py), whose S4
rule is exactly this WAR hazard: the instrumented kernel must be as clean as ptxas's.
The positive control strips the read barriers from the same words and must turn S4 red.
"""
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "sass-isa"

import analyze_deps
import extract_dataset
import sass_rw
import sass_vtrace as VT
import verify_barriers as vb

SLOT = VT.SLOT_BYTES

# The kernel of the silicon failure (studio/kernelscope/tests/kernels/saxpy.cu).
SAXPY = r'''extern "C" __global__ void saxpy(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}
'''

_STORE_ROOTS = frozenset(("STG", "REDG", "RED", "ST", "STL", "STS", "ATOMG", "ATOM"))


def _tools_missing():
    import sass_client
    for exe in ("nvcc", "nvdisasm", "cuobjdump"):
        if not shutil.which(exe):
            return f"no {exe} on PATH"
    if not VT.CE_DEFAULT or not os.path.exists(VT.CE_DEFAULT):
        return "no cuda-edit (set CUDA_EDIT or `make cuda-edit`)"
    try:
        engine = sass_client.SASS_BIN      # rsi_core.paths.sass_bin's refusal names what to set
    except OSError as e:
        return str(e)
    if not os.path.isfile(engine):
        return sass_client.BUILD_HINT
    return None


_MISSING = _tools_missing()


@pytest.fixture(scope="module")
def verifier():
    """verify_barriers as the CPU tier runs it: no learned bundle, the repo's pipe map."""
    saved = sass_rw.LEARNED
    sass_rw.LEARNED = {}
    analyze_deps.cls_cache.clear()
    if os.path.exists(analyze_deps.DEFAULT_PIPES):
        analyze_deps.load_pipes(analyze_deps.DEFAULT_PIPES)
    yield vb
    sass_rw.LEARNED = saved
    analyze_deps.cls_cache.clear()


def _kernel(cubin):
    _path, kernels, err = extract_dataset.parse_cubin(str(cubin))
    assert not err, err
    (k,) = [k for k in kernels if k["name"] == "saxpy"]
    return k


def _blocking(k, readb=None):
    ctl = [analyze_deps.decode_ctrl(h) for h in k["his"]]
    hz = vb.verify_barriers(
        k["texts"], None, stalls=[c[0] for c in ctl], ylds=[c[1] for c in ctl],
        wrtdb=[c[2] for c in ctl], readb=readb or [c[3] for c in ctl],
        watdb=[c[4] for c in ctl], arch=k["arch"], addrs=k.get("addrs"), cfg=True)
    return vb.blocking(hz)


def _stores(k):
    """(index, readb) of every store-class row."""
    out = []
    for i, (t, h) in enumerate(zip(k["texts"], k["his"])):
        if sass_rw.parse_inst(t)[2] in _STORE_ROOTS:
            out.append((i, analyze_deps.decode_ctrl(h)[3]))
    return out


# sm_120a is the arch that tore; sm_89 is KernelScope's default boundary GPU (L4), where
# the descriptor is hidden, the constant load is ULDC and there is no count finalize.
@pytest.mark.skipif(_MISSING is not None, reason=f"host instrumentation tooling: {_MISSING}")
@pytest.mark.parametrize("arch", ["sm_120a", "sm_89"])
def test_injected_stores_hold_their_registers(tmp_path, verifier, arch):
    cu = tmp_path / "saxpy.cu"
    cu.write_text(SAXPY)
    cubin = tmp_path / "saxpy.cubin"
    subprocess.run(["nvcc", f"-arch={arch}", "-cubin", "-O3", str(cu), "-o", str(cubin)],
                   check=True, capture_output=True, text=True)
    # The failing launch: 2 CTAs x 64 threads, every dump class (the sass wave's set).
    (tmp_path / "vt").mkdir()
    from rsi_core.edit_suspension import edit_suspended
    if edit_suspended(arch):
        # the injection changes control words, so it refuses and leaves no
        # instrumented cubin behind; the checks below apply again once it lifts
        with pytest.raises(VT.VTraceError, match="suspended"):
            VT.instrument_carrier(
                str(cubin), "saxpy", arch=arch,
                schema_path=str(ROOT / "schemas" / arch / "schema.json"),
                carrier_ordinal=3, payload_bytes=4096 * 4, n_warps=4, block_dim=64,
                max_slots=64, classes=("gpr", "ur", "pred", "none"),
                workdir=str(tmp_path / "vt"))
        assert not list((tmp_path / "vt").rglob("inst.cubin"))
        return
    inst, lay = VT.instrument_carrier(
        str(cubin), "saxpy", arch=arch, schema_path=str(ROOT / "schemas" / arch / "schema.json"),
        carrier_ordinal=3, payload_bytes=4096 * 4, n_warps=4, block_dim=64, max_slots=64,
        classes=("gpr", "ur", "pred", "none"), workdir=str(tmp_path / "vt"))
    inst_path = tmp_path / "inst.cubin"
    inst_path.write_bytes(inst)
    orig, k = _kernel(cubin), _kernel(inst_path)
    assert len(lay["producers"]) >= 8 and len(k["texts"]) > 3 * len(orig["texts"])
    assert _blocking(orig) == []                     # ptxas's own schedule is clean

    # 1. nothing rewrites a register that an earlier store has not read yet
    blk = _blocking(k)
    assert blk == [], [(h.rule, h.kind, h.reg, k["texts"][h.j], k["texts"][h.i]) for h in blk]

    # 2. because every dump store carries a read barrier: the only stores without one
    #    are the kernel's own
    stores = _stores(k)
    bare = [i for i, rb in stores if rb == 7]
    assert len(stores) - len(bare) >= len(lay["producers"])    # a header per dump at least
    assert len(bare) <= len(_stores(orig)), [k["texts"][i] for i in bare]

    # 3. positive control: the same words without their read barriers are the old
    #    injection, and the verifier must see its WAR hazards again
    at = {i for i, _rb in stores}
    stripped = [7 if i in at else analyze_deps.decode_ctrl(h)[3] for i, h in enumerate(k["his"])]
    red = _blocking(k, readb=stripped)
    assert red and {h.rule for h in red} == {"S4"}, [(h.rule, h.kind) for h in red]


# ---------------------------------------------------------------------------
# the decoder: a torn stream is refused, never read as a shorter one
# ---------------------------------------------------------------------------

_PRODUCERS = [(0x50, "gpr", ((7, 1),), 4), (0xc0, "gpr", ((2, 2),), 8),
              (0xd0, "gpr", ((2, 1),), 4)]


def _region(pcs, lost_header=None):
    """One warp region of 4 slots: slot k holds pcs[k] with every lane written; the header
    of slot `lost_header` stays zero while its lane cells are written."""
    reg = bytearray(4 * SLOT)
    for k, pc in enumerate(pcs):
        so = k * SLOT
        if k != lost_header:
            struct.pack_into("<II", reg, so, pc, 0xFFFFFFFF)
        for L in range(32):
            struct.pack_into("<Q", reg, so + 16 + L * 32, 0x1000 * (k + 1) + L)
    return bytes(reg)


def test_a_lost_header_marks_the_warp_torn():
    good = _region([0x50, 0xc0, 0xd0])
    torn = _region([0x50, 0xc0, 0xd0], lost_header=1)   # the silicon shape: slot 1 lost
    dec = VT.decode_trace(good + torn, _PRODUCERS, slot_bytes=SLOT, max_slots=4, n_warps=2)
    assert dec[0]["torn"] is None and dec[0]["n_steps"] == 3
    # the old decoder read warp 1 as ONE record and stopped; it is now torn at slot 1
    assert dec[1]["n_steps"] == 1 and dec[1]["torn"] == 1
    # a header missing from the LAST written slot is torn too: its lane cells are bytes
    dec = VT.decode_trace(_region([0x50, 0xc0], lost_header=1), _PRODUCERS,
                          slot_bytes=SLOT, max_slots=4, n_warps=1)
    assert dec[0]["torn"] == 1
    # a clean single-warp buffer spanning the whole side region (guard slot included)
    dec = VT.decode_trace(good + bytes(SLOT), _PRODUCERS, slot_bytes=SLOT, max_slots=4)
    assert dec[0]["torn"] is None and dec[0]["n_steps"] == 3


def _carrier(tmp_path, regions):
    lay = VT.carrier_layout(256, len(regions), 4)
    lay.update(count=False, producers=[[o, c, [list(r) for r in b], w] for o, c, b, w in _PRODUCERS],
               sass_map={})
    buf = bytearray(lay["total_bytes"])
    buf[lay["side_off"]:lay["side_off"] + 4 * SLOT * len(regions)] = b"".join(regions)
    lp, cp = tmp_path / "layout.json", tmp_path / "carrier.bin"
    lp.write_text(json.dumps(lay))
    cp.write_bytes(bytes(buf))
    return lay, bytes(buf), lp, cp


def test_decode_dump_refuses_a_torn_dump_and_the_cli_says_so(tmp_path):
    good = _region([0x50, 0xc0, 0xd0])
    lay, buf, lp, cp = _carrier(tmp_path, [good, good])
    assert VT.decode_dump(lay, buf)["warps"][1]["n_steps"] == 3
    lay, buf, lp, cp = _carrier(tmp_path, [good, _region([0x50, 0xc0, 0xd0], lost_header=1)])
    with pytest.raises(VT.VTraceTorn, match="warp 1 slot 1"):
        VT.decode_dump(lay, buf)
    # exit 3, not the refusal code 2: crossval reports a failed capture (vtrace-exec),
    # not an unsupported kernel
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "sass_vtrace.py"), "--decode",
                        str(lp), str(cp), str(tmp_path / "out.json")],
                       capture_output=True, text=True)
    assert r.returncode == 3, r.stderr
    assert "torn dump" in r.stderr and not (tmp_path / "out.json").exists()


def test_the_local_capture_refuses_a_torn_dump_too(monkeypatch, tmp_path):
    """capture_via_launcher (capture_pair's worker) decoded its side buffer and returned
    the warps without looking at `torn`, so a local capture could still compare a stream
    cut short at the hole. Driven here with a fake launcher whose side buffer holds the
    silicon shape; everything else it calls is stubbed."""
    side = _region([0x50, 0xc0, 0xd0]) + _region([0x50, 0xc0, 0xd0], lost_header=1)

    class Cu:
        def mem_alloc(self, n):
            return "cnt" if n == 4 else "side"

        def memset_d8(self, *_a):
            pass

        def dtoh(self, ptr, n):
            return struct.pack("<I", 6) if ptr == "cnt" else (side + bytes(n))[:n]

        def free(self, _p):
            pass

    class Spec:
        n_warps, block, grid, kernel = 2, (64, 1, 1), (1, 1, 1), "k"

    class Launcher:
        spec, cu = Spec(), Cu()

        def run(self, _cubin):
            return {"y": b"same bytes"}

    (tmp_path / "cubin0").mkdir()
    (tmp_path / "cubin0" / "k.bin").write_bytes(bytes(64))
    # a cuda-edit dump's manifest: sass_vtrace finds k's .bin by it
    (tmp_path / "manifest.json").write_text(json.dumps({"cubins": [
        {"dir": "cubin0", "kernels": [{"name": "k", "bin": "k.bin", "orig_len": 64}]}]}))
    (tmp_path / "k.cubin").write_bytes(b"\x7fELF")
    monkeypatch.setattr(VT, "_kernel_meta", lambda *a, **k: ([(0x50, "IMAD R7, R7, UR4, R0")],
                                                             0, 4, 8, 10))
    monkeypatch.setattr(VT, "_dump", lambda *a: str(tmp_path))
    monkeypatch.setattr(VT, "build_full_sweep", lambda *a, **k: (b"", "", 20, list(_PRODUCERS)))
    monkeypatch.setattr(VT, "_apply", lambda *a: b"inst")
    with pytest.raises(VT.VTraceTorn, match="warp 1 slot 1"):
        VT.capture_via_launcher(str(tmp_path / "k.cubin"), Launcher(), max_slots=4, m_asm=object(),
                                srs={"laneid": 0, "tid": 0, "ctaid": 0}, workdir=str(tmp_path))
