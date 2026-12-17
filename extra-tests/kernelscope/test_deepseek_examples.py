"""The examples/deepseek kernels and their plan templates, checked together.

Three things can drift apart here and each one breaks a demo silently:

  1. the ``.cu`` stops compiling for sm_80 or sm_89 (the floor and the dev
     GPU),
  2. a plan feeds a buffer under a name the kernel does not have, with the
     wrong element count, or with the wrong logical shape,
  3. the plan's CPU reference stops meaning what the kernel computes.

So this module compiles every kernel for both arches, evaluates every plan
template against every entry of its kernel, checks the reference formulas
against plain python loops on tiny problems, and recomputes a few real
outputs of the real plans with decoders written HERE, from the bit layout.

The entry list and the plan rewriting come from ``examples/deepseek/
install.py``: the installer and this test must read a ``.cu`` the same way,
so they share one regex instead of owning one each.

Every entry runs every time. The 6-expert MoE plan is the heavy one — it
builds 80 MB of weights and peaks near a quarter of a gigabyte — and it still
costs about two seconds, so there is no reason to hide it behind a flag: a
case that only runs when someone sets an environment variable is a case that
does not run.
"""
import importlib.util
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time

import numpy as np
import pytest

from lineinfo_split import abi
from lineinfo_split import nvtools
from lineinfo_split import plan_eval
from lineinfo_split import quantref as q
from lineinfo_split.plan_eval import PLAN_KEYS

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.normpath(os.path.join(HERE, "..", "..", "studio", "kernelscope", "examples", "deepseek"))


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


install = _load_by_path("_deepseek_install", os.path.join(EX, "install.py"))

STEMS = list(install.CU_STEMS)
HAVE_NVCC = nvtools.have_toolchain()
#: a plan must evaluate well inside the serve's 30 s subprocess cap
INIT_BUDGET_S = 10.0


def _cu(stem):
    return open(os.path.join(EX, stem + ".cu"), encoding="utf-8").read()


def _template(stem):
    return open(os.path.join(EX, stem + ".plan.py"), encoding="utf-8").read()


def _entries(stem):
    return install.entries_of(_cu(stem))


CASES = [(stem, entry) for stem in STEMS for entry, _ in _entries(stem)]
#: README.md promises sm_80 and up; sm_89 is the dev GPU
ARCHES = ("sm_80", "sm_89")


def _param_specs(stem, entry):
    """``[{name, kind, elem, role}]`` for one entry, read from the .cu text.

    This is the parameter list the plan evaluator takes, so the types come
    from ``abi.parse_param_type`` — the same reader the serve uses — and not
    from a second table here. Only const BEFORE the first ``*`` makes a
    buffer read-only, which is abi's rule too.
    """
    for name, params in install._ENTRY_RE.findall(_cu(stem)):
        if name != entry:
            continue
        out = []
        for part in params.split(","):
            words = re.findall(r"[A-Za-z_]\w*", part)
            pname = words[-1]
            spelling = re.sub(r"\b%s\b\s*$" % re.escape(pname), "",
                              part.strip())
            info = abi.parse_param_type(spelling)
            assert info, f"{entry}: no type for {pname} in {part!r}"
            out.append({"name": pname, "kind": info["kind"],
                        "elem": info["elem"],
                        "role": "input" if info["const"] else "output"})
        return out
    raise AssertionError(f"{stem}.cu has no entry named {entry}")


def _load_plan(stem, entry, tmp_path):
    src = install.plan_source(_template(stem), entry)
    path = tmp_path / f"{stem}__{entry}.py"
    path.write_text(src, encoding="utf-8")
    return _load_by_path(f"_plan_{stem}_{entry}", str(path))


# ------------------------------------------------------------- structure

def test_the_directory_ships_a_kernel_and_a_template_each():
    for stem in STEMS:
        assert os.path.isfile(os.path.join(EX, stem + ".cu")), stem
        assert os.path.isfile(os.path.join(EX, stem + ".plan.py")), stem
    # that install.py can point each template at an entry is
    # test_every_kernel_entry_has_a_shape_in_the_plan's: it loads every plan through plan_source
    for extra in ("README.md", "install.py", "demo.sh"):
        assert os.path.isfile(os.path.join(EX, extra)), extra
    assert len(CASES) == 11, [c[1] for c in CASES]


@pytest.mark.parametrize("stem", STEMS)
def test_every_kernel_entry_has_a_shape_in_the_plan(stem, tmp_path):
    """The installer walks the .cu; a plan that never heard of an entry would
    fail only at eval time, in the serve, with a KeyError."""
    entries = [name for name, _ in _entries(stem)]
    assert entries, f"{stem}.cu declares no extern \"C\" __global__ entry"
    mod = _load_plan(stem, entries[0], tmp_path)
    assert sorted(mod.SHAPES) == sorted(entries), (
        f"{stem}.plan.py SHAPES and {stem}.cu entries disagree")


@pytest.mark.skipif(not HAVE_NVCC, reason="no local CUDA toolchain")
@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("stem", STEMS)
def test_each_kernel_compiles(stem, arch, tmp_path):
    """`nvcc -arch=<arch> -O3 -lineinfo -cubin`, the argv the serve builds
    with (nvtools owns it). Every declared entry must reach the cubin.

    README.md promises sm_80 and up, so sm_80 is tested, not only the dev
    GPU's sm_89."""
    out = str(tmp_path / (stem + ".cubin"))
    r = nvtools.compile_cubin(os.path.join(EX, stem + ".cu"), out,
                              arch=arch)
    assert r.returncode == 0, r.stderr[-3000:]
    assert os.path.getsize(out) > 0
    dump = subprocess.run([nvtools.tool_path("cuobjdump"),
                           "--dump-resource-usage", out],
                          capture_output=True, text=True)
    if dump.returncode == 0:
        for entry, _ in _entries(stem):
            assert entry in dump.stdout, (
                f"{entry} is not in the built cubin:\n{dump.stdout[:2000]}")
            assert "LOCAL:0" in dump.stdout, (
                "a reference kernel spilled to local memory:\n" + dump.stdout)


# --------------------------------------------------- one plan, one entry

def _buffer(state, name, dtype, count, ndim=None):
    value = state["args"][name]
    assert isinstance(value, np.ndarray), f"{name} must be a real array"
    assert value.dtype == dtype, f"{name}: {value.dtype} != {dtype}"
    assert value.size == count, f"{name}: {value.size} values, want {count}"
    if ndim is not None:
        assert value.ndim == ndim, f"{name}: ndim {value.ndim} != {ndim}"
    return value


def _zero_recipe(state, name, n, shape=None):
    value = state["args"][name]
    assert isinstance(value, dict), f"{name} must be a zero recipe, not data"
    want = {"fill": "zero", "n": n}
    if shape is not None:
        want["shape"] = shape
    assert value == want, f"{name}: {value}"


def _check_fp8_gemv(mod, entry, state):
    n, k = mod.SHAPES[entry]
    _buffer(state, "x", np.float32, k)
    _buffer(state, "w", np.uint8, n * k, ndim=2)
    _buffer(state, "s", np.uint8, n * (k // 128), ndim=2)
    _zero_recipe(state, "y", n)
    assert state["expected"]["y"].size == n
    assert state["grid"] == ((n + 7) // 8, 1, 1)


def _check_fp4_gemv(mod, entry, state):
    n, k = mod.SHAPES[entry]
    _buffer(state, "x", np.float32, k)
    _buffer(state, "w", np.uint8, n * k // 2, ndim=2)
    _buffer(state, "s", np.uint8, n * (k // 32), ndim=2)
    _zero_recipe(state, "y", n)
    assert state["expected"]["y"].size == n
    assert state["grid"] == ((n + 7) // 8, 1, 1)


def _check_fp4_moe(mod, entry, state):
    e, h, d = mod.SHAPES[entry], mod.H, mod.D
    _buffer(state, "x", np.float32, h)
    # the expert axis is real, so the weight buffers are 3-D [E][rows][cols]
    for tag in ("gate", "up"):
        w = _buffer(state, "w_" + tag, np.uint8, e * d * h // 2, ndim=3)
        assert w.shape == (e, d, h // 2)
        sc = _buffer(state, "s_" + tag, np.uint8, e * d * (h // 32), ndim=3)
        assert sc.shape == (e, d, h // 32)
    assert _buffer(state, "w_down", np.uint8, e * h * d // 2,
                   ndim=3).shape == (e, h, d // 2)
    assert _buffer(state, "s_down", np.uint8, e * h * (d // 32),
                   ndim=3).shape == (e, h, d // 32)
    rw = _buffer(state, "rw", np.float32, e)
    assert abs(float(rw.sum()) - 1.0) < 1e-5, "routing weights must sum to 1"
    assert (rw > 0).all()
    _zero_recipe(state, "acc", h)
    _zero_recipe(state, "counter", 1)
    _zero_recipe(state, "y", h)
    assert state["expected"]["y"].size == h
    # the kernel promises to leave BOTH scratch buffers zeroed for the next
    # launch, and "zeroed" is exact: no tolerance judges it
    assert not state["expected"]["acc"].any()
    counter = state["expected"]["counter"]
    assert counter.dtype == np.uint32 and counter.size == 1
    assert not counter.any()
    exact = {"atol": 0.0, "rtol": 0.0}
    assert state["tol"] == {"acc": exact, "counter": exact}
    assert state["grid"] == (e * (d // 8), 1, 1)


def _check_fp8_multi(mod, entry, state):
    t = mod.SHAPES[entry]
    for g, (n, k) in enumerate(mod.GROUPS):
        _buffer(state, f"x{g}", np.float32, t * k, ndim=2)
        _buffer(state, f"w{g}", np.uint8, n * k, ndim=2)
        _buffer(state, f"s{g}", np.uint8, n * (k // 128), ndim=2)
        _zero_recipe(state, f"y{g}", t * n, [t, n] if t > 1 else None)
        assert state["expected"][f"y{g}"].size == t * n
    blocks = sum((n + 7) // 8 for n, _ in mod.GROUPS)
    assert state["grid"] == (blocks, 1, 1)


CHECKS = {"fp8_gemv": _check_fp8_gemv, "fp4_gemv": _check_fp4_gemv,
          "fp4_moe_swiglu": _check_fp4_moe, "fp8_multi_gemv": _check_fp8_multi}


@pytest.mark.parametrize("stem,entry", CASES, ids=[c[1] for c in CASES])
def test_the_plan_matches_its_kernel(stem, entry, tmp_path):
    """One plan template, pointed at one entry: it imports, `init_once()`
    finishes inside the time budget, and everything it returns lines up with
    the kernel's own signature and shapes."""
    mod = _load_plan(stem, entry, tmp_path)
    t0 = time.monotonic()
    state = mod.init_once()
    spent = time.monotonic() - t0
    assert spent < INIT_BUDGET_S, (
        f"{entry}: init_once() took {spent:.1f}s; a plan must evaluate well "
        f"inside the serve's 30 s cap")

    # the plan vocabulary is closed — a typo must not become a lost setting
    unknown = sorted(k for k in state if k not in PLAN_KEYS)
    assert not unknown, f"{entry}: unknown plan key(s) {unknown}"

    params = _param_specs(stem, entry)
    assert sorted(state["args"]) == sorted(p["name"] for p in params), (
        f"{entry}: the plan's args and the kernel's parameters differ")
    outputs = {p["name"] for p in params if p["role"] == "output"}
    elems = {p["name"]: p["elem"] for p in params}
    assert set(state["expected"]) <= outputs, (
        f"{entry}: expected names a const (input) buffer")
    for name, arr in state["expected"].items():
        assert isinstance(arr, np.ndarray), name
        assert np.isfinite(arr).all(), name
        # a float output is compared in float32; an integer output keeps the
        # kernel's own element type (the MoE's u32 counter)
        want = np.uint32 if elems[name] == "u32" else np.float32
        assert arr.dtype == want, f"{name}: {arr.dtype} != {want}"
    for name in (state.get("tol") or {}):
        assert name in outputs, f"{entry}: tol names {name}, not an output"

    assert state["block"] == (256, 1, 1)
    assert state["smem"] == 0
    assert state["atol"] == 2e-2 and state["rtol"] == 2e-2
    assert state["bench"] is True
    assert state["trace"] == {"warp": 0}

    CHECKS[stem](mod, entry, state)

    # the bf16 inputs must already BE bf16 values: the run path narrows them
    for name, value in state["args"].items():
        if isinstance(value, np.ndarray) and value.dtype == np.float32 \
                and name.startswith("x"):
            assert np.array_equal(q.round_to_bf16(value), value), (
                f"{entry}: {name} is not bf16-exact")


# ------------------------- the references, against slow loops on tiny data

def test_the_fp8_gemv_reference_matches_a_slow_loop():
    """The plans compute `dequant(W) @ x`. Check that this really is the sum
    the kernel does, one multiply at a time, on a 3 x 256 problem."""
    rng = np.random.default_rng(1)
    n, k, block = 3, 256, 128
    x = q.round_to_bf16(rng.standard_normal(k, dtype=np.float32))
    w = rng.standard_normal((n, k), dtype=np.float32) / np.float32(np.sqrt(k))
    codes, scales = q.quantize_e4m3_blocks(w, block)
    fast = (q.dequant_e4m3_blocks(codes, scales, block) @ x).astype(np.float32)
    slow = np.zeros(n, dtype=np.float64)
    for r in range(n):
        for i in range(k):
            slow[r] += (float(q.E4M3_LUT[codes[r, i]])
                        * 2.0 ** (int(scales[r, i // block]) - 127)
                        * float(x[i]))
    assert np.allclose(fast, slow, rtol=1e-5, atol=1e-6)


def test_the_fp4_gemv_reference_matches_a_slow_loop():
    """Same, with packed nibbles: byte i holds k=2i in its LOW half."""
    rng = np.random.default_rng(2)
    n, k, block = 3, 128, 32
    x = q.round_to_bf16(rng.standard_normal(k, dtype=np.float32))
    w = rng.standard_normal((n, k), dtype=np.float32) / np.float32(np.sqrt(k))
    packed, scales = q.quantize_e2m1_blocks(w, block)
    fast = (q.dequant_e2m1_blocks(packed, scales, block) @ x).astype(np.float32)
    slow = np.zeros(n, dtype=np.float64)
    for r in range(n):
        for t in range(k // 2):
            byte = int(packed[r, t])
            for half, nib in enumerate((byte & 0xF, byte >> 4)):
                i = 2 * t + half
                slow[r] += (float(q.E2M1_LUT[nib])
                            * 2.0 ** (int(scales[r, i // block]) - 127)
                            * float(x[i]))
    assert np.allclose(fast, slow, rtol=1e-5, atol=1e-6)


def test_the_moe_reference_matches_a_slow_loop():
    """The MoE plan's reference, on a 2-expert 64x32 problem, against plain
    loops: the routing sum, the SwiGLU product and the down projection."""
    rng = np.random.default_rng(3)
    e, h, d, block = 2, 64, 32, 32
    x = q.round_to_bf16(rng.standard_normal(h, dtype=np.float32))
    rw = np.float32([0.7, 0.3])
    gate = q.quantize_e2m1_blocks(
        rng.standard_normal((e * d, h), dtype=np.float32) * np.float32(0.1), block)
    up = q.quantize_e2m1_blocks(
        rng.standard_normal((e * d, h), dtype=np.float32) * np.float32(0.1), block)
    down = q.quantize_e2m1_blocks(
        rng.standard_normal((e * h, d), dtype=np.float32) * np.float32(0.1), block)

    fast = np.zeros(h, dtype=np.float32)
    for i in range(e):
        wg = q.dequant_e2m1_blocks(gate[0][i * d:(i + 1) * d],
                                   gate[1][i * d:(i + 1) * d], block)
        wu = q.dequant_e2m1_blocks(up[0][i * d:(i + 1) * d],
                                   up[1][i * d:(i + 1) * d], block)
        hid = q.silu(wg @ x) * (wu @ x)
        wd = q.dequant_e2m1_blocks(down[0][i * h:(i + 1) * h],
                                   down[1][i * h:(i + 1) * h], block)
        fast += rw[i] * (wd @ hid)

    def deq(packed, scales, row, cols):
        out = np.zeros(cols)
        for t in range(cols // 2):
            byte = int(packed[row, t])
            for half, nib in enumerate((byte & 0xF, byte >> 4)):
                c = 2 * t + half
                out[c] = (float(q.E2M1_LUT[nib])
                          * 2.0 ** (int(scales[row, c // block]) - 127))
        return out

    slow = np.zeros(h)
    for i in range(e):
        hid = np.zeros(d)
        for j in range(d):
            g = float(deq(gate[0], gate[1], i * d + j, h) @ x)
            u = float(deq(up[0], up[1], i * d + j, h) @ x)
            hid[j] = (g / (1.0 + np.exp(-g))) * u
        for nrow in range(h):
            slow[nrow] += float(rw[i]) * float(
                deq(down[0], down[1], i * h + nrow, d) @ hid)
    assert np.allclose(fast, slow, rtol=1e-4, atol=1e-6)


# ---------------- the plans, decoded again from the bit layout -------------
#
# Everything above checks sizes, names and formulas. These checks recompute
# real outputs of the real plan templates and compare them to what the plan
# says the kernel must produce.
#
# The decoders below are written HERE, from the format definition, the way
# the .cu files build the value: straight in float32 BITS. They do not call
# quantref, so a wrong table there cannot make these pass. The sums run in
# float64, so a difference is the plan's, not the sum order's.


def _f32(bits: int) -> float:
    """float32 bits -> the value, like the .cu's __uint_as_float."""
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _bits(value: float) -> int:
    """The other way, like __float_as_uint."""
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _e4m3_value(code: int) -> float:
    """One e4m3 code -> float. 1 sign, 4 exponent (bias 7), 3 mantissa."""
    sign = (code & 0x80) << 24
    e, m = (code >> 3) & 0xF, code & 7
    if e == 0:
        bits = _bits(m * (1.0 / 512.0))         # subnormal: m * 2**-9
    elif e == 15 and m == 7:
        bits = 0x7FC00000                       # the two NaN codes
    else:
        bits = ((e + 120) << 23) | (m << 20)    # (1 + m/8) * 2**(e-7)
    return _f32(bits | sign)


def _e2m1_value(nib: int) -> float:
    """One e2m1 nibble -> float. Bit 3 is the sign, 2 exponent, 1 mantissa."""
    e, m = (nib >> 1) & 3, nib & 1
    if e == 0:
        bits = _bits(m * 0.5)                   # the subnormals: 0 and 0.5
    else:
        bits = ((e + 126) << 23) | (m << 22)    # (1 + m/2) * 2**(e-1)
    return _f32(bits | ((nib & 8) << 28))


E4M3_HERE = np.array([_e4m3_value(c) for c in range(256)], dtype=np.float64)
E2M1_HERE = np.array([_e2m1_value(c) for c in range(16)], dtype=np.float64)


def _scales(codes) -> np.ndarray:
    """ue8m0 codes -> 2**(code - 127), exactly, in float64."""
    return np.ldexp(1.0, np.asarray(codes, dtype=np.int64) - 127)


def _fp8_row(w_row, s_row, block=128) -> np.ndarray:
    """One e4m3 weight row + its scale row -> float64 weights."""
    return E4M3_HERE[w_row] * np.repeat(_scales(s_row), block)


def _fp4_row(w_row, s_row, block=32) -> np.ndarray:
    """One PACKED e2m1 weight row -> float64 weights, low nibble first."""
    out = np.empty(w_row.size * 2, dtype=np.float64)
    out[0::2] = E2M1_HERE[w_row & 0xF]
    out[1::2] = E2M1_HERE[w_row >> 4]
    return out * np.repeat(_scales(s_row), block)


def _fp4_matvec(packed, scales, x, block=32, chunk=256) -> np.ndarray:
    """dequant(packed) @ x in float64, a few hundred rows at a time."""
    out = np.empty(packed.shape[0], dtype=np.float64)
    for r0 in range(0, packed.shape[0], chunk):
        r1 = min(packed.shape[0], r0 + chunk)
        blk = packed[r0:r1]
        vals = np.empty((r1 - r0, blk.shape[1] * 2), dtype=np.float64)
        vals[:, 0::2] = E2M1_HERE[blk & 0xF]
        vals[:, 1::2] = E2M1_HERE[blk >> 4]
        vals *= np.repeat(_scales(scales[r0:r1]), block, axis=1)
        out[r0:r1] = vals @ x
    return out


def _init_once(stem, entry):
    """One plan template pointed at one entry -> its init_once() state."""
    d = tempfile.mkdtemp(prefix="kscope_deepseek_")
    try:
        path = os.path.join(d, f"{stem}__{entry}.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(install.plan_source(_template(stem), entry))
        return _load_by_path(f"_recheck_{stem}_{entry}", path).init_once()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _close(got, want, scale, what):
    """0.1% of the value, or of the buffer's typical size near zero."""
    assert abs(got - want) <= 1e-3 * max(abs(want), scale), (
        f"{what}: recomputed {got!r}, the plan expects {want!r}")


def _rms(arr) -> float:
    return float(np.sqrt(np.mean(np.asarray(arr, dtype=np.float64) ** 2)))


def test_the_fp8_gemv_plan_expects_what_a_second_decoder_computes():
    """Three rows of a real fp8_gemv plan, dequantized here and dotted in
    float64. Checks the e4m3 table, the row-major layout and the one scale
    per 128 k all at once."""
    state = _init_once("fp8_gemv", "fp8_gemv_7168x2048")
    x = state["args"]["x"].astype(np.float64)
    w, sc = state["args"]["w"], state["args"]["s"]
    want = state["expected"]["y"]
    scale = _rms(want)
    for r in (0, 1, w.shape[0] - 1):
        got = float(_fp8_row(w[r], sc[r]) @ x)
        _close(got, float(want[r]), scale, f"y[{r}]")


def test_the_fp4_gemv_plan_expects_what_a_second_decoder_computes():
    """The same for packed FP4: byte i holds k = 2i in its LOW nibble and
    k = 2i+1 in its HIGH nibble, with one scale per 32 k."""
    state = _init_once("fp4_gemv", "fp4_gemv_7168x2048")
    x = state["args"]["x"].astype(np.float64)
    w, sc = state["args"]["w"], state["args"]["s"]
    want = state["expected"]["y"]
    scale = _rms(want)
    for r in (0, 1, w.shape[0] - 1):
        got = float(_fp4_row(w[r], sc[r]) @ x)
        _close(got, float(want[r]), scale, f"y[{r}]")


def test_the_fp8_multi_gemv_plan_keeps_its_groups_and_token_order():
    """A four-token plan: y{g}[t][n] must be x{g}[t] . dequant(w{g}[n]), and
    the flat buffer must be TOKEN MAJOR, so that element sits at t*N + n.
    A swapped group or a transposed output fails here."""
    state = _init_once("fp8_multi_gemv", "fp8_multi_gemv_t4")
    a = state["args"]
    for g, t, r in ((2, 1, 5), (0, 3, 100), (1, 2, 0), (3, 0, 7)):
        n = a[f"w{g}"].shape[0]
        got = float(_fp8_row(a[f"w{g}"][r], a[f"s{g}"][r])
                    @ a[f"x{g}"][t].astype(np.float64))
        want = state["expected"][f"y{g}"]
        _close(got, float(want[t * n + r]), _rms(want), f"y{g}[t={t}][{r}]")


def test_the_moe_plan_expects_what_a_second_swiglu_chain_computes():
    """The 2-expert MoE, recomputed here end to end at two output rows:
    both experts' gate and up dot products, SwiGLU written out in float64,
    then the down projection at those rows and the routing sum."""
    state = _init_once("fp4_moe_swiglu", "fp4_moe_swiglu_e2")
    a = state["args"]
    x = a["x"].astype(np.float64)
    rw = a["rw"].astype(np.float64)
    n_exp, h = a["w_gate"].shape[0], x.size
    want = state["expected"]["y"]
    scale = _rms(want)
    hid = []
    for i in range(n_exp):
        g = _fp4_matvec(a["w_gate"][i], a["s_gate"][i], x)
        u = _fp4_matvec(a["w_up"][i], a["s_up"][i], x)
        hid.append(g / (1.0 + np.exp(-g)) * u)        # SwiGLU, written here
    for pos in (0, h // 2):
        got = 0.0
        for i in range(n_exp):
            row = _fp4_row(a["w_down"][i][pos], a["s_down"][i][pos])
            got += float(rw[i]) * float(row @ hid[i])
        _close(got, float(want[pos]), scale, f"y[{pos}]")


# ------------------- the resolved rows: shapes and tolerances --------------

def _resolve(stem, entry, tmp_path):
    """One plan template through the REAL evaluator -> its resolved rows.

    This is the path the serve takes, so what it reports is what the values
    and H5 panes will show."""
    pytest.importorskip("h5py")
    path = tmp_path / f"{stem}__{entry}.py"
    path.write_text(install.plan_source(_template(stem), entry),
                    encoding="utf-8")
    res = plan_eval.evaluate({
        "plan_path": str(path), "params": _param_specs(stem, entry),
        "out_json": str(tmp_path / "r.resolved.json"),
        "out_h5": str(tmp_path / "r.inputs.h5"), "h5_rel": "r.inputs.h5"})
    assert res["ok"], res
    return {a["name"]: a for a in res["resolved"]["args"]}


def test_the_moe_plan_draws_weights_of_the_size_it_claims(tmp_path):
    """`_fp4_weights` draws whole blocks out of a really-quantized gaussian
    pool, so the dequantized weights must have the standard deviation the
    plan asks for. Drawing codes and scales apart made them 1.65x too big,
    because a flat 50/50 draw over two scale codes is not the real, sharply
    peaked histogram."""
    mod = _load_plan("fp4_moe_swiglu", "fp4_moe_swiglu_e2", tmp_path)
    rng = np.random.default_rng(7)
    for sigma in (1.0 / np.sqrt(mod.H), 1.0 / np.sqrt(mod.D)):
        packed, scales = mod._fp4_weights(rng, 1024, 2048, sigma)
        w = q.dequant_e2m1_blocks(packed, scales, mod.SCALE_BLOCK)
        ratio = float(w.std()) / float(sigma)
        assert 0.95 <= ratio <= 1.05, f"sigma {sigma}: weights are {ratio}x"
        # the real histogram is peaked: one scale code holds most blocks
        _codes, counts = np.unique(scales, return_counts=True)
        assert counts.max() / scales.size > 0.6, dict(
            zip(_codes.tolist(), counts.tolist()))


def test_the_multi_gemv_plan_declares_its_token_major_shapes(tmp_path):
    """A buffer may say it is 2-D. x{g} and y{g}
    are [T][N]; a reshape moves no bytes, so the counts do not change."""
    mod = _load_plan("fp8_multi_gemv", "fp8_multi_gemv_t4", tmp_path)
    rows = _resolve("fp8_multi_gemv", "fp8_multi_gemv_t4", tmp_path)
    for g, (n, k) in enumerate(mod.GROUPS):
        assert rows[f"x{g}"]["shape"] == [4, k]
        assert rows[f"w{g}"]["shape"] == [n, k]
        assert rows[f"s{g}"]["shape"] == [n, k // 128]
        assert rows[f"y{g}"]["shape"] == [4, n], "the output is [T][N] too"
        assert rows[f"y{g}"]["count"] == 4 * n
        assert rows[f"y{g}"]["fill"]["pattern"] == "zero", "still a recipe"


def test_a_single_token_output_stays_flat(tmp_path):
    """One token is not a matrix: a dimension of 1 would only add noise."""
    rows = _resolve("fp8_multi_gemv", "fp8_multi_gemv_t1", tmp_path)
    assert "shape" not in rows["y0"]
    assert rows["y0"]["count"] == 1536


def test_the_moe_plan_declares_its_expert_axis_and_an_exact_scratch(tmp_path):
    """The weights are [E][rows][cols], and the scratch reset is judged with
    no tolerance at all."""
    mod = _load_plan("fp4_moe_swiglu", "fp4_moe_swiglu_e2", tmp_path)
    e, h, d, blk = 2, mod.H, mod.D, mod.SCALE_BLOCK
    rows = _resolve("fp4_moe_swiglu", "fp4_moe_swiglu_e2", tmp_path)
    for tag in ("gate", "up"):
        assert rows["w_" + tag]["shape"] == [e, d, h // 2]
        assert rows["s_" + tag]["shape"] == [e, d, h // blk]
    assert rows["w_down"]["shape"] == [e, h, d // 2]
    assert rows["s_down"]["shape"] == [e, h, d // blk]
    # a reshape moves no bytes: the kernel still reads the same counts
    assert rows["w_gate"]["count"] == e * d * h // 2
    assert rows["w_down"]["count"] == e * h * d // 2
    # y is an approximation; the scratch reset is a contract
    exact = {"atol": 0.0, "rtol": 0.0}
    assert rows["acc"]["tol"] == exact
    assert rows["counter"]["tol"] == exact
    assert rows["y"]["tol"] == {"atol": 2e-2, "rtol": 2e-2}
    assert rows["acc"]["expected"]["dataset"] == "ref_acc"
    assert rows["counter"]["expected"]["dataset"] == "ref_counter"
    assert rows["counter"]["expected"]["atol"] == 0.0


# ------------------------------------------------------- the installer half

def test_the_entry_regex_reads_the_real_signatures():
    """`entries_of` is the one place a .cu signature is parsed. Pin what it
    returns for a kernel with __launch_bounds__ and 16 parameters."""
    entries = dict(install.entries_of(_cu("fp8_multi_gemv")))
    assert set(entries) == {"fp8_multi_gemv_t1", "fp8_multi_gemv_t4",
                            "fp8_multi_gemv_t8"}
    want = [f"{p}{g}" for g in range(4) for p in ("x", "w", "s", "y")]
    assert entries["fp8_multi_gemv_t8"] == want
    assert dict(install.entries_of(_cu("fp8_gemv")))["fp8_gemv_4096x4096"] \
        == ["x", "w", "s", "y"]


def test_plan_source_rewrites_only_the_first_line():
    # a later FUNCTION line, a comment here, is left as it is: only the first line is the entry's
    rest = 'import numpy as np\n# FUNCTION = "not_this_one"\nSHAPES = {}\n'
    out = install.plan_source('FUNCTION = "fp8_gemv_4096x4096"\n' + rest, "fp8_gemv_2048x7168")
    assert out.split("\n")[0] == 'FUNCTION = "fp8_gemv_2048x7168"'
    assert out == 'FUNCTION = "fp8_gemv_2048x7168"\n' + rest
    with pytest.raises(ValueError):
        install.plan_source("import numpy\n", "whatever")
