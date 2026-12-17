#!/usr/bin/env python3
"""Declarative, torch-free CUDA launch spec plus a pointer-stable launcher.

A launch spec says, as JSON data, how to launch a kernel: its name, grid/block/shared, the
input/output buffers (dtype + shape + how to fill), and the ordered kernel argument list. The
workbench owns the launch, so it can allocate a side buffer in the SAME context, bake its address
into an instrumented cubin, and read it back, which a subprocess runner with its own context
cannot do. A buffer carries an `init` fill descriptor, never a live tensor.

Spec shape (grid and block take an int, [x], or [x,y,z]):
  {"version": 1, "kernel": "fp64_horner", "grid": [8,1,1], "block": [32,1,1], "smem": 0,
   "inputs":  [{"name":"x", "dtype":"f64", "shape":[256], "init":{"arange":[1.0,0.5]}}],
   "outputs": [{"name":"y", "dtype":"f64", "shape":[256]}],
   "params":  ["x", "y", {"scalar": {"dtype":"i32", "value": 256}}]}
`init` is one of {"zero":true} | {"fill": v} | {"arange":[start,step]} | {"file":"path.bin"}. An
OUTPUT may carry `init` too: every run restores each output to its declared contents, and an
output with NO `init` starts from OUTPUT_DEFAULT_INIT, a deterministic NONZERO fill. A `params`
entry is an input/output NAME (its device pointer) or {"scalar":{dtype,value}}. The launcher
allocates each buffer ONCE and reuses it, so pointer and param loads never diverge between traces.
"""
from __future__ import annotations
import json, re, struct, ctypes as C
from math import prod

# dtype -> (struct code, byte width).
_DT = {"f64": ("d", 8), "f32": ("f", 4), "f16": ("e", 2),
       "i64": ("q", 8), "i32": ("i", 4), "i16": ("h", 2), "i8": ("b", 1),
       "u64": ("Q", 8), "u32": ("I", 4), "u16": ("H", 2), "u8": ("B", 1)}
# dtype -> ctypes scalar for pass-by-value params.
_CT = {"f64": C.c_double, "f32": C.c_float, "i64": C.c_longlong, "i32": C.c_int,
       "i16": C.c_short, "i8": C.c_byte, "u64": C.c_ulonglong, "u32": C.c_uint,
       "u16": C.c_ushort, "u8": C.c_ubyte}
# ctypes silently wraps out-of-range ints, so validate up front.
_IRANGE = {"i8": (-128, 127), "u8": (0, 255), "i16": (-2**15, 2**15 - 1), "u16": (0, 2**16 - 1),
           "i32": (-2**31, 2**31 - 1), "u32": (0, 2**32 - 1),
           "i64": (-2**63, 2**63 - 1), "u64": (0, 2**64 - 1)}


class LaunchSpecError(Exception):
    pass


# Deterministic and nonzero: a writable `T*` may be in-place, and all-zero data could hide a
# regression in both runs of a capture pair. 3 is exact in every dtype and neither identity.
OUTPUT_DEFAULT_INIT = {"fill": 3}


def _norm3(v, what):
    if isinstance(v, int):
        t = (v, 1, 1)
    elif isinstance(v, (list, tuple)) and 1 <= len(v) <= 3 and all(isinstance(x, int) for x in v):
        t = tuple(v) + (1,) * (3 - len(v))
    else:
        raise LaunchSpecError(f"{what} must be an int or a list of 1-3 ints, got {v!r}")
    if any(x <= 0 for x in t):
        raise LaunchSpecError(f"{what} dims must be positive, got {t}")
    return t


def _fill_bytes(buf, default_init=None):
    """Little-endian bytes for one buffer from `init`, dtype and shape; `default_init` when there is
    none."""
    if default_init is None:
        default_init = {"zero": True}
    if buf["dtype"] not in _DT:
        raise LaunchSpecError(f"unknown dtype {buf['dtype']!r} (one of {sorted(_DT)})")
    code, width = _DT[buf["dtype"]]
    n = prod(buf["shape"]) if buf["shape"] else 1
    init = buf.get("init", default_init)
    if "zero" in init:
        return b"\x00" * (n * width)
    if "file" in init:
        with open(init["file"], "rb") as _f:
            data = _f.read()
        if len(data) != n * width:
            raise LaunchSpecError(f"init file {init['file']!r} is {len(data)}B, expected {n*width}B")
        return data
    if "fill" in init:
        vals = [init["fill"]] * n
    elif "arange" in init:
        start, step = init["arange"]
        vals = [start + i * step for i in range(n)]
    else:
        raise LaunchSpecError(f"init must be zero/fill/arange/file, got {init!r}")
    return struct.pack(f"<{n}{code}", *vals)


class LaunchSpec:
    def __init__(self, d):
        if not isinstance(d, dict):
            raise LaunchSpecError("launch spec must be a JSON object")
        self.version = d.get("version", 1)
        self.kernel = d["kernel"]
        self.grid = _norm3(d.get("grid", 1), "grid")
        self.block = _norm3(d.get("block", 256), "block")
        self.smem = int(d.get("smem", 0))
        self.inputs = list(d.get("inputs", []))
        self.outputs = list(d.get("outputs", []))
        self.params = list(d["params"])
        names = [b["name"] for b in self.inputs + self.outputs]
        if len(names) != len(set(names)):
            raise LaunchSpecError(f"duplicate buffer name in inputs/outputs: {names}")
        known = set(names)
        for p in self.params:
            if isinstance(p, str):
                if p not in known:
                    raise LaunchSpecError(f"param {p!r} is not a declared input/output buffer")
            elif isinstance(p, dict) and "scalar" in p:
                s = p["scalar"]
                if s["dtype"] not in _CT:
                    raise LaunchSpecError(f"scalar dtype {s['dtype']!r} not one of {sorted(_CT)}")
                rng = _IRANGE.get(s["dtype"])
                if rng and not isinstance(s["value"], int):
                    raise LaunchSpecError(f"scalar dtype {s['dtype']} needs an integer value, got {s['value']!r}")
                if rng and not (rng[0] <= s["value"] <= rng[1]):
                    raise LaunchSpecError(f"scalar value {s['value']} out of range for {s['dtype']} {rng} "
                                          "(ctypes would silently wrap it)")
            else:
                raise LaunchSpecError(f"param must be a buffer name or {{'scalar':...}}, got {p!r}")
        # Gated read-back: outputs plus capture:true inputs. At least one is required, or the gate
        # is vacuously true.
        self.gated = list(self.outputs) + [b for b in self.inputs if b.get("capture")]
        if not self.gated:
            raise LaunchSpecError("launch spec declares no output (and no capture:true input) to read "
                                  "back — the master gate would be vacuously true; declare the result buffer")

    @classmethod
    def load(cls, path_or_dict):
        if isinstance(path_or_dict, (dict,)):
            return cls(path_or_dict)
        return cls(json.load(open(path_or_dict)))

    @property
    def n_warps(self):
        """Total warps (x-dim); the warpid trace buffer needs block.y == block.z == 1."""
        import math
        threads_per_block = self.block[0] * self.block[1] * self.block[2]
        blocks = self.grid[0] * self.grid[1] * self.grid[2]
        return blocks * math.ceil(threads_per_block / 32)


class Launcher:
    """Device allocations for one spec in a cuda_driver context, reused across runs."""
    def __init__(self, spec, cu):
        self.spec = spec
        self.cu = cu
        self.buffers = {}

    def setup(self):
        import cuda_driver as CD  # noqa: F401 (ensures the module is importable where used)
        for b in self.spec.inputs + self.spec.outputs:
            width = _DT[b["dtype"]][1]
            nb = (prod(b["shape"]) if b["shape"] else 1) * width
            ptr = self.cu.mem_alloc(nb)
            self.buffers[b["name"]] = (ptr, nb, b["dtype"])
        self.fill_inputs()
        self.fill_outputs()
        return self

    def fill_inputs(self):
        for b in self.spec.inputs:
            self.cu.htod(self.buffers[b["name"]][0], _fill_bytes(b))

    def fill_outputs(self):
        """Restore every output to its declared init (never zero: zeros mask a regression in both
        runs)."""
        for b in self.spec.outputs:
            self.cu.htod(self.buffers[b["name"]][0], _fill_bytes(b, OUTPUT_DEFAULT_INIT))

    def _params(self):
        import cuda_driver as CD
        out = []
        for p in self.spec.params:
            if isinstance(p, str):
                out.append(CD.CUdeviceptr(self.buffers[p][0]))
            else:
                s = p["scalar"]
                out.append(_CT[s["dtype"]](s["value"]))
        return out

    def run(self, cubin_bytes):
        """Load the cubin, restore all inputs and outputs, launch, sync, read back the gated
        buffers."""
        self.fill_inputs()
        self.fill_outputs()
        mod = self.cu.load_module(cubin_bytes)
        fn = self.cu.get_function(mod, self.spec.kernel)
        self.cu.launch(fn, self.spec.grid, self.spec.block, self._params(), self.spec.smem)
        self.cu.sync()
        return {b["name"]: self.cu.dtoh(self.buffers[b["name"]][0], self.buffers[b["name"]][1])
                for b in self.spec.gated}


def spec_from_signature(kernel_src, kernel, *, inputs, outputs, scalars, grid=None, block=256):
    """A launch-spec dict from a kernel's C signature, params mapped by role: `const T*` takes the
    next input, a writable pointer the next output, a scalar the next `scalars` value.
    `grid=None` is a 1-D grid of one thread per element and needs equal element counts. Anything
    ambiguous raises LaunchSpecError rather than mis-mapping. An in-place output buffer needs an
    explicit `init`."""
    m = re.search(rf"\b{re.escape(kernel)}\s*\(", kernel_src)
    if not m:
        raise LaunchSpecError(f"kernel {kernel!r} signature not found in the source")
    # Depth scan to the matching ')': `\(([^)]*)\)` stops early and can build a wrong spec whose
    # counts align.
    start, depth, end = m.end(), 1, -1
    for i in range(start, len(kernel_src)):
        c = kernel_src[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        raise LaunchSpecError(f"unbalanced '(' in the signature of kernel {kernel!r}")
    # Top-level commas only.
    raw, buf, depth = [], [], 0
    for c in kernel_src[start:end]:
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        if c == "," and depth == 0:
            raw.append("".join(buf)); buf = []
        else:
            buf.append(c)
    raw.append("".join(buf))
    raw = [p.strip() for p in raw if p.strip()]
    for pc in raw:
        if "(" in pc:
            # A parenthesized declarator has no role; its `*` would read as a writable pointer.
            raise LaunchSpecError(f"unsupported parameter {pc!r} in kernel {kernel!r}: "
                                  "parenthesized declarators cannot be role-mapped -- refusing "
                                  "rather than guessing an argument set")
    params, ii, oi, si = [], 0, 0, 0
    for pc in raw:
        is_ptr = "*" in pc
        # const before the * is a read-only input.
        is_input_ptr = is_ptr and re.search(r"\bconst\b", pc.split("*", 1)[0]) is not None
        if is_input_ptr:
            if ii >= len(inputs): raise LaunchSpecError(f"more input pointers than `inputs` at {pc!r}")
            params.append(inputs[ii]["name"]); ii += 1
        elif is_ptr:
            if oi >= len(outputs): raise LaunchSpecError(f"more output pointers than `outputs` at {pc!r}")
            params.append(outputs[oi]["name"]); oi += 1
        else:
            if si >= len(scalars): raise LaunchSpecError(f"more scalars than `scalars` at {pc!r}")
            params.append({"scalar": scalars[si]}); si += 1
    if (ii, oi, si) != (len(inputs), len(outputs), len(scalars)):
        raise LaunchSpecError(f"signature/args mismatch: consumed {ii}in/{oi}out/{si}scalar vs provided "
                              f"{len(inputs)}/{len(outputs)}/{len(scalars)}")
    blk = block if isinstance(block, list) else [block, 1, 1]
    if grid is None:
        # Sizing to the largest buffer mis-covers an output-indexed kernel (a [256] -> [8] reduction
        # writes out of bounds).
        counts = sorted({prod(b["shape"]) if b["shape"] else 1 for b in inputs + outputs})
        if len(counts) > 1:
            raise LaunchSpecError(
                f"grid=None (auto-grid) needs every input/output buffer to hold the SAME element "
                f"count, got {counts} for kernel {kernel!r}: with mismatched sizes no buffer provably "
                f"defines the kernel's index space, and a largest-buffer grid can launch excess "
                f"threads that read/write out of bounds (silent wrong trace) or too few (partial "
                f"trace). Pass an explicit grid= sized to the kernel's index space.")
        nmax = counts[0] if counts else 1
        grid = [(nmax + blk[0] - 1) // blk[0], 1, 1]
    spec = {"kernel": kernel, "grid": grid, "block": blk,
            "inputs": inputs, "outputs": outputs, "params": params}
    LaunchSpec(spec)  # Validate the mapping.
    return spec


def _selftest():
    """GPU-free: parse/validate + fill-byte anchors + normalization + error paths."""
    ok = True
    s = LaunchSpec({"kernel": "k", "grid": [8, 1, 1], "block": 32,
                    "inputs": [{"name": "x", "dtype": "f64", "shape": [4], "init": {"arange": [1.0, 0.5]}}],
                    "outputs": [{"name": "y", "dtype": "f64", "shape": [4]}],
                    "params": ["x", "y", {"scalar": {"dtype": "i32", "value": 4}}]})
    ok &= s.block == (32, 1, 1) and s.grid == (8, 1, 1)
    ok &= s.n_warps == 8
    ok &= _fill_bytes(s.inputs[0]) == struct.pack("<4d", 1.0, 1.5, 2.0, 2.5)
    ok &= _fill_bytes({"dtype": "f64", "shape": [3], "init": {"zero": True}}) == b"\x00" * 24
    ok &= _fill_bytes({"dtype": "i32", "shape": [2], "init": {"fill": 7}}) == struct.pack("<2i", 7, 7)
    # n_warps with a partial block.
    ok &= LaunchSpec({"kernel": "k", "block": [48, 1, 1], "grid": [2, 1, 1],
                      "outputs": [{"name": "y", "dtype": "f64", "shape": [1]}], "params": []}).n_warps == 4
    # A capture:true input is gated even with no outputs.
    sc = LaunchSpec({"kernel": "k", "inputs": [{"name": "x", "dtype": "f64", "shape": [2],
                     "init": {"zero": True}, "capture": True}], "params": ["x"]})
    ok &= [b["name"] for b in sc.gated] == ["x"]
    for bad in [
        {"kernel": "k", "outputs": [{"name": "y", "dtype": "f64", "shape": [1]}], "params": ["z"]},
        {"kernel": "k", "block": [1, 2, 3, 4], "params": []},
        {"kernel": "k", "inputs": [{"name": "a", "dtype": "f64", "shape": [1]}],
         "outputs": [{"name": "a", "dtype": "f64", "shape": [1]}], "params": []},
        {"kernel": "k", "outputs": [{"name": "y", "dtype": "f64", "shape": [1]}],
         "params": [{"scalar": {"dtype": "f128", "value": 1}}]},
        {"kernel": "k", "inputs": [{"name": "x", "dtype": "f64", "shape": [1]}], "params": ["x"]},
        {"kernel": "k", "outputs": [{"name": "y", "dtype": "f64", "shape": [1]}],
         "params": [{"scalar": {"dtype": "u32", "value": 2**32}}]},
        {"kernel": "k", "outputs": [{"name": "y", "dtype": "f64", "shape": [1]}],
         "params": [{"scalar": {"dtype": "i32", "value": 2**31}}]},
        {"kernel": "k", "outputs": [{"name": "y", "dtype": "f64", "shape": [1]}],
         "params": [{"scalar": {"dtype": "i32", "value": 1.5}}]},
    ]:
        try:
            LaunchSpec(bad); ok = False; print("  did not reject:", bad)
        except LaunchSpecError:
            pass
    try:
        _fill_bytes({"dtype": "f64", "shape": [2], "init": {"file": "/nonexistent-xyz.bin"}}); ok = False
    except (LaunchSpecError, FileNotFoundError):
        pass
    # spec_from_signature: params by role.
    mul = 'extern "C" __global__ void k(const float *in0, float *out0, float s, unsigned int n){}'
    sig = spec_from_signature(mul, "k",
                              inputs=[{"name": "in0", "dtype": "f32", "shape": [64], "init": {"arange": [1.0, 0.5]}}],
                              outputs=[{"name": "out0", "dtype": "f32", "shape": [64]}],
                              scalars=[{"dtype": "f32", "value": 2.0}, {"dtype": "u32", "value": 64}], block=64)
    ok &= sig["params"] == ["in0", "out0", {"scalar": {"dtype": "f32", "value": 2.0}},
                            {"scalar": {"dtype": "u32", "value": 64}}]
    ok &= sig["grid"] == [1, 1, 1] and sig["block"] == [64, 1, 1]
    # `T* const` (writable data) is an output.
    two_in = 'extern "C" __global__ void g(float* const y, const double* a, const double* b, int n){}'
    sig2 = spec_from_signature(two_in, "g",
                               inputs=[{"name": "a", "dtype": "f64", "shape": [8]},
                                       {"name": "b", "dtype": "f64", "shape": [8]}],
                               outputs=[{"name": "y", "dtype": "f64", "shape": [8]}],
                               scalars=[{"dtype": "i32", "value": 8}])
    ok &= sig2["params"] == ["y", "a", "b", {"scalar": {"dtype": "i32", "value": 8}}]
    # A count mismatch fails loud.
    try:
        spec_from_signature(mul, "k", inputs=[], outputs=[{"name": "out0", "dtype": "f32", "shape": [64]}],
                            scalars=[{"dtype": "f32", "value": 2.0}, {"dtype": "u32", "value": 64}]); ok = False
    except LaunchSpecError:
        pass
    ok &= _selftest_output_init()
    ok &= _selftest_sig_parens()
    ok &= _selftest_auto_grid()
    print(f"launch_spec selftest {'PASS' if ok else 'FAIL'} "
          "(parse/validate/fill/normalize/errors/sig-adapter/output-init/sig-parens/auto-grid)")
    return 0 if ok else 1


def _selftest_sig_parens():
    """Matching-paren scan: a function-pointer param refuses (naming the full declarator), an
    unbalanced '(' refuses, and parens in the body are ignored."""
    ok = True
    # (a) roles truncate and counts align: must still refuse.
    fp = 'extern "C" __global__ void k(const float* in, float (*f)(float), float* out, int n){ }'
    try:
        spec_from_signature(fp, "k", inputs=[{"name": "in", "dtype": "f32", "shape": [8]}],
                            outputs=[{"name": "out", "dtype": "f32", "shape": [8]}], scalars=[])
        ok = False; print("  sig-parens: fnptr signature built a (wrong) spec instead of refusing")
    except LaunchSpecError as e:
        ok &= "float (*f)(float)" in str(e)
    # (b) A comma inside the fnptr arg list is not a separator.
    fp2 = 'extern "C" __global__ void g(float* out, int (*cmp)(int, int), int n){ }'
    try:
        spec_from_signature(fp2, "g", inputs=[], outputs=[{"name": "out", "dtype": "f32", "shape": [4]}],
                            scalars=[{"dtype": "i32", "value": 4}])
        ok = False; print("  sig-parens: fnptr-with-comma signature did not refuse")
    except LaunchSpecError as e:
        ok &= "int (*cmp)(int, int)" in str(e)
    # (c) Unbalanced '(' refuses.
    try:
        spec_from_signature('__global__ void h(const float* in, float* out', "h",
                            inputs=[{"name": "in", "dtype": "f32", "shape": [4]}],
                            outputs=[{"name": "out", "dtype": "f32", "shape": [4]}], scalars=[])
        ok = False; print("  sig-parens: unbalanced '(' did not refuse")
    except LaunchSpecError as e:
        ok &= "unbalanced" in str(e)
    # (d) Parens in the body are ignored.
    body = ('extern "C" __global__ void m(const float* in, float* out, int n)'
            '{ int i = threadIdx.x; if (i < n) out[i] = in[i]; }')
    sigd = spec_from_signature(body, "m", inputs=[{"name": "in", "dtype": "f32", "shape": [4]}],
                               outputs=[{"name": "out", "dtype": "f32", "shape": [4]}],
                               scalars=[{"dtype": "i32", "value": 4}])
    ok &= sigd["params"] == ["in", "out", {"scalar": {"dtype": "i32", "value": 4}}]
    if not ok:
        print("  sig-parens regression lock FAILED (matching-paren scan / fnptr refusal)")
    return ok


def _selftest_auto_grid():
    """Auto-grid rule: an output-indexed reduction refuses, an explicit grid= is honored, equal
    counts with different shapes auto-grid, scalars never enter the check."""
    ok = True
    src = ('extern "C" __global__ void rsum(const double* in0, double* out0, int n_out){'
           '  int i = blockIdx.x*blockDim.x + threadIdx.x;'
           '  double s = 0.0; for (int j = 0; j < 32; ++j) s += in0[i*32 + j]; out0[i] = s; }')
    ins = [{"name": "in0", "dtype": "f64", "shape": [256], "init": {"arange": [1.0, 1.0]}}]
    outs = [{"name": "out0", "dtype": "f64", "shape": [8]}]
    scal = [{"dtype": "i32", "value": 8}]
    # (a) 256 threads for 8 elements: verified OOB writes on GPU.
    try:
        spec_from_signature(src, "rsum", inputs=ins, outputs=outs, scalars=scal, block=32)
        ok = False; print("  auto-grid: mismatched buffer sizes did not refuse (built a spec)")
    except LaunchSpecError as e:
        ok &= "[8, 256]" in str(e) and "explicit grid" in str(e)
    # (b) The explicit grid escape hatch.
    s = spec_from_signature(src, "rsum", inputs=ins, outputs=outs, scalars=scal, grid=[1], block=32)
    ok &= s["grid"] == [1]
    # (c)+(d) Equal counts across shapes, plus scalars.
    mul = 'extern "C" __global__ void k(const float *a, float *y, float s, unsigned int n){}'
    s2 = spec_from_signature(mul, "k", inputs=[{"name": "a", "dtype": "f32", "shape": [8, 8]}],
                             outputs=[{"name": "y", "dtype": "f32", "shape": [64]}],
                             scalars=[{"dtype": "f32", "value": 2.0}, {"dtype": "u32", "value": 64}],
                             block=32)
    ok &= s2["grid"] == [2, 1, 1]
    if not ok:
        print("  auto-grid regression lock FAILED (mismatched-size refusal / explicit-grid hatch)")
    return ok


class _FakeCu:
    """cuda_driver.Cuda stand-in: memory is a dict, launches are no-ops."""
    def __init__(self):
        self.mem, self._next = {}, 0x1000
    def mem_alloc(self, nb):
        p = self._next; self._next += max(nb, 1); self.mem[p] = b"\xcd" * nb; return p
    def htod(self, ptr, data):
        self.mem[ptr] = bytes(data)
    def memset_d8(self, ptr, val, nb):
        self.mem[ptr] = bytes([val]) * nb
    def load_module(self, cubin_bytes):
        return object()
    def get_function(self, mod, name):
        return object()
    def launch(self, fn, grid, block, params, smem):
        pass
    def sync(self):
        pass
    def dtoh(self, ptr, nb):
        return self.mem[ptr][:nb]


def _selftest_output_init():
    """Output state: run() restores declared init every run, init-less outputs get the nonzero
    default, and the restore is byte-identical across runs."""
    import sys, types
    ok = True
    # (b) No-init output -> OUTPUT_DEFAULT_INIT; an explicit init wins.
    ok &= _fill_bytes({"dtype": "f64", "shape": [2]}, OUTPUT_DEFAULT_INIT) == struct.pack("<2d", 3.0, 3.0)
    ok &= _fill_bytes({"dtype": "u8", "shape": [3]}, OUTPUT_DEFAULT_INIT) == b"\x03\x03\x03"
    ok &= _fill_bytes({"dtype": "f64", "shape": [2], "init": {"zero": True}}, OUTPUT_DEFAULT_INIT) == b"\x00" * 16
    # In-place adapter: writable `double*` -> outputs[0].
    src = 'extern "C" __global__ void scale_(double* data, double* scratch, int n){}'
    spec = spec_from_signature(src, "scale_", inputs=[],
                               outputs=[{"name": "data", "dtype": "f64", "shape": [4],
                                         "init": {"arange": [1.0, 0.5]}},
                                        {"name": "noinit", "dtype": "f64", "shape": [4]}],
                               scalars=[{"dtype": "i32", "value": 4}])
    ok &= spec["params"][0] == "data" and spec["outputs"][0].get("init") == {"arange": [1.0, 0.5]}
    # (a)+(c) run() twice on a fake driver.
    stubbed = "cuda_driver" not in sys.modules
    if stubbed:
        sys.modules["cuda_driver"] = types.SimpleNamespace(CUdeviceptr=int)
    try:
        L = Launcher(LaunchSpec(spec), _FakeCu()).setup()
        arange = struct.pack("<4d", 1.0, 1.5, 2.0, 2.5)
        r1 = L.run(b"")
        r2 = L.run(b"")
        ok &= r1["data"] == arange
        ok &= r1["noinit"] == struct.pack("<4d", 3.0, 3.0, 3.0, 3.0)
        ok &= r1 == r2
    finally:
        if stubbed:
            del sys.modules["cuda_driver"]
    if not ok:
        print("  output-init regression lock FAILED (in-place/RMW outputs must start from declared init)")
    return ok


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        raise SystemExit(_selftest())
    print(__doc__)
