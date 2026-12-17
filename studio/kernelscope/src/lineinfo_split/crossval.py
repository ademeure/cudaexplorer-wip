"""Cross-validation: the source-level value trace against an independent SASS-level capture.

The source trace (``trace.run_trace``) records per (sub_id, thread, iter); the SASS vtrace
(sass_isa ``tools/sass_vtrace.py``) dumps every GPR-producing instruction's destination per
lane. The splitter's provenance map plus ``regmap.build_register_map`` map each sub-expression
to (PC, home register), and traced bits are compared to the lane dump. A part whose mapping is
not exact is skipped with a stated reason, never compared or dropped silently.

Inputs replicate the source trace's fills, and both sides report every buffer seed's sha256;
any difference refuses (``seed-mismatch``). Pointer-typed parts are skipped (addresses differ).
Kernels run on the KernelBox boundary (docs/KBOX_BOUNDARY.md): ``--instrument`` appends the dump
to one of the kernel's own output buffers (the carrier), and the reference cubin, the
instrumented cubin and the source trace ride one ``run_cubin_batch`` on one GPU.
"""
from __future__ import annotations

import json
import hashlib
import inspect
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
from rsi_core import paths as _paths
from rsi_core.mathmode import with_default_math

from . import nvtools, regmap, sasstext, sasspatch, stages
from .clang_setup import defines_to_flags
from .splitter import split_source
from .trace import deterministic_input_model, _kernel_params
from .pipeline import _trace_part_map
from .run_dirs import run_dir
from . import _extern, kbox_client
from rsi_core import mcp as _mcp
from .kbox_client import KboxMcpError
from .trace_inputs import NTHREAD_SCALARS, seed_array, seed_bytes_refusal
from .mcp_exec import (SeedEncoder, cubin_wire, fit_inline_promotions,
                       _RETURN_INLINE_MAX, fold_remote,
                       _ref_rejected, _stale_staged_shas)
from .mcp_result import _decode_output, run_provenance

def nv_tools_dir() -> str:
    return _extern.tools_dir()


def cuda_edit_path() -> str:
    return _extern.cuda_edit_path()


def _sass_serve_bin() -> Optional[str]:
    """The assembler's resident engine (rsi_core.paths.sass_bin, the one finder), or None."""
    try:
        return _paths.sass_bin()
    except _paths.Unresolved:
        return None


def _externals_present() -> Tuple[bool, str]:
    """Host-side tooling probe (sass-isa modules, a schema, the assembler, cuda-edit, CUDA)."""
    try:
        td = nv_tools_dir()
        root = sasspatch.solver_root()
        cuda_edit = cuda_edit_path()
    except _extern.Unresolved as e:
        return False, str(e)
    for f in ("sass_vtrace.py", "sass_edit.py", "sass_assemble.py"):
        if not os.path.exists(os.path.join(td, f)):
            return False, f"missing {f} in {td} (set SASS_ISA_TOOLS)"
    if not sasspatch.available_schema_names():
        return False, ("no sass-isa schema installed under "
                       f"{os.path.join(root, 'schemas')}")
    if _sass_serve_bin() is None:
        try:
            _paths.sass_bin()
        except _paths.Unresolved as e:   # its own words name what to set or build
            return False, f"sass serve binary not found or refused: {e}"
    if not os.path.exists(cuda_edit):
        return False, f"missing cuda-edit binary at {cuda_edit} (set CUDA_EDIT)"
    for exe in ("nvcc", "nvdisasm", "cuobjdump"):
        # CUDA_BIN, never a hardcoded /usr/local/cuda
        from .nvtools import CUDA_BIN
        if not shutil.which(exe) and not os.path.exists(
                os.path.join(CUDA_BIN, exe)):
            return False, f"missing {exe}"
    return True, ""


def available() -> Tuple[bool, str]:
    """(ok, reason): host tooling present and a KernelBox boundary configured
    (``rsi_core.mcp.configured()``, no network)."""
    ok, why = _mcp.configured()
    if not ok:
        return False, ("value cross-validation runs the kernel on the "
                       f"KernelBox MCP boundary and none is configured: {why}")
    ok, why = _externals_present()
    if not ok:
        return False, why
    return True, ""


def _schema_path_for(arch: str) -> Tuple[Optional[str], str]:
    """The installed sass-isa schema for a cubin target, or (None, why)."""
    name = sasspatch.schema_for_target(arch)
    if name is None:
        return None, (f"no unambiguous sass-isa schema for {arch!r} (installed: "
                      f"{sasspatch.available_schema_names()})")
    return os.path.join(sasspatch.solver_root(), "schemas", name,
                        "schema.json"), ""


def canon_arch_name(arch: str) -> str:
    """``sm_120a``/``SM120a``/``sm_120`` -> bare ``sm_<n>``."""
    m = re.match(r"(?i)sm_?(\d+)", str(arch or ""))
    return f"sm_{m.group(1)}" if m else str(arch)


# Inputs: buffers take trace_inputs.seed_array's fill, NTHREAD_SCALARS scalars nthreads and
# other scalars 1. The per-run seed-hash check proves the bytes match.

_BASE_DTYPE = {
    "float": "f32", "double": "f64", "int": "i32", "unsigned int": "u32",
    "unsigned": "u32", "long": "i64", "long long": "i64",
    "unsigned long": "u64", "unsigned long long": "u64", "size_t": "u64",
    "char": "i8", "unsigned char": "u8", "short": "i16", "unsigned short": "u16",
}
_NP_DTYPE = {"f32": np.float32, "f64": np.float64, "i32": np.int32, "u32": np.uint32,
             "i64": np.int64, "u64": np.uint64, "i8": np.int8, "u8": np.uint8,
             "i16": np.int16, "u16": np.uint16}
#: element dtype -> _seed_array kind; integer buffers take the ramp
_SEED_KIND = {"f32": "f", "f64": "d"}


def _seed_array(base: str, pi: int, cap: int) -> Optional[np.ndarray]:
    """The source trace's fill for pointer param ``pi``, or None for an unsupported type."""
    dt = _BASE_DTYPE.get(base)
    if dt is None:
        return None
    return seed_array(_SEED_KIND.get(dt, "i"), cap, pi, _NP_DTYPE[dt])


def _seed_refusal(params, kernel: str, grid, block) -> Optional[str]:
    """The trace's host seed-bytes cap (``trace_inputs.seed_bytes_refusal``) over the buffers
    :func:`_build_launch_spec` would seed, asked before any is built."""
    nthreads = grid[0] * grid[1] * grid[2] * block[0] * block[1] * block[2]
    sizes = []
    for t, _name in params:
        if t.endswith("*") or "[" in t:
            dt = _BASE_DTYPE.get(
                t.replace("const", "").replace("*", "").strip() or "char")
            if dt is not None:
                sizes.append(np.dtype(_NP_DTYPE[dt]).itemsize)
    return seed_bytes_refusal(kernel, sizes, max(4096, nthreads))


def tensor_map_refusal(params) -> Optional[str]:
    """Why a by-value CUtensorMap kernel cannot launch here (only a plan binds a TMA
    descriptor, docs/LAUNCH_PLAN.md §1.7), or None."""
    from .abi import tensor_map_param
    for pi, (t, name) in enumerate(params or ()):
        if tensor_map_param(t):
            return (f"parameter {pi} ('{t} {name}') is a CUtensorMap: the "
                    "cross-validation capture launches from the signature "
                    "alone, with its own deterministic inputs and no launch "
                    "plan, and only a launch plan binds a TMA descriptor. "
                    "The SASS trace and the CUDA "
                    "trace bind it from the plan.")
    return None


def _build_launch_spec(params, kernel: str, grid, block, workdir: str) -> Optional[dict]:
    """Launch spec replicating the source trace's buffers and scalars. Past the seed cap it
    raises ValueError (``_cross_validate`` refuses first)."""
    why = _seed_refusal(params, kernel, grid, block)
    if why is not None:
        raise ValueError(why)
    nthreads = grid[0] * grid[1] * grid[2] * block[0] * block[1] * block[2]
    cap = max(4096, nthreads)
    inputs, outputs, spec_params = [], [], []
    for pi, (t, name) in enumerate(params):
        nm = name or f"p{pi}"
        if t.endswith("*") or "[" in t:
            base = t.replace("const", "").replace("*", "").strip() or "char"
            arr = _seed_array(base, pi, cap)
            dt = _BASE_DTYPE.get(base)
            if arr is None or dt is None:
                return None                             # unsupported param type
            fpath = os.path.join(workdir, f"seed_{pi}_{nm}.bin")
            with open(fpath, "wb") as fh:
                arr.tofile(fh)          # its bytes, not a copy of them first
            buf = {"name": nm, "dtype": dt, "shape": [cap], "init": {"file": fpath}}
            is_const = re.search(r"\bconst\b", t.split("*", 1)[0]) is not None
            (inputs if is_const else outputs).append(buf)
            spec_params.append(nm)
        else:
            tt = t.replace("const", "").strip()
            if tt in NTHREAD_SCALARS:
                sd = _BASE_DTYPE.get(tt, "i32")
                spec_params.append({"scalar": {"dtype": sd, "value": nthreads}})
            elif tt in _BASE_DTYPE:
                sd = _BASE_DTYPE[tt]
                val = 1.0 if sd in ("f32", "f64") else 1
                spec_params.append({"scalar": {"dtype": sd, "value": val}})
            else:
                return None
    if not outputs:
        return None                                     # gate needs a read-back buffer
    return {"version": 1, "kernel": kernel, "grid": list(grid), "block": list(block),
            "smem": 0, "inputs": inputs, "outputs": outputs, "params": spec_params}


_VTRACE_TOOL_TIMEOUT = 300    # host-side instrument / decode subprocess
_VTRACE_EVAL_TIMEOUT_S = 5.0  # the kernel itself; a hang is a worker watchdog kill


class VtraceUnsupported(RuntimeError):
    """A by-design refusal (kernel shape, dump over the return cap): ``vtrace-unsupported``,
    never a mismatch."""


def _vtrace_tool(args: List[str], timeout: int = _VTRACE_TOOL_TIMEOUT):
    """Run ``sass_vtrace.py <args>`` host-side; exit 2 is its named refusal."""
    td = nv_tools_dir()
    env = nvtools._repo_tool_env(extra={"CUDA_EDIT": cuda_edit_path()})
    bin_ = _sass_serve_bin()
    if bin_:
        # every engine name, so no alias the child inherits names another file
        for name, value in _paths.sass_bin_env(bin_).items():
            env.setdefault(name, value)
    try:
        r = subprocess.run([sys.executable, os.path.join(td, "sass_vtrace.py")]
                           + list(args), capture_output=True, text=True,
                           env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError("sass_vtrace %s exceeded the %ds timeout"
                           % (args[0], timeout))
    if r.returncode == 2:
        last = [ln for ln in r.stderr.strip().splitlines() if ln.strip()]
        raise VtraceUnsupported(last[-1] if last else "sass_vtrace refused")
    if r.returncode != 0:
        raise RuntimeError("sass_vtrace %s failed (rc=%d):\n%s"
                           % (args[0], r.returncode, nvtools.clip_stderr(r.stderr, 2000, 800)))
    return r


def _spec_buffers(spec: dict) -> List[dict]:
    """The spec's pointer params in parameter order: ``{name, dtype, param, const, path, nbytes}``."""
    by_name = {}
    for b in spec.get("inputs", []):
        by_name[b["name"]] = dict(b, const=True)
    for b in spec.get("outputs", []):
        by_name[b["name"]] = dict(b, const=False)
    out = []
    for pi, p in enumerate(spec["params"]):
        if isinstance(p, str):
            b = by_name[p]
            path = b["init"]["file"]
            out.append({"name": p, "dtype": b["dtype"], "param": pi,
                        "const": b["const"], "path": path,
                        "nbytes": os.path.getsize(path)})
    return out


def spec_seed_hashes(spec: dict) -> List[dict]:
    """sha256 of every buffer seed the spec ships, by parameter index."""
    out = []
    for b in _spec_buffers(spec):
        with open(b["path"], "rb") as fh:
            raw = fh.read()
        out.append({"param": b["param"], "name": b["name"], "nbytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest()})
    return out


#: spec dtype -> the run_cubin@1 wire name, for buffer elements and scalars
_WIRE = {"f32": "float32", "f64": "float64", "i32": "int32", "u32": "uint32",
         "i64": "int64", "u64": "uint64", "i8": "int8", "u8": "uint8",
         "i16": "int16", "u16": "uint16"}


class VtraceCapture:
    """Host half of one remote SASS capture: the split cubin is instrumented so the dump rides
    in the first non-const pointer buffer, and the reference and instrumented ``run_cubin@1``
    items share the seeded buffers. The dispatcher hands both results to :meth:`finish`, which
    applies the fidelity gate and decodes. Dump size is bounded by the two-tier return cap
    (docs/RUN_CAPS.md); larger is refused with the size and the knob."""

    def __init__(self, cubin_path: str, spec: dict, workdir: str, *, arch: str,
                 max_slots: int = 512, classes=("gpr",), window=None, only=None,
                 timeout: float = _VTRACE_EVAL_TIMEOUT_S):
        self.cubin_path = cubin_path
        self.spec = spec
        self.workdir = workdir
        self.arch = arch
        self.max_slots = int(max_slots)
        self.classes = tuple(classes)
        self.window = window
        self.only = only
        self.kernel = spec["kernel"]
        grid, block = spec["grid"], spec["block"]
        if grid[1] != 1 or grid[2] != 1 or block[1] != 1 or block[2] != 1:
            # the instrumentation partitions the side buffer by x-only warp id
            raise VtraceUnsupported(
                "SASS-level capture needs an x-only grid/block (2D/3D warp "
                "partitioning is not supported; fail-loud rather than "
                "mislabel warps)")
        self.n_warps = grid[0] * ((block[0] + 31) // 32)
        self.block_dim = block[0]
        bufs = _spec_buffers(spec)
        if not bufs:
            raise VtraceUnsupported("no pointer parameter to carry the dump")
        carriers = [b for b in bufs if not b["const"]]
        if not carriers:
            raise VtraceUnsupported("no non-const pointer parameter to carry the dump")
        self.carrier = carriers[0]
        self.bufs = bufs
        self.seeds = spec_seed_hashes(spec)
        schema, why = _schema_path_for(arch)
        if schema is None:
            raise VtraceUnsupported(why)
        os.makedirs(workdir, exist_ok=True)
        cfg = {
            "cubin": os.path.abspath(cubin_path), "kernel": self.kernel,
            "arch": arch, "schema": schema, "cuda_edit": cuda_edit_path(),
            "carrier_ordinal": self.carrier["param"],
            "payload_bytes": self.carrier["nbytes"],
            "n_warps": self.n_warps, "block_dim": self.block_dim,
            "max_slots": self.max_slots, "classes": list(self.classes),
            "window": list(window) if window else None,
            "only": sorted(only) if only else None,
            "out_dir": os.path.join(workdir, "vtrace"),
        }
        cfg_path = os.path.join(workdir, "vt_instrument.json")
        with open(cfg_path, "w") as fh:
            json.dump(cfg, fh)
        with stages.span("instrument"):
            _vtrace_tool(["--instrument", cfg_path])
        with open(os.path.join(cfg["out_dir"], "layout.json")) as fh:
            self.layout = json.load(fh)
        self.layout_path = os.path.join(cfg["out_dir"], "layout.json")
        with open(os.path.join(cfg["out_dir"], "inst.cubin"), "rb") as fh:
            self.inst_cubin = fh.read()
        with open(cubin_path, "rb") as fh:
            self.ref_cubin = fh.read()
        self.timeout = float(timeout)
        self._build_items()

    def _build_items(self) -> None:
        from .mcp_trace import _MAX_TRACE_VOLUME_RETURN_BYTES, trace_return_bytes
        try:
            enc = SeedEncoder(self.kernel)
        except KboxMcpError as e:
            raise RuntimeError(f"{e.stage}: {e}")
        self.enc = enc
        lay = self.layout
        total = int(lay["total_bytes"])
        payload = int(lay["payload_bytes"])
        if enc.return_volume:
            cap, knob = _MAX_TRACE_VOLUME_RETURN_BYTES, "KBOX_TRACE_VOLUME_RETURN_BYTES"
        elif kbox_client.inline_only():
            # the private remote transport and a storeless KernelBox take no volume return, so the
            # dump rides inline up to the trace's inline cap there (mcp_trace.trace_return_bytes)
            cap, knob = trace_return_bytes(), "the ephemeral inline return cap"
        else:
            cap = _RETURN_INLINE_MAX
            knob = ("KBOX_RETURN_INLINE_MAX_BYTES (this worker has no "
                    "task-store volume return)")
        if total > cap:
            raise VtraceUnsupported(
                f"the SASS dump would be {total // 1024} KiB ({self.n_warps} "
                f"warp(s) x {self.max_slots} slots x {lay['slot_bytes']} B + a "
                f"{payload // 1024} KiB payload) — over the {cap // 1024} KiB "
                f"return cap ({knob}); lower max_slots or the launch")
        outputs, expects, kparams = [], [], []
        self.out_index = {}
        for b in self.bufs:
            with open(b["path"], "rb") as fh:
                raw = fh.read()
            is_carrier = b["param"] == self.carrier["param"]
            if is_carrier:
                raw = raw + bytes(total - len(raw))     # zeroed dump region
            wire, exp = enc.seed(raw, out_index=len(outputs))
            elem = _WIRE[b["dtype"]]
            esz = np.dtype(elem).itemsize
            if len(raw) % esz:
                raise VtraceUnsupported(
                    f"carrier {b['name']}: {len(raw)} bytes is not a multiple "
                    f"of its {esz}-byte element")
            outputs.append({"spec": f"{elem};n={len(raw) // esz}",
                            "seed": wire, "return": {"mode": "none"}})
            expects.append(exp)
            self.out_index[b["param"]] = len(outputs) - 1
        nthreads = None
        for p in self.spec["params"]:
            if isinstance(p, str):
                pi = next(b["param"] for b in self.bufs if b["name"] == p)
                kparams.append({"ptr": "output", "idx": self.out_index[pi]})
            else:
                sc = p["scalar"]
                kparams.append({"scalar": _WIRE[sc["dtype"]],
                                "value": sc["value"]})
        ci = self.out_index[self.carrier["param"]]
        self.carrier_out = ci
        # The reference returns the carrier payload (compared byte for byte), the instrumented
        # run payload + dump; other buffers are gated on the worker's full-buffer sha256.
        ret_ref = enc.return_block(payload)
        ret_inst = enc.return_block(total)
        self.returns = {"ref": ret_ref, "inst": ret_inst}
        self.expects = expects
        self._outputs = outputs
        self._kparams = kparams
        self.items = [self._item(self.ref_cubin, ret_ref),
                      self._item(self.inst_cubin, ret_inst)]
        # The instrumented build is judged against the reference, so the two may not share a
        # context their state outlives; rewire keeps the key.
        from .context_policy import item_runs, keep_apart, mark_apart
        self.session_marks = keep_apart(item_runs(self.items))
        mark_apart(self.session_marks, self.items, [])
        self.cubin_sha256 = {"ref": hashlib.sha256(self.ref_cubin).hexdigest(),
                             "inst": hashlib.sha256(self.inst_cubin).hexdigest()}

    def _item(self, cubin: bytes, carrier_ret: dict) -> dict:
        outs = [dict(o) for o in self._outputs]
        outs[self.carrier_out] = dict(outs[self.carrier_out], **{"return": carrier_ret})
        return {
            "cubins": [self.enc.cubin(cubin)],
            "func_names": [self.kernel],
            "plan": {"steps": [{
                "kernel": 0, "grid": list(self.spec["grid"]),
                "block": list(self.spec["block"]),
                "smem": int(self.spec.get("smem") or 0),
                "params": list(self._kparams), "clear_outputs": False}]},
            "outputs": outs,
            "n": max(int(b["nbytes"]) for b in self.bufs),
            "eval_timeout_s": min(max(self.timeout, 0.1) + 5.0, 60.0),
        }

    def rewire(self) -> List[dict]:
        """Fresh cubin wire forms after a stale-staging forget; called on every attempt."""
        self.items[0]["cubins"] = [cubin_wire(self.ref_cubin)]
        self.items[1]["cubins"] = [cubin_wire(self.inst_cubin)]
        return self.items

    def finish(self, results: List[dict]) -> dict:
        """Two results (reference, instrumented) -> the vt dict for the comparison."""
        from .mcp_result import check_seed_echo
        if len(results) != 2:
            raise RuntimeError(f"expected 2 capture results, got {len(results)}")
        ref, inst = results
        for label, res in (("reference", ref), ("instrumented", inst)):
            if res.get("ok") is not True:
                why = res.get("error") or "execution failed"
                from .mcp_result import _failure_hint, person_limit_of
                hint = _failure_hint(why, instrumented=label == "instrumented",
                                     envelope=res.get("_envelope"),
                                     person_limit=person_limit_of(res))
                raise RuntimeError(
                    f"the {label} kernel did not complete on the boundary: "
                    f"{why}{hint}. There is no partial capture")
            bad = check_seed_echo(res, self.expects)
            if bad is not None:
                raise RuntimeError(f"{label} run: {bad}")
            if getattr(self, "session_marks", None):
                from .mcp_result import session_echo_refusal
                echo = session_echo_refusal(res, dict(self.session_marks))
                if echo is not None:
                    raise RuntimeError(f"{label} run: {echo[0]}")
        ro, io = ref.get("outputs") or [], inst.get("outputs") or []
        if len(ro) != len(self._outputs) or len(io) != len(self._outputs):
            raise RuntimeError("the worker returned %d/%d outputs for %d buffers"
                               % (len(ro), len(io), len(self._outputs)))
        payload = int(self.layout["payload_bytes"])
        gate_detail = []
        with stages.span(stages.DECODE):
            try:
                ref_bytes = _decode_output(ro[self.carrier_out])
                inst_bytes = _decode_output(io[self.carrier_out])
            except KboxMcpError as e:
                raise RuntimeError(f"{e.stage}: carrier readback: {e}")
        if len(ref_bytes) < payload or len(inst_bytes) < self.layout["total_bytes"]:
            raise RuntimeError(
                "carrier readback is short: reference %d/%d, instrumented %d/%d "
                "bytes" % (len(ref_bytes), payload, len(inst_bytes),
                           self.layout["total_bytes"]))
        if ref_bytes[:payload] != inst_bytes[:payload]:
            gate_detail.append(f"carrier {self.carrier['name']} payload differs")
        for b in self.bufs:
            oi = self.out_index[b["param"]]
            if oi == self.carrier_out:
                continue
            hr, hi = ro[oi].get("sha256"), io[oi].get("sha256")
            if not hr or not hi:
                gate_detail.append(f"{b['name']}: the worker returned no digest")
            elif hr != hi:
                gate_detail.append(f"{b['name']}: sha256 differs")
        gate_ok = not gate_detail
        dump_path = os.path.join(self.workdir, "vtrace", "carrier.bin")
        out_path = os.path.join(self.workdir, "vtrace", "decoded.json")
        with open(dump_path, "wb") as fh:
            fh.write(inst_bytes)
        with stages.span("vtrace-decode"):
            _vtrace_tool(["--decode", self.layout_path, dump_path, out_path])
        # the capture's evidence, which the verdict's workdir names: whoever ran it wrote it
        # (serve/kernel_marks.py)
        from rsi_core.io import note_written
        note_written(dump_path)
        note_written(out_path)
        with open(out_path) as fh:
            dec = json.load(fh)
        vt = decoded_to_vt(dec, self.layout)
        vt.update({
            "gate_ok": gate_ok, "gate_detail": gate_detail,
            "carrier": self.carrier["name"],
            "cubin_sha256": dict(self.cubin_sha256),
            "returns": dict(self.returns),
            "execution": run_provenance(inst),
        })
        return vt


def decoded_to_vt(dec: dict, layout: dict) -> dict:
    """``sass_vtrace.py --decode`` JSON + layout -> the vt dict; ``gate_ok`` is the caller's."""
    warps = {}
    for wk, wd in dec["warps"].items():
        slots = []
        for sl in wd["slots"]:
            sl = dict(sl)
            sl["lanes"] = {int(k): int(v) for k, v in sl["lanes"].items()}
            slots.append(sl)
        warps[int(wk)] = dict(wd, slots=slots)
    producers = [(o, cls, (tuple(tuple(r) for r in b) if isinstance(b, list) else b), w)
                 for o, cls, b, w in layout["producers"]]
    return {
        "warps": warps, "producers": producers,
        "sass_map": {int(k): v for k, v in (layout.get("sass_map") or {}).items()},
        "clamped": bool(dec.get("clamped")), "count": dec.get("count"),
        "n_warps": int(layout.get("n_warps") or dec.get("n_warps") or 1),
        "regcount": layout.get("regcount"),
        "window": layout.get("window"), "only": layout.get("only"),
        "layout": {k: layout.get(k) for k in
                   ("side_off", "side_bytes", "count_off", "total_bytes",
                    "payload_bytes", "slot_bytes", "max_slots", "n_warps",
                    "count", "count_why", "carrier_ordinal")},
    }


def dispatch_batch(build_items, gpu_type: Optional[str] = None) -> List[dict]:
    """One ``run_cubin_batch`` with the trace path's single stale-staging retry (an evicted
    staged cubin is refused recognisably, then items are rebuilt once). Raises KboxMcpError."""
    for attempt in (0, 1):
        items = build_items()
        n = len(items)
        who = _mcp.current_boundary_name() or "the boundary"
        stages.progress("dispatching",
                        f"{n} launch{'es' if n != 1 else ''} on "
                        f"{gpu_type or 'the selected GPU'}: one call to "
                        f"{who}, which queues, runs and returns them")
        try:
            with stages.span(stages.MCP) as mcp_span:
                fit_inline_promotions(items)
                results = kbox_client.run_cubin_batch(
                    items, gpu_type=gpu_type, posture=_mcp.posture())
        except KboxMcpError as e:
            blob = str(e) + " " + str(e.hint or "")
            stale = _stale_staged_shas(blob)
            if attempt == 0 and (stale or _ref_rejected(blob)):
                if _ref_rejected(blob):
                    kbox_client.forget_caps()
                for sha in stale:
                    kbox_client.forget_staged(sha)
                continue
            raise
        bad = [r for r in results if r.get("ok") is not True]
        if attempt == 0 and bad:
            stale = set()
            for r in bad:
                stale |= _stale_staged_shas(r)
            if stale or any(_ref_rejected(r) for r in bad):
                if any(_ref_rejected(r) for r in bad):
                    kbox_client.forget_caps()
                for sha in stale:
                    kbox_client.forget_staged(sha)
                # the retry runs on a container this reply already warmed: keep this one's state
                stages.note_container(results[0].get("timings"))
                continue
        if results:
            fold_remote(run_provenance(results[-1]), mcp_span)
        return results
    raise AssertionError("unreachable")     # pragma: no cover


def _run_vtrace(cubin: str, spec: dict, workdir: str, max_slots: int = 512,
                classes=("gpr",), *, arch: str, gpu_type: Optional[str] = None,
                window=None, only=None) -> dict:
    """Instrument, dispatch the reference + instrumented pair, gate and decode. Raises
    VtraceUnsupported (by design) or RuntimeError."""
    cap = VtraceCapture(cubin, spec, workdir, arch=arch, max_slots=max_slots,
                        classes=classes, window=window, only=only)
    try:
        results = dispatch_batch(cap.rewire, gpu_type)
    except KboxMcpError as e:
        raise RuntimeError(f"{e.stage}: {e}" + (f" — {e.hint}" if e.hint else ""))
    return cap.finish(results)


_TYPE_WIDTH = {"i32": 4, "u32": 4, "f32": 4, "bool": 4, "i64": 8, "u64": 8,
               "f64": 8, "raw": 8, "f16": 2, "bf16": 2,
               # a pointer, by the space it points into (trace.py _TYPE): its 64 bits meet the home register pair,
               # but a shared or local one only its offset in the window, whose base moves between the two launches
               "ptr_global": 8, "ptr_shared": 4, "ptr_local": 4, "ptr": 8}
# a vector's lanes (trace.py names it f32x4, f16x8, rawx3, ...): its first 8 bytes meet the home
# register, as the raw word of a wide value did before vectors were typed
_LANE_PACK = {"f32": "<f", "f64": "<d", "i32": "<i", "u32": "<I", "i64": "<q", "u64": "<Q",
              "i8": "<b", "u8": "<B", "i16": "<h", "u16": "<H", "f16": "<e", "bool": "<?",
              "raw": "<Q"}


def _bf16_bits(value) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0] >> 16


def _value_bits(value, typ: str) -> Optional[int]:
    try:
        if typ == "f32":
            return struct.unpack("<I", struct.pack("<f", float(value)))[0]
        if typ == "f64":
            return struct.unpack("<Q", struct.pack("<d", float(value)))[0]
        if typ in ("i32",):
            return int(value) & 0xffffffff
        if typ in ("u32",):
            return int(value) & 0xffffffff
        if typ in ("i64", "u64", "raw") or typ.startswith("ptr"):
            return int(value) & 0xffffffffffffffff
        if typ == "bool":
            return 1 if value else 0
        if typ == "f16":
            return struct.unpack("<H", struct.pack("<e", float(value)))[0]
        if typ == "bf16":
            return _bf16_bits(value)
        lane, _x, n = typ.rpartition("x")
        if isinstance(value, list) and n.isdigit() and (lane in _LANE_PACK or lane == "bf16"):
            raw = b"".join(struct.pack("<H", _bf16_bits(x)) if lane == "bf16"
                           else struct.pack(_LANE_PACK[lane], x) for x in value)
            return int.from_bytes(raw[:8], "little")
    except (TypeError, ValueError, struct.error):
        return None
    return None


# part -> (PC, home register, width) from regmap, in two tiers by opcode root:
#   strict   - the home instruction plausibly produces the part's operation; a mismatch
#              fails the run.
#   advisory - regmap's best effort (e.g. an FFMA on a '+' line from contraction); a mismatch
#              goes to home_refuted[] as evidence against the home claim, not a failure.

_LOAD_PRODUCERS = {"LDG", "LD", "LDS", "LDL", "LDC", "LDCU", "ULDC"}
_CAST_PRODUCERS = {"I2F", "F2I", "F2F", "I2I", "FRND"}
#: operator -> plausible producer roots; '/' and '%' (multi-insn) are always advisory
_ARITH_PRODUCERS = {
    "*":  {"FMUL", "DMUL", "IMUL", "HMUL2"},
    "+":  {"FADD", "DADD", "IADD3", "HADD2", "UIADD3"},
    "-":  {"FADD", "DADD", "IADD3", "HADD2", "UIADD3"},
    "&":  {"LOP3", "ULOP3"}, "|": {"LOP3", "ULOP3"}, "^": {"LOP3", "ULOP3"},
    "~":  {"LOP3", "ULOP3"},
    "<<": {"SHF", "SHL"}, ">>": {"SHF", "SHR"},
}


def _expected_producers(b: dict) -> frozenset:
    if b.get("load"):
        return frozenset(_LOAD_PRODUCERS)
    if b.get("cast"):
        return frozenset(_CAST_PRODUCERS)
    if b.get("arith"):
        return frozenset(_ARITH_PRODUCERS.get(b.get("op") or "", ()))
    return frozenset()


def _op_root(sass: str) -> str:
    return sasstext.base_opcode(sass)

def _comparable_points(bindings: List[dict], p2s: Dict[int, int],
                       producers_by_pc: Dict[int, tuple],
                       subexprs_by_id: Dict[int, dict]) -> Tuple[List[dict], List[dict]]:
    """Parts whose (sub_id, iter) -> (PC, reg) translation is exact -> (points, skipped)."""
    points, skipped = [], []
    for b in bindings:
        part = b.get("part")
        why = None
        if part is None or part not in p2s:
            why = "no trace sub_id for part"
        elif b.get("classification") != "register":
            why = "classification=" + str(b.get("classification"))
        elif b.get("assign"):
            # the store's value operand is produced at an earlier pc: not an exact point
            why = "store part (home produced elsewhere)"
        elif b.get("unrolled_suspect"):
            why = "unrolled_suspect (last-instruction ambiguous)"
        elif not re.fullmatch(r"R\d+", b.get("home") or ""):
            why = "non-GPR home %r" % (b.get("home"),)
        if why is None:
            regged = [r for r in b["insns"] if r.get("dests")]
            if not regged:
                why = "no register-writing attributed insn"
            else:
                pc = regged[-1]["addr"]
                if pc not in producers_by_pc:
                    why = "PC 0x%x not instrumented by vtrace (env-tainted/skipped)" % pc
        if why is None:
            sub_id = p2s[part]
            sx = subexprs_by_id.get(sub_id, {})
            if (sx.get("dtype") or "").endswith("*"):
                why = "pointer-typed (addresses differ across processes)"
        if why is not None:
            skipped.append({"part": part, "label": b.get("label"),
                            "line": b.get("line"), "reason": why})
            continue
        home_sass = regged[-1]["sass"]
        tier = ("strict" if _op_root(home_sass) in _expected_producers(b)
                else "advisory")
        points.append({"part": part, "sub_id": p2s[part], "label": b.get("label"),
                       "op": b.get("op"), "subexpr": b.get("subexpr"),
                       "line": b.get("line"), "home": b["home"], "pc": pc,
                       "home_sass": home_sass, "tier": tier,
                       "vt_width": producers_by_pc[pc][3]})
    return points, skipped


def normalize_sass_vtrace(vt: dict, *, kernel: str, arch: str, grid, block,
                          max_slots: int, classes) -> dict:
    """JSON-safe, lossless SASS event stream: lane values are hex (registers are 64-256 bits)
    and path-only records keep their active mask."""
    warps = {}
    static = set()
    for wk, wd in sorted((vt.get("warps") or {}).items(),
                         key=lambda x: int(x[0])):
        slots = []
        for s in (wd.get("slots") or []):
            width = int(s.get("width") or 0)
            pc = int(s.get("off") or 0)
            static.add(pc)
            lanes = {
                str(int(lane)): ("0x" + format(int(value),
                                               f"0{max(1, width * 2)}x"))
                for lane, value in sorted((s.get("lanes") or {}).items(),
                                          key=lambda x: int(x[0]))
            }
            slots.append({
                "step": int(s.get("step", len(slots))), "off": pc,
                "mask": int(s.get("mask") or 0), "cls": s.get("cls"),
                "width": width, "sass": s.get("sass") or "",
                "lanes": lanes,
            })
        warps[str(int(wk))] = {
            "warp": int(wd.get("warp", wk)),
            "n_steps": len(slots), "clamped": bool(wd.get("clamped")),
            "slots": slots,
        }
    producers = []
    for p in (vt.get("producers") or []):
        pc, cls, base, width = p
        if isinstance(base, tuple):
            base = [list(x) if isinstance(x, tuple) else x for x in base]
        producers.append({"off": int(pc), "class": cls, "dest": base,
                          "width": int(width or 0)})
    producer_pcs = {p["off"] for p in producers}
    path_pcs = {p["off"] for p in producers if p["class"] == "none"}
    clamped = bool(vt.get("clamped")) or any(
        w["clamped"] for w in warps.values())
    return {
        "schema": "lineinfo-split/sass-trace@1",
        "kernel": kernel, "arch": arch, "grid": list(grid),
        "block": list(block),
        "instrumentation": {
            "engine": "sass-isa/sass_vtrace",
            "classes": list(classes), "max_slots": max_slots,
            "window": vt.get("window"), "only": vt.get("only"),
        },
        "fidelity": {"gate_ok": bool(vt.get("gate_ok"))},
        "coverage": {
            "status": ("invalid" if not vt.get("gate_ok") else
                       "partial" if clamped else "complete-in-scope"),
            "clamped": clamped, "warps": len(warps),
            "static_in_scope": len(producer_pcs),
            "static_instrumented": len(producer_pcs),
            "static_dynamically_observed": len(static),
            "static_in_scope_unexecuted": len(producer_pcs - static),
            "path_only_in_scope": len(path_pcs),
            "dynamic_events": sum(w["n_steps"] for w in warps.values()),
            "limitations": [
                "control-transfer rows are path-implied rather than injected "
                "after the transfer",
                "environment-tainted R1-derived producers are excluded",
                "GPR destinations wider than 256 bits are clipped to the "
                "first eight written registers",
            ],
        },
        "gate_ok": bool(vt.get("gate_ok")), "clamped": clamped,
        "producers": producers, "warps": warps,
    }


def compare_captures(bindings: List[dict], p2s: Dict[int, int], trace: dict,
                     vt: dict, *, max_report: int = 20) -> dict:
    """The comparison, shared by the real run and test doubles -> verdict body (compared,
    mismatches, home_refuted, skipped with reasons, counts for ``_why_not_ok``)."""
    producers_by_pc = {p[0]: p for p in vt["producers"]}
    subexprs_by_id = {s["id"]: s for s in trace.get("subexprs", [])}
    points, skipped = _comparable_points(bindings, p2s, producers_by_pc,
                                         subexprs_by_id)

    exp: Dict[int, Dict[tuple, dict]] = {}
    collapsed_subs = set()
    for r in trace["records"]:
        if r.get("count", 1) > 1 or r.get("kind") or r.get("elided"):
            collapsed_subs.add(r["sub_id"])             # collapsed: not exact per-iter
            continue
        bits = _value_bits(r.get("value"), r.get("type", "raw"))
        if bits is None:
            collapsed_subs.add(r["sub_id"])             # NaN-token etc.: recompute below
            continue
        exp.setdefault(r["sub_id"], {}).setdefault((r["warp"], r["iter"]), {})[
            r["lane"]] = (bits, r.get("type", "raw"))

    occ: Dict[tuple, list] = {}
    for w, wd in vt["warps"].items():
        for s in wd["slots"]:
            occ.setdefault((w, s["off"]), []).append(s)

    results, mismatches, home_refuted = [], [], []
    n_lanes_cmp = n_strict_lanes = 0
    for pt in points:
        sink = mismatches if pt["tier"] == "strict" else home_refuted
        n_sunk0 = len(sink)
        sub = pt["sub_id"]
        if sub in collapsed_subs:
            skipped.append({"part": pt["part"], "label": pt["label"],
                            "line": pt["line"],
                            "reason": "collapsed/non-finite trace records"})
            continue
        want = exp.get(sub)
        if not want:
            skipped.append({"part": pt["part"], "label": pt["label"],
                            "line": pt["line"], "reason": "no trace records"})
            continue
        inst_cmp = lane_cmp = 0
        # a warp the vtrace lacks must still be accounted for
        for w in sorted({ww for (ww, _it) in want} - set(vt["warps"])):
            sink.append({"part": pt["part"], "label": pt["label"],
                         "pc": pt["pc"], "warp": w,
                         "kind": "warp-missing-in-vtrace",
                         "trace_iters": sorted(
                             it for (ww, it) in want if ww == w)})
        for w in sorted(vt["warps"]):
            slots = occ.get((w, pt["pc"]), [])
            iters = sorted(it for (ww, it) in want if ww == w)
            if len(slots) != len(iters) or iters != list(range(len(iters))):
                sink.append({"part": pt["part"], "label": pt["label"],
                             "pc": pt["pc"], "warp": w,
                             "kind": "instance-count",
                             "vtrace_instances": len(slots),
                             "trace_iters": iters})
                continue
            for n, slot in enumerate(slots):
                lanes_t = want[(w, n)]
                lanes_v = slot["lanes"]
                width = min(pt["vt_width"] or 8, 8)
                for L, (bits, typ) in sorted(lanes_t.items()):
                    tw = min(width, _TYPE_WIDTH.get(typ, 8))
                    mask = (1 << (8 * tw)) - 1
                    if L not in lanes_v:
                        sink.append({"part": pt["part"], "label": pt["label"],
                                     "pc": pt["pc"], "warp": w, "iter": n,
                                     "lane": L, "kind": "lane-missing-in-vtrace"})
                        continue
                    got = lanes_v[L] & mask
                    wantb = bits & mask
                    lane_cmp += 1
                    if got != wantb:
                        sink.append({"part": pt["part"], "label": pt["label"],
                                     "subexpr": pt["subexpr"], "pc": pt["pc"],
                                     "home": pt["home"], "warp": w, "iter": n,
                                     "lane": L, "kind": "value",
                                     "trace_bits": "0x%x" % wantb,
                                     "vtrace_bits": "0x%x" % got, "type": typ})
                inst_cmp += 1
        n_lanes_cmp += lane_cmp
        if pt["tier"] == "strict":
            n_strict_lanes += lane_cmp
        results.append({"part": pt["part"], "label": pt["label"], "op": pt["op"],
                        "subexpr": pt["subexpr"], "home": pt["home"],
                        "pc": "0x%x" % pt["pc"], "home_sass": pt["home_sass"],
                        "tier": pt["tier"], "instances": inst_cmp,
                        "lanes_compared": lane_cmp,
                        "disagreements": len(sink) - n_sunk0})
    why_not_ok = _why_not_ok(bool(vt.get("gate_ok")), bool(vt.get("clamped")),
                             n_strict_lanes, len(mismatches))
    return {
        "ok": why_not_ok is None,
        "why_not_ok": why_not_ok,          # closed set; see _why_not_ok
        "gate_ok": bool(vt.get("gate_ok")), "clamped": bool(vt.get("clamped")),
        "compared": results,
        "n_points": len(results),
        "n_lanes_compared": n_lanes_cmp,
        "n_strict_lanes": n_strict_lanes,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:max_report],
        "n_home_refuted": len(home_refuted),
        "home_refuted": home_refuted[:max_report],
        "skipped": skipped,
    }


def _resolve_target_arch(gpu_type: Optional[str]) -> Tuple[Optional[str], Optional[dict]]:
    """(arch, None) of the boundary GPU from its catalog (a cubin does not JIT), or
    (None, error verdict)."""
    try:
        with stages.span("catalog"):
            ta = kbox_client.catalog_arch(gpu_type)
    except KboxMcpError as e:
        return None, {"schema": "lineinfo-split/crossval@1", "ok": False,
                      "error": "mcp", "stage": e.stage, "detail": str(e),
                      "hint": e.hint}
    if ta is None:
        return None, {"schema": "lineinfo-split/crossval@1", "ok": False,
                      "error": "gpu-catalog",
                      "detail": f"gpu_type {gpu_type or 'default'!r} is not "
                                "in the boundary's GPU catalog"}
    return ta, None


def _evidence_base() -> Optional[str]:
    """``kscope-crossval-<uid>`` under the temp dir, private (0700, owned, not a link), or None."""
    path = os.path.join(tempfile.gettempdir(),
                        f"kscope-crossval-{os.getuid()}")
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except OSError:
        return None
    try:
        st = os.lstat(path)
        if (stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid()
                and st.st_mode & 0o077):
            os.chmod(path, 0o700)       # ours, but open to others: close it
            st = os.lstat(path)
    except OSError:
        return None
    if (not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid()
            or st.st_mode & 0o077):
        return None
    return path


def cross_validate(*args, **kwargs) -> dict:
    """:func:`_cross_validate` in its own ``run-*`` directory under ``workdir`` or the user's
    temp base (the serve's crossval dir is shared). The directory is kept when the verdict
    names it (ok or a completed not-ok: the evidence), newest ``run_dirs.KEPT_RUN_DIRS`` per
    workdir, and removed when the call raises or returns an error. ``workdir`` may still be
    passed positionally (the sixth argument)."""
    bound = _XVAL_SIG.bind(*args, **kwargs)
    base = bound.arguments.get("workdir")
    if base is None:
        base = _evidence_base()
    if base is None:   # no private base
        tmp = tempfile.mkdtemp(prefix="lis_xval_")
        bound.arguments["workdir"] = tmp
        try:
            v = _cross_validate(**bound.arguments)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    else:
        with run_dir(base) as run:
            tmp = bound.arguments["workdir"] = run.path
            v = _cross_validate(**bound.arguments)
            run.keep = isinstance(v, dict) and v.get("workdir") == tmp
    if isinstance(v, dict) and v.get("workdir") == tmp \
            and not os.path.isdir(tmp):
        v = dict(v, workdir=None)
    return v


def _cross_validate(source_path: str, kernel: str, arch: Optional[str] = None,
                   grid: Tuple[int, int, int] = (1, 1, 1),
                   block: Tuple[int, int, int] = (32, 1, 1),
                   workdir: Optional[str] = None,
                   max_slots: int = 512,
                   max_report: int = 20,
                   include_sass_wave: bool = False,
                   *, gpu_type: Optional[str] = None,
                   target_arch: Optional[str] = None,
                   cubin_path: Optional[str] = None,
                   timeout: float = _VTRACE_EVAL_TIMEOUT_S,
                   includes: Optional[List[str]] = None, tree: Optional[str] = None,
                   defines: Optional[List[str]] = None,
                   nvcc_flags: Optional[List[str]] = None) -> dict:
    """Run both captures on ``kernel`` and compare bit for bit -> lineinfo-split/crossval@1.
    ok iff the vtrace gate held, at least one lane was compared and all agreed.

    ``gpu_type`` picks the GPU and ``target_arch`` is its real arch; an explicit ``arch`` must
    agree (docs/KBOX_BOUNDARY.md §4). ``cubin_path`` supplies the split cubin (a build of the
    same split source; positive controls use it). One dispatch carries all three captures.
    The source is read with its build's ``includes`` (default: its own directory) and
    ``defines``; ``tree``, the project tree it was built in, has the split compile at the
    main's place in a copy of it, as the build compiled the main. Both captures compile with
    ``nvcc_flags``, the build's own (None: the fast-math default every build takes)."""
    nvcc_flags = with_default_math(None) if nvcc_flags is None else list(nvcc_flags)
    ok_env, why = available()
    if not ok_env:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "environment", "detail": why}
    tmp = workdir
    os.makedirs(tmp, exist_ok=True)
    if includes is None:
        includes = [os.path.dirname(os.path.abspath(source_path))]
    if target_arch is None:
        target_arch, err = _resolve_target_arch(gpu_type)
        if err is not None:
            return err
    from rsi_core.distribution import advanced_refusal
    if why := advanced_refusal(arch, target_arch):
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "cuda_only_arch", "detail": why}
    if arch is None:
        arch = target_arch
    elif canon_arch_name(arch) != canon_arch_name(target_arch):
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "arch-mismatch",
                "detail": (f"requested arch {arch!r} is not the selected GPU's "
                           f"arch {target_arch!r} (gpu_type {gpu_type or 'default'!r}); "
                           "the selected GPU drives the arch — pick a matching "
                           "GPU or omit 'arch'")}
    arch_num = int("".join(c for c in target_arch if c.isdigit())) * 10

    res = split_source(source_path, arch=arch_num, extra_includes=includes,
                       comments=True, instrument=False, defines=defines)
    # Keep the original basename: regmap matches parts by (basename, line).
    split_dir = os.path.join(tmp, "shadow")
    if tree is None:
        os.makedirs(split_dir, exist_ok=True)
        split_cu, inc = os.path.join(split_dir, os.path.basename(source_path)), includes
    else:
        from .verify import tree_copy
        try:
            # at the main's place in a copy of its tree: includes resolve as the build's did
            split_cu, inc = tree_copy(tree, source_path, includes, split_dir)
        except OSError as e:
            return {"schema": "lineinfo-split/crossval@1", "ok": False,
                    "error": "compile", "detail": f"cannot copy the source tree: {e}"}
    with open(split_cu, "w") as fh:
        fh.write(res.output_src)
    if cubin_path is None:
        # this cubin is dispatched too, so it needs its own compile's marker-loop scan
        from .inline_sass.rewrite import has_marker_loop
        from .trace_scan import _compile_scanned, _marker_twin_refusal
        twin = (_marker_twin_refusal(os.path.basename(source_path))
                if has_marker_loop(res.output_src) else None)
        cubin = os.path.join(tmp, "split.cubin")
        if twin is None:
            flags = [a for d in inc for a in ("-I", d)] + defines_to_flags(defines) + nvcc_flags
            rc, twin = _compile_scanned(split_cu, cubin, arch=target_arch, opt="-O3", extra=flags)
        if twin is not None:
            return {"schema": "lineinfo-split/crossval@1", "ok": False,
                    "error": "unsupported", "code": twin.get("code"),
                    "detail": twin["reason"]}
        if rc.returncode != 0:
            return {"schema": "lineinfo-split/crossval@1", "ok": False,
                    "error": "compile", "detail": nvtools.clip_stderr(rc.stderr, 2000, 800)}
    else:
        # read the caller's cubin once into our directory; their path may be rewritten
        with open(cubin_path, "rb") as fh:
            data = fh.read()
        cubin = os.path.join(tmp, "split.cubin")
        with open(cubin, "wb") as fh:
            fh.write(data)
    with open(cubin, "rb") as fh:
        captured_cubin_sha256 = hashlib.sha256(fh.read()).hexdigest()

    parts = [p.to_dict() for p in res.parts]
    for i, p in enumerate(parts):
        p["part_idx"] = i
    by_fn = nvtools.by_function(nvtools.disasm(cubin))
    if kernel not in by_fn:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "kernel-not-found",
                "detail": "functions in cubin: %s" % sorted(by_fn)}
    rmap = regmap.build_register_map(parts, by_fn[kernel])

    params = _kernel_params(source_path, kernel, includes, defines)
    if params is None:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "params", "detail": "kernel signature not parseable"}
    why = tensor_map_refusal(params)
    if why is not None:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "unsupported", "code": "tensor_map_no_plan",
                "detail": why}
    why = _seed_refusal(params, kernel, grid, block)
    if why is not None:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "unsupported", "code": "seed_bytes_over_cap",
                "detail": why}
    spec = _build_launch_spec(params, kernel, grid, block, tmp)
    if spec is None:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "launch-spec",
                "detail": "unsupported parameter type or no output buffer"}
    classes = (("gpr", "ur", "pred", "none") if include_sass_wave else ("gpr",))
    try:
        cap = VtraceCapture(cubin, spec, tmp, arch=target_arch,
                            max_slots=max_slots, classes=classes,
                            timeout=timeout)
    except VtraceUnsupported as e:
        # e.g. sass_edit refuses CALL/RET kernels (FP64 div/sqrt), or the dump is over the cap
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "vtrace-unsupported", "detail": str(e)[-2000:]}
    except RuntimeError as e:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "vtrace-exec", "detail": str(e)[-2000:]}

    stash: List[List[dict]] = []

    def _dispatch(item: dict) -> dict:
        def _items():
            return [item] + cap.rewire()
        results = dispatch_batch(_items, gpu_type)
        stash.append(results[1:])
        return results[0]

    from .mcp_trace import run_trace_mcp
    # the source side builds as the SASS side did: the build's dirs and defines, a tree's main
    # instrumented in its own copy of the tree
    tree_kw = ({"tree_root": tree, "target_rel": os.path.relpath(
        os.path.realpath(source_path), os.path.realpath(tree))} if tree is not None else {})
    trace = run_trace_mcp(source_path, kernel, arch=arch, grid=grid, block=block,
                          workdir=os.path.join(tmp, "srctrace"), includes=includes,
                          defines={t.split("=", 1)[0]: (t.split("=", 1)[1:] or [None])[0]
                                   for t in defines or ()} or None,
                          target_arch=target_arch, gpu_type=gpu_type, nvcc_flags=nvcc_flags,
                          timeout=timeout, warp=None, dispatch=_dispatch, **tree_kw)
    if not trace or trace.get("error"):
        detail = (trace or {}).get("stderr") or (trace or {}).get("reason") \
            or (trace or {}).get("detail") or "run_trace returned None"
        if isinstance(trace, dict) and trace.get("error") == "mcp":
            return {"schema": "lineinfo-split/crossval@1", "ok": False,
                    "error": "vtrace-exec", "stage": trace.get("stage"),
                    "detail": "the batch did not complete: %s" % detail,
                    "hint": trace.get("hint")}
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "source-trace", "detail": str(detail)[-2000:]}
    if not stash:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "vtrace-exec",
                "detail": "the source trace returned without dispatching "
                          "the batch"}
    p2s, join_how = _trace_part_map(trace, parts)
    if not p2s:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "part-map", "detail": str(join_how)}

    # same-inputs proof: seed sha256 per buffer, both sides
    theirs = {int(e["param"]): e for e in (trace.get("seeds") or [])}
    seed_proof = []
    for mine in cap.seeds:
        t = theirs.get(mine["param"])
        row = dict(mine, trace_sha256=(t or {}).get("sha256"))
        row["equal"] = bool(t and t.get("sha256") == mine["sha256"])
        seed_proof.append(row)
    bad_seed = [r for r in seed_proof if not r["equal"]]
    if bad_seed:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "seed-mismatch",
                "detail": "the two captures did not launch on the same bytes: "
                          + ", ".join(f"param {r['param']} ({r['name']}): vtrace "
                                      f"{r['sha256'][:12]} vs trace "
                                      f"{str(r['trace_sha256'])[:12]}"
                                      for r in bad_seed),
                "inputs": {"seeds": seed_proof}}

    try:
        vt = cap.finish(stash[-1])
    except VtraceUnsupported as e:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "vtrace-unsupported", "detail": str(e)[-2000:]}
    except RuntimeError as e:
        return {"schema": "lineinfo-split/crossval@1", "ok": False,
                "error": "vtrace-exec", "detail": str(e)[-2000:]}
    body = compare_captures(rmap["bindings"], p2s, trace, vt,
                            max_report=max_report)
    out = {
        "schema": "lineinfo-split/crossval@1",
        "kernel": kernel, "arch": arch, "cubin_arch": target_arch,
        "gpu_type": gpu_type, "grid": list(grid), "block": list(block),
        "source": os.path.abspath(source_path),
    }
    out.update(body)
    out.update({
        "gate_detail": vt.get("gate_detail") or [],
        "join": join_how,
        "inputs": {"seeds": seed_proof,
                   "proof": "sha256 of every buffer seed, reported by both "
                            "captures, equal"},
        "dispatch": {"items": 3, "one_batch": True,
                     "carrier": vt.get("carrier"),
                     "layout": vt.get("layout")},
        "execution": vt.get("execution"),
        "workdir": tmp,
        "method": ("source trace = mcp_trace.run_trace_mcp (probes in "
                   "instrumented pre-split source); SASS trace = "
                   "sass_vtrace --instrument (dump region appended to the "
                   "first output buffer, addressed from its pointer "
                   "parameter) on the verified-split cubin, reference + "
                   "instrumented run in the SAME run_cubin_batch as the "
                   "source trace on the KernelBox MCP boundary; gate = "
                   "reference outputs == instrumented outputs; mapping = "
                   "regmap home register + PC of the last attributed insn; "
                   "iteration N of a sub_id in warp w <-> Nth dynamic "
                   "occurrence of its PC in warp w's slot stream; values "
                   "compared as raw little-endian bits over min(producer, "
                   "dtype) width"),
    })
    if include_sass_wave:
        out["sass_wave"] = normalize_sass_vtrace(
            vt, kernel=kernel, arch=target_arch, grid=grid, block=block,
            max_slots=max_slots, classes=classes)
        out["sass_wave"]["input_model"] = deterministic_input_model(params)
        out["sass_wave"]["captured_cubin_sha256"] = captured_cubin_sha256
        out["sass_wave"]["execution"] = vt.get("execution")
    return out


def _why_not_ok(gate_ok: bool, clamped: bool, n_strict_lanes: int,
                n_mismatches: int):
    """The verdict's one not-ok reason, most serious first: ``gate-not-ok`` (the instrumented
    cubin did not reproduce the output), ``mismatch`` (strict tier), ``clamped`` (slot cap hit)
    or ``no-strict-points``; None when ok."""
    if not gate_ok:
        return "gate-not-ok"
    if n_mismatches:
        return "mismatch"
    if clamped:
        return "clamped"
    if n_strict_lanes <= 0:
        return "no-strict-points"
    return None


def to_text(v: dict) -> str:
    if v.get("error"):
        return "crossval ERROR (%s): %s" % (v["error"], v.get("detail", ""))
    L = ["crossval %s  kernel=%s arch=%s grid=%s block=%s" %
         ("OK" if v["ok"] else
          "NOT-OK(%s)" % v.get("why_not_ok", "unknown"),
          v["kernel"], v["arch"], v["grid"], v["block"]),
         "  gate_ok=%s clamped=%s points=%d lanes_compared=%d mismatches=%d" %
         (v["gate_ok"], v["clamped"], v["n_points"], v["n_lanes_compared"],
          v["n_mismatches"])]
    for r in v["compared"]:
        L.append("  [%s] part %s (%s %s = %s) home=%s pc=%s (%s): %d instance(s), "
                 "%d lane(s) compared, %d disagreement(s)"
                 % (r["tier"], r["part"], r.get("op") or "-", r["label"], r["subexpr"],
                    r["home"], r["pc"], r["home_sass"], r["instances"],
                    r["lanes_compared"], r["disagreements"]))
    for m in v["mismatches"]:
        L.append("  MISMATCH %s" % json.dumps(m))
    if v.get("n_home_refuted"):
        L.append("  home-claim refutations (advisory tier — evidence against the "
                 "regmap best-effort home, NOT a capture disagreement): %d"
                 % v["n_home_refuted"])
        for m in v["home_refuted"][:5]:
            L.append("    %s" % json.dumps(m))
    if v["skipped"]:
        L.append("  skipped (with reasons):")
        for s in v["skipped"]:
            L.append("    part %s (%s, line %s): %s"
                     % (s["part"], s.get("label"), s.get("line"), s["reason"]))
    return "\n".join(L)


_XVAL_SIG = inspect.signature(_cross_validate)
cross_validate.__signature__ = _XVAL_SIG
