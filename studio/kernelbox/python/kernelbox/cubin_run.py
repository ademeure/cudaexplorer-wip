"""Launch a pre-built cubin through the kernelbox worker (docs/MEASUREMENT_SUBSTRATE.md, primitive
a). A buffers+args surface compiles to the one declarative plan (``launch_plan.validate_plan``) and
drives a ``KernelSession``; the C worker stays the one launcher. Torch-free at import.

    spec = make_plan(kernel="kernel", grid=1, block=1024,
                     buffers=[BufferSpec("A", 64 << 20), BufferSpec("C", 8192)], args=["A", "C", 64])
    res = run_cubin(open("k.cubin", "rb").read(), spec, timeout_s=10.0)

    python -m kernelbox.cubin_run k.cubin --kernel kernel --grid 1 --block 1024 \\
        --buf A:67108864 --args A,64 --json"""
from __future__ import annotations

import ctypes
import json
import re
from dataclasses import dataclass, field

from ._worker_ipc import WorkerStartError


def _is_table(fill) -> bool:
    """A fill measured on the GPU before the launch: ``{"page_side": <buffer>}`` or
    ``{"side_hash": True}``."""
    return isinstance(fill, dict) and ("page_side" in fill or "side_hash" in fill)


@dataclass(frozen=True)
class BufferSpec:
    """A device buffer of ``dwords`` 32-bit words (QuickRunCUDA's unit). ``fill`` is "zeros",
    exact bytes, a pattern recipe written on the device (``{"recipe": <seed pattern>}``, as a
    run's output seed is: kernelbox._seed_device), or a measured table (``{"page_side":
    <buffer>}``, ``{"side_hash": True}``)."""
    name: str
    dwords: int
    fill: object = "zeros"          # "zeros" | bytes | {"recipe": ...} | a table
    place: str | None = None

    def validate(self):
        if self.place is not None:
            from .locality import POLICIES
            if not isinstance(self.place, str) or self.place not in POLICIES:
                raise ValueError(f"BufferSpec {self.name!r}: invalid place {self.place!r}")
        if not self.name or not isinstance(self.name, str):
            raise ValueError("BufferSpec.name must be a non-empty string")
        if not isinstance(self.dwords, int) or self.dwords <= 0:
            raise ValueError(f"BufferSpec {self.name!r}: dwords must be a positive int")
        if isinstance(self.fill, dict) and "recipe" in self.fill:
            if set(self.fill) != {"recipe"} or not isinstance(self.fill["recipe"], dict) \
                    or self.fill["recipe"].get("pattern") is None:
                raise ValueError(f"BufferSpec {self.name!r}: a recipe fill is "
                                 "{'recipe': <a seed pattern dict>}")
        elif isinstance(self.fill, dict):
            if self.fill not in ({"side_hash": True},) and not (
                    set(self.fill) == {"page_side"}
                    and isinstance(self.fill["page_side"], str)):
                raise ValueError(
                    f"BufferSpec {self.name!r}: a table fill is "
                    "{'page_side': name} or {'side_hash': True}")
        elif self.fill != "zeros" and not isinstance(self.fill, (bytes, bytearray)):
            raise ValueError(f"BufferSpec {self.name!r}: fill must be 'zeros' or bytes")
        if isinstance(self.fill, (bytes, bytearray)) and len(self.fill) > 4 * self.dwords:
            raise ValueError(f"BufferSpec {self.name!r}: fill bytes exceed the buffer")


def _write_recipe(torch, view, recipe: dict, *, label: str) -> None:
    """A recipe fill written on the device by a route of kernelbox._seed_device (its digest the
    one the caller echoed, from the same memo), or, where this view takes none, as the expansion's
    bytes. Only the word route's echo names a recipe fill (ncu_run), and it is given while the
    generator is the one this process loaded, so a generator changed since refuses: its expansion
    may differ from the bytes the echo names (fills2 round 3)."""
    from ._seed_device import apply_fast_seed, generator_fixed
    if not generator_fixed():
        raise ValueError(f"{label}: the seed generator changed after this buffer's digest was "
                         "echoed; refusing rather than writing bytes that digest may not name")
    if apply_fast_seed(torch, view, recipe, label=label, profile={}) is not None:
        return
    from kerneltools import seed_patterns as sp
    raw = sp.expand(recipe, nbytes=view.numel() * view.element_size(), label=label)
    view.copy_(torch.frombuffer(bytearray(raw), dtype=view.dtype).reshape(view.shape))


def _dims3(v, what: str) -> list[int]:
    if isinstance(v, int):
        v = (v, 1, 1)
    v = list(v)
    if len(v) > 3 or not v or any((not isinstance(x, int)) or x < 1 for x in v):
        raise ValueError(f"{what} must be a positive int or 1-3 ints, got {v!r}")
    return v + [1] * (3 - len(v))


def cubin_kernel_names(cubin) -> "set[str] | None":
    """Entry symbols a cubin names (its ``.text.<name>`` sections), or None for no opinion
    (never "no kernels"): the worker only reports a generic ``status=1`` failure."""
    raw = bytes(cubin)
    if len(raw) < 4 or raw[:4] != b"\x7fELF":
        return None
    names = {m.group(1).decode("ascii", "replace")
             for m in re.finditer(rb"\.text\.([\x21-\x7e]+?)\x00", raw)}
    return names or None


def make_plan(*, kernel: str = "kernel", grid=(1, 1, 1), block=(1, 1, 1),
              smem: int = 0, buffers=(), args=(), setup=()) -> dict:
    """Compile a buffers+args launch into the declarative plan.

    ``args``: a buffer name becomes its pointer, an int an int32 (wrapping like a C launcher), a
    float a float32, a dict passes verbatim (``{"scalar": "uint64", "value": ...}``). ``setup``
    launches run first in the same plan with the same grammar, for device state no byte fill can
    express (a descriptor of pointers). Only the first step clears zeros buffers, or a later
    clear would zero what setup wrote and the kernel would time garbage plausibly. Every setup
    step syncs, or an async fault would be blamed on the measured kernel."""
    buffers = list(buffers)
    for b in buffers:
        if not isinstance(b, BufferSpec):
            raise TypeError(f"buffers must be BufferSpec, got {type(b).__name__}")
        b.validate()
    names = [b.name for b in buffers]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate buffer names: {names}")
    index = {n: i for i, n in enumerate(names)}

    def _params(raw_args, what: str = "arg"):
        params = []
        for a in raw_args:
            if isinstance(a, str):
                if a not in index:
                    raise ValueError(
                        f"{what} {a!r} is not a declared buffer name {names}")
                params.append({"ptr": "output", "idx": index[a]})
            elif isinstance(a, bool):
                raise TypeError(
                    f"{what}: bool args are ambiguous; pass an int or a dict")
            elif isinstance(a, int):
                # c_int32 wraps out-of-range values, as a C launcher does.
                params.append({"scalar": "int32", "value": ctypes.c_int32(a).value})
            elif isinstance(a, float):
                params.append({"scalar": "float32", "value": ctypes.c_float(a).value})
            elif isinstance(a, dict):
                params.append(dict(a))
            else:
                raise TypeError(
                    f"{what}: unsupported arg type {type(a).__name__}: {a!r}")
        return params

    # Zeros ride the worker's own clearing; exact-bytes fills need seeded views kept intact.
    needs_seed = any(isinstance(b.fill, (bytes, bytearray, dict))
                     for b in buffers)
    for b in buffers:
        if isinstance(b.fill, dict) and "page_side" in b.fill:
            tgt = b.fill["page_side"]
            if tgt not in index or tgt == b.name or _is_table(buffers[index[tgt]].fill):
                raise ValueError(
                    f"BufferSpec {b.name!r}: page_side of {tgt!r} needs a "
                    "declared buffer that is not itself a table")
    funcs = [str(kernel)]
    steps = []
    for i, s in enumerate(setup):
        if not isinstance(s, dict):
            raise TypeError(f"setup[{i}] must be a dict, got {type(s).__name__}")
        fn = s.get("kernel")
        if not isinstance(fn, str) or not fn:
            raise ValueError(f"setup[{i}].kernel must be a non-empty kernel name")
        if fn not in funcs:
            funcs.append(fn)
        steps.append({"kernel": funcs.index(fn),
                      "grid": _dims3(s.get("grid", 1), f"setup[{i}].grid"),
                      "block": _dims3(s.get("block", 256), f"setup[{i}].block"),
                      "smem": int(s.get("smem", 0)),
                      "params": _params(s.get("args", ()), f"setup[{i}].arg"),
                      "clear_outputs": False,
                      # run_steps syncs only the last step.
                      "sync": True})
    steps.append({"kernel": 0, "grid": _dims3(grid, "grid"),
                  "block": _dims3(block, "block"), "smem": int(smem),
                  "params": _params(args), "clear_outputs": False})
    # Exactly one clear, on the first step.
    steps[0]["clear_outputs"] = not needs_seed
    return {
        "func_name": str(kernel),
        "func_names": funcs,
        "buffers": [{"name": b.name, "dwords": b.dwords, "fill": b.fill,
                     **({"place": b.place} if b.place is not None else {})} for b in buffers],
        "needs_seed": needs_seed,
        "plan": {"steps": steps},
    }


def parse_dims(s):
    """CLI ``--grid/--block X[,Y[,Z]]`` -> tuple of ints."""
    return tuple(int(x) for x in str(s).split(","))


def parse_buffers_args(buf_specs, args_str):
    """CLI ``--buf NAME:DWORDS`` list and ``--args A,B,64,1.5`` -> (BufferSpecs, make_plan
    args); shared with sass_edit_cli ``ab``."""
    buffers = []
    for spec in buf_specs:
        name, _, dwords = spec.partition(":")
        try:
            buffers.append(BufferSpec(name, int(dwords)))
        except ValueError:
            raise ValueError(f"--buf {spec!r}: expected NAME:DWORDS with integer DWORDS") from None
    names = {b.name for b in buffers}
    args = []
    for tok in filter(None, (t.strip() for t in args_str.split(","))):
        if tok in names:
            args.append(tok)
        else:
            try:
                args.append(int(tok))
            except ValueError:
                try:
                    args.append(float(tok))
                except ValueError:
                    raise ValueError(
                        f"--args token {tok!r} is neither a declared buffer name "
                        f"{sorted(names)} nor a number") from None
    return buffers, args


@dataclass
class RunCubinResult:
    ok: bool
    kernel_name: str
    outputs: dict = field(default_factory=dict)  # buffer name -> device tensor
    error: str | None = None
    exception: str | None = None
    # The failing step from run_steps' ``kernel_launch_index``; None means before any launch or
    # unattributed, never "step 0".
    failed_step_index: int | None = None
    # The page_side@1 block (or its refusal) when the spec had table fills.
    page_side: dict | None = None


def run_cubin(cubin, spec: dict, *, session=None, timeout_s: float | None = None) -> RunCubinResult:
    """One launch of ``cubin`` per ``spec``. Spec problems raise; GPU failures
    return ``ok=False`` (the worker isolates faults). A passed ``session`` is
    reused and owned by the caller."""
    if isinstance(cubin, str):
        with open(cubin, "rb") as f:
            cubin = f.read()
    if not isinstance(cubin, (bytes, bytearray)):
        raise TypeError("cubin must be bytes or a path")

    from .dev import KernelSession
    from .launch_plan import resolve_plan, validate_plan

    plan = spec["plan"]
    validate_plan(plan)
    from kerneltools.launch_limits import resolve_gpu_count
    gpu_count = resolve_gpu_count(plan)
    if session is not None:
        if gpu_count == "auto":
            import torch
            gpu_count = resolve_gpu_count(plan, available=torch.cuda.device_count())
        if getattr(session, "gpu_count", 1) != gpu_count:
            raise ValueError(f"the supplied session has {getattr(session, 'gpu_count', 1)} GPUs, "
                             f"but the plan requires {gpu_count}")
    bufs = spec["buffers"]
    kernel_name = spec["func_name"]
    func_names = [str(n) for n in (spec.get("func_names") or [kernel_name])]
    # Check every func_names entry against the cubin first: the worker says only "status=1", and a
    # setup kernel that never ran leaves the measured one reading uninitialised state.
    names = cubin_kernel_names(cubin)
    if names is not None:
        missing = [n for n in func_names if n not in names]
        if missing:
            return RunCubinResult(
                ok=False, kernel_name=kernel_name,
                error=f"kernel(s) {', '.join(repr(n) for n in missing)} not "
                      f"found in cubin; it contains: {', '.join(sorted(names))}")
    out_specs = [f"int32;n={b['dwords']}" for b in bufs]
    n_ctx = max([b["dwords"] for b in bufs], default=1)

    own = session is None
    if own:
        # Setup steps repeat the same cubin bytes; caches dedupe by content hash.
        kw = {"kernel_source": (bytes(cubin) if len(func_names) == 1
                                else [bytes(cubin)] * len(func_names)),
              "func_name": (kernel_name if len(func_names) == 1
                            else func_names),
              "outputs": out_specs, "gpu_count": gpu_count}
        if timeout_s is not None:
            kw["timeout"] = timeout_s
        session = KernelSession(**kw)
    try:
        try:
            places = {i: b["place"] for i, b in enumerate(bufs) if b.get("place") is not None}
            if places or getattr(session, "_buffer_places", None):
                session.set_buffer_places(output_places=places)
            ni, os_, n, _, _, _, _ = session._resolve_inputs_and_outputs((), n=n_ctx)
            session._ensure_persistent_layout(
                list(ni), os_, n, scratch_mib=session._user_scratch_mib)
            page_side = None
            if spec.get("needs_seed"):
                import torch
                if any(_is_table(b["fill"]) for b in bufs):
                    from . import _page_side_run
                    from .pageside import PageSideRefused
                    try:
                        page_side, tables = _page_side_run.resolve_named(
                            torch, session, bufs, os_)
                    except PageSideRefused as e:
                        return RunCubinResult(
                            ok=False, kernel_name=kernel_name,
                            error=f"page_side refused: {e}",
                            exception=type(e).__name__,
                            page_side=_page_side_run.refusal_block(e))
                    bufs = [dict(b, fill=tables[i]) if i in tables else b
                            for i, b in enumerate(bufs)]
                views = session._current_outputs(os_)
                for i, b in enumerate(bufs):
                    if isinstance(b["fill"], (bytes, bytearray)):
                        raw = bytes(b["fill"]).ljust(4 * b["dwords"], b"\0")
                        views[i].copy_(torch.frombuffer(
                            bytearray(raw), dtype=torch.int32))
                    elif isinstance(b["fill"], dict) and "recipe" in b["fill"]:
                        _write_recipe(torch, views[i], b["fill"]["recipe"],
                                      label=f"buffers[{i}].seed")
                    else:
                        views[i].zero_()
                torch.cuda.synchronize()
            steps = resolve_plan(plan, session, [], os_, n)
            out = session.run_steps(steps, n=n)
        except WorkerStartError:
            # The worker never came up: nothing ran, so pass the classified error up as it is.
            raise
        except Exception as e:
            # Carry the failing step out so a multi-step caller can name it.
            idx = getattr(e, "kernel_launch_index", None)
            measured = locals().get("page_side")
            return RunCubinResult(
                ok=False, kernel_name=kernel_name,
                error=f"{type(e).__name__}: {e} — kernel faulted, hung, or the "
                      "cubin does not load on this GPU (worker isolates the fault)",
                exception=type(e).__name__,
                failed_step_index=(idx if isinstance(idx, int)
                                   and not isinstance(idx, bool) else None),
                page_side=(dict(measured, failed_after_measure=True)
                           if measured else None))
        if not isinstance(out, tuple):
            out = (out,)
        outs = {}
        for i, b in enumerate(bufs):
            if i >= len(out):
                continue
            t = out[i].detach()
            # An owned session frees its arenas on close: return CPU clones (live views
            # segfaulted). A borrowed session returns live views.
            if own:
                t = t.clone() if t.device.type == "cpu" else t.cpu()
            outs[b["name"]] = t
        return RunCubinResult(ok=True, kernel_name=kernel_name, outputs=outs,
                              page_side=page_side)
    finally:
        if own:
            try:
                session.close()
            except Exception:
                pass


def _cli(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="python -m kernelbox.cubin_run",
        description="Launch a pre-built cubin through the kernelbox worker")
    ap.add_argument("cubin")
    ap.add_argument("--kernel", default="kernel")
    ap.add_argument("--grid", default="1", help="X or X,Y,Z")
    ap.add_argument("--block", default="1024", help="X or X,Y,Z")
    ap.add_argument("--smem", type=int, default=0)
    ap.add_argument("--buf", action="append", default=[],
                    metavar="NAME:DWORDS", help="declare a zeroed buffer")
    ap.add_argument("--args", default="", help="comma list: buffer names / ints / floats")
    ap.add_argument("--readback", default="", metavar="NAME:N",
                    help="print first N dwords of a buffer")
    ap.add_argument("--timeout-s", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    buffers, args = parse_buffers_args(a.buf, a.args)
    spec = make_plan(kernel=a.kernel, grid=parse_dims(a.grid), block=parse_dims(a.block),
                     smem=a.smem, buffers=buffers, args=args)
    res = run_cubin(a.cubin, spec, timeout_s=a.timeout_s)
    payload = {"ok": res.ok, "kernel": res.kernel_name, "error": res.error}
    if res.ok and a.readback:
        name, _, n = a.readback.partition(":")
        t = res.outputs.get(name)
        if t is not None:
            payload["readback"] = {name: t[: int(n or 8)].cpu().tolist()}
    if a.json:
        print(json.dumps(payload))
    else:
        print("ok" if res.ok else f"error: {res.error}")
        if "readback" in payload:
            print(payload["readback"])
    return 0 if res.ok else 2


if __name__ == "__main__":
    raise SystemExit(_cli())
