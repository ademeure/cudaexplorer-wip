"""Author a kernel dataset from scratch: CUDA source, seeded inputs and reference outputs into a
self-describing ``.h5`` (or ``.pt``) case.

Inputs come from :func:`one_off_eval._generate_input` with the GPU eval's distributions and ``seed
+ 104729*index`` rule; the reference is a host callable; both run on the CPU and are stored as
exact bytes, so no CUDA is needed. The file uses ``load_test``'s layout (``expected_<i>`` outputs,
everything else input), ready for ``kbox iterate`` and the H5 explorer. Input keys are
order-prefixed (``in00_<name>``) because HDF5 iterates alphabetically and the launch binds inputs
positionally. Source, entry, seed, geometry, tolerances and input specs ride in the attributes.

    kbox.author_case("saxpy.h5", kernel_source=SRC, func_name="saxpy",
                     inputs=[kbox.input_spec("f32", [1024], name="x"),
                             kbox.input_spec("f32", [1024], name="y")],
                     reference=lambda t: 2.0*t.x + t.y, grid=[4, 1, 1], block=[256, 1, 1], seed=7)"""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Sequence

from . import one_off_eval as _ooe
from .h5 import TensorDict
from .registry_script_api import case as _case  # re-exported for authoring
from .registry_script_api import input_spec as _input_spec

CASE_SCHEMA = "kernelbox/authored-case@1"
_MAX_OUTPUTS = 32
_MAX_INPUTS = 64
# Names become dataset key suffixes and attributes in the reference (t.<name>): a plain
# identifier shadowing no dict method.
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_NAMES = frozenset(dir(dict))
_ALLOWED_EXT = frozenset((".h5", ".hdf5", ".pt", ".pth"))
_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")


def input_spec(dtype: str, shape: Sequence[int | str], *, name: str | None = None,
               distribution: str = "randn", low=None, high=None,
               mean=None, std=None) -> dict[str, Any]:
    """:func:`kernelbox.registry_script_api.input_spec` plus a ``name`` for the on-disk key and
    named access in a reference."""
    spec = _input_spec(dtype, shape, distribution=distribution,
                       low=low, high=high, mean=mean, std=std)
    if name is not None:
        if not isinstance(name, str) or not name:
            raise ValueError("input_spec name must be a non-empty string")
        spec["name"] = name
    return spec


# ``kbox.case(...)`` for suites.
case = _case


def _torch():
    try:
        import torch
    except ImportError as exc:                       # pragma: no cover
        raise ImportError(
            "kernelbox.authoring requires torch (CPU is fine) to generate "
            "inputs and run the reference") from exc
    return torch


def _clean_name(spec: dict, index: int) -> str:
    name = spec.get("name")
    if isinstance(name, str) and name:
        return name
    return f"in{index}"


def _input_key(index: int, spec: dict, width: int = 2) -> str:
    # Zero-padded to the input count's width, so alphabetical order matches declared order.
    name = spec.get("name")
    base = f"in{index:0{width}d}"
    if isinstance(name, str) and name:
        return f"{base}_{name}"
    return base


def _as_output_list(torch, ref_out) -> list:
    if isinstance(ref_out, torch.Tensor):
        return [ref_out]
    if isinstance(ref_out, (list, tuple)):
        out = list(ref_out)
    else:
        raise TypeError(
            "reference must return a torch.Tensor or a list/tuple of tensors, "
            f"got {type(ref_out).__name__}")
    for i, t in enumerate(out):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"reference output[{i}] is not a torch.Tensor")
    if not out:
        raise ValueError("reference produced no outputs")
    if len(out) > _MAX_OUTPUTS:
        raise ValueError(f"too many reference outputs: {len(out)} > {_MAX_OUTPUTS}")
    return out


def _generate_case_tensors(torch, inputs: list[dict], dims: dict[str, int],
                           seed: int) -> list:
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("inputs must be a non-empty list of input specs")
    if len(inputs) > _MAX_INPUTS:
        raise ValueError(f"too many inputs: {len(inputs)} > {_MAX_INPUTS}")
    names = [spec.get("name") for spec in inputs if spec.get("name")]
    if len(names) != len(set(names)):
        raise ValueError("input names must be unique")
    for nm in names:
        if not _NAME_RE.match(nm):
            raise ValueError(f"input name {nm!r} must be a valid identifier "
                             "([A-Za-z_][A-Za-z0-9_]*) — no '/', spaces, dots")
        if nm in _RESERVED_NAMES:
            raise ValueError(f"input name {nm!r} shadows a dict attribute; the "
                             "reference reads inputs as t.<name>, so t." + nm +
                             " would resolve to the method — rename it")
    return [_ooe._generate_input(torch, dict(spec), dims,
                                 seed=int(seed), index=i, device="cpu")
            for i, spec in enumerate(inputs)]


def _build_attrs(*, kernel_source, func_name, inputs, seed, atol, rtol,
                 grid, block, smem, input_keys, dims, notes, defines, params,
                 extra_attrs):
    attrs: dict[str, Any] = {
        "schema": CASE_SCHEMA,
        "kernel_source": kernel_source,
        "seed": int(seed),
        "atol": float(atol),
        "rtol": float(rtol),
        "smem": int(smem),
        # JSON-encoded structures (HDF5 attrs are scalars;
        # _encode_h5_attr encodes dicts and lists).
        "input_order": list(input_keys),
        "input_specs": [dict(s) for s in inputs],
        "dims": dict(dims or {}),
    }
    if func_name is not None:
        attrs["func_name"] = str(func_name)
    if grid is not None:
        attrs["grid"] = list(grid)
    if block is not None:
        attrs["block"] = list(block)
    # Launch knobs a runner honors: NVRTC defines and an explicit param binding (default
    # [*inputs, *outputs, uint32 n]).
    if defines:
        attrs["defines"] = dict(defines)
    if params is not None:
        attrs["params"] = list(params)
    if notes:
        attrs["notes"] = str(notes)
    if extra_attrs:
        for k, v in dict(extra_attrs).items():
            if str(k) in attrs:
                raise ValueError(f"extra_attrs key {k!r} collides with a "
                                 "reserved authored-case attribute")
            attrs[str(k)] = v
    return attrs


def author_case(path: str, *, kernel_source: str,
                inputs: list[dict],
                reference: Callable | None = None,
                expected: Any = None,          # Tensor | Sequence[Tensor]
                candidate: Callable | None = None,
                candidate_label: str | None = None,
                func_name: str | None = None,
                dims: dict[str, int] | None = None,
                seed: int = 1, atol: float = 1e-3, rtol: float = 1e-3,
                grid: Sequence[int] | None = None,
                block: Sequence[int] | None = None,
                smem: int = 0, notes: str | None = None,
                defines: dict | None = None,
                params: list | None = None,
                extra_attrs: dict | None = None) -> dict[str, Any]:
    """Generate one seeded case and write it to ``path`` (format by extension) -> ``{path,
    func_name, seed, inputs, expected, attrs}``.

    ``reference(inputs)`` gets a TensorDict keyed by each input's name (or ``in<i>``) and
    returns a tensor or list; ``expected`` gives precomputed tensors instead. ``candidate`` is
    an optional host stand-in for the kernel, recorded as ``got_<i>`` (with
    ``candidate_label`` as ``got_kind``) so accuracy tooling can compare without a GPU;
    loaders skip ``got_*``. ``dims`` binds symbolic shapes; ``atol``/``rtol`` and
    ``grid``/``block``/``smem`` are recorded."""
    torch = _torch()
    dims = dict(dims or {})
    if (reference is None) == (expected is None):
        raise ValueError("provide exactly one of reference= or expected=")

    in_tensors = _generate_case_tensors(torch, inputs, dims, seed)
    width = max(2, len(str(len(inputs) - 1)))
    input_keys = [_input_key(i, spec, width) for i, spec in enumerate(inputs)]

    def _named_inputs() -> TensorDict:
        # Fresh clones per callable: in-place ops must not reach the recorded
        # inputs or the other callable.
        d = TensorDict()
        for i, (spec, t) in enumerate(zip(inputs, in_tensors)):
            d[_clean_name(spec, i)] = t.detach().clone()
        return d

    if reference is not None:
        out_tensors = [t.detach().clone() for t in
                       _as_output_list(torch, reference(_named_inputs()))]
    else:
        # _as_output_list takes a tensor or a sequence (list() would iterate a tensor); cloned so
        # later caller mutation cannot reach the file.
        out_tensors = [t.detach().clone()
                       for t in _as_output_list(torch, expected)]

    got_tensors = None
    if candidate is not None:
        got_tensors = [t.detach().clone() for t in
                       _as_output_list(torch, candidate(_named_inputs()))]
        if len(got_tensors) != len(out_tensors):
            raise ValueError(
                f"candidate produced {len(got_tensors)} outputs but the "
                f"reference produced {len(out_tensors)} — they must match")
        for j, (g, e) in enumerate(zip(got_tensors, out_tensors)):
            if tuple(g.shape) != tuple(e.shape):
                raise ValueError(
                    f"candidate output[{j}] shape {tuple(g.shape)} != "
                    f"expected shape {tuple(e.shape)}")

    td = TensorDict()
    for key, t in zip(input_keys, in_tensors):
        td[key] = t.detach().to("cpu")
    exp_keys = []
    for j, t in enumerate(out_tensors):
        k = f"expected_{j}"
        td[k] = t.detach().to("cpu")
        exp_keys.append(k)
    got_keys = []
    if got_tensors is not None:
        for j, t in enumerate(got_tensors):
            k = f"got_{j}"
            td[k] = t.detach().to("cpu")
            got_keys.append(k)

    attrs = _build_attrs(
        kernel_source=kernel_source, func_name=func_name, inputs=inputs,
        seed=seed, atol=atol, rtol=rtol, grid=grid, block=block, smem=smem,
        input_keys=input_keys, dims=dims, notes=notes, defines=defines,
        params=params, extra_attrs=extra_attrs)
    if got_tensors is not None:
        if "got_kind" in attrs:
            raise ValueError("extra_attrs key 'got_kind' is reserved when "
                             "candidate= is given")
        attrs["got_kind"] = str(candidate_label or "host-candidate")
    td["__attrs__"] = attrs

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    td.save(path)

    def _desc(key, t):
        return {"key": key, "dtype": str(t.dtype), "shape": list(t.shape)}
    return {
        "path": os.path.abspath(path),
        "func_name": func_name,
        "seed": int(seed),
        "inputs": [_desc(k, t) for k, t in zip(input_keys, in_tensors)],
        "expected": [_desc(k, t) for k, t in zip(exp_keys, out_tensors)],
        "got": [_desc(k, t) for k, t in zip(got_keys, got_tensors or [])],
        "attrs": td["__attrs__"],
    }


def author_suite(directory: str, *, kernel_source: str,
                 inputs: list[dict],
                 cases: list[dict],
                 reference: Callable | None = None,
                 candidate: Callable | None = None,
                 candidate_label: str | None = None,
                 func_name: str | None = None,
                 atol: float = 1e-3, rtol: float = 1e-3,
                 grid: Sequence[int] | None = None,
                 block: Sequence[int] | None = None,
                 smem: int = 0, notes: str | None = None,
                 defines: dict | None = None,
                 params: list | None = None,
                 ext: str = ".h5") -> dict[str, Any]:
    """One file per :func:`case` into ``directory``, each with its own ``dims`` and ``seed``;
    grid/block may be ``case_dict -> geometry`` callables. Returns ``{directory, ext, cases}``."""
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty list of case() dicts")
    if ext not in _ALLOWED_EXT:
        raise ValueError(f"ext must be one of {sorted(_ALLOWED_EXT)}")
    os.makedirs(directory, exist_ok=True)
    rroot = os.path.realpath(directory)
    summaries = []
    seen = set()
    for ci, c in enumerate(cases):
        label = c.get("label") or f"case{ci}"
        # A case label becomes a filename: one safe component, never an escaping path.
        if not isinstance(label, str) or not _LABEL_RE.match(label):
            raise ValueError(f"case label {label!r} must match "
                             f"{_LABEL_RE.pattern} (one safe filename token)")
        if label in seen:
            raise ValueError(f"duplicate case label {label!r}")
        seen.add(label)
        g = grid(c) if callable(grid) else grid
        b = block(c) if callable(block) else block
        dfn = defines(c) if callable(defines) else defines
        path = os.path.join(directory, f"{label}{ext}")
        if os.path.commonpath([rroot, os.path.realpath(
                os.path.dirname(os.path.abspath(path)))]) != rroot:
            raise ValueError(f"case {label!r} escapes the suite directory")
        summaries.append(author_case(
            path, kernel_source=kernel_source, inputs=inputs,
            reference=reference, candidate=candidate,
            candidate_label=candidate_label, func_name=func_name,
            dims=c.get("dims") or {}, seed=int(c.get("seed", 1)),
            atol=atol, rtol=rtol, grid=g, block=b, smem=smem, notes=notes,
            defines=dfn, params=params, extra_attrs={"case_label": label}))
    return {"directory": os.path.abspath(directory), "ext": ext,
            "cases": summaries}
