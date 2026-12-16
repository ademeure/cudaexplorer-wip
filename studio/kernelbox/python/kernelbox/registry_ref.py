"""numscope against the reference registry (kernelbox.ref_kernels): a GPU-free sanity path that
compares a registry op with its own aten reference (the one the kernelbox gate uses), inputs
generated on CPU. With no candidate it reports the dtype floor. Real CUDA kernels come in as
arrays via numscope.ingest. It lives here, not in numscope, because numscope never imports
KernelBox.

    python -m kernelbox.registry_ref OP [--dtype bf16] [--seed N] [--json | --out F]
    python -m kernelbox.registry_ref --list
"""

from __future__ import annotations

import contextlib
from typing import Any, Sequence

from numscope import MultiOutputReport, compare_outputs


def _load_ops() -> dict:
    try:
        from kernelbox.ref_kernels.registry import OPS  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("the reference registry (kernelbox.ref_kernels, torch) did not import") from e
    return OPS


def list_registry_ops() -> list[str]:
    """Names of ops available in the in-repo reference registry."""
    return sorted(_load_ops())


@contextlib.contextmanager
def _cpu_inputs():
    """Force the registry's seeded_randn onto CPU (its default device is cuda)."""
    import sys

    mod = sys.modules.get("kernelbox.ref_kernels.registry_dsl")
    if mod is None or not hasattr(mod, "seeded_randn"):
        yield
        return
    orig = mod.seeded_randn

    def cpu_randn(shape, seed, dtype=None, device="cpu"):  # noqa: ANN001
        import torch
        return orig(shape, seed, dtype=dtype or torch.float32, device="cpu")

    mod.seeded_randn = cpu_randn
    try:
        yield
    finally:
        mod.seeded_randn = orig


def from_registry(
    op_name: str,
    *,
    candidate: Any | None = None,
    seed: int = 1,
    seeds: int = 1,
    candidate_dtype: Any = "float32",
    reference_dtype: Any = "float64",
    floors: Sequence[str] | None = None,
) -> MultiOutputReport:
    """Compare candidate against registry op op_name, with the aten reference at
    reference_dtype (default float64; "float32" is the practical torch fp32 target).
    candidate=None evaluates aten at candidate_dtype (the op's real per-dtype floor,
    useful for ops with no mpmath golden); otherwise it is a callable inputs -> outputs.
    seeds > 1 concatenates more input batches. Inputs aligned 1:1 with an output become
    x-axes; each output uses its own dtype grid (int/index outputs match exactly).
    """
    import torch

    ops = _load_ops()
    if op_name not in ops:
        raise KeyError(f"{op_name!r} not in registry ({len(ops)} ops); see list_registry_ops()")
    e = ops[op_name]
    if not callable(candidate) and candidate is not None and seeds > 1:
        raise ValueError("seeds>1 needs candidate=None or a callable (a precomputed bundle is one run)")
    ref_dt = _torch_dtype(torch, reference_dtype)
    cand_dt = _torch_dtype(torch, candidate_dtype)
    seed_list = [seed + i for i in range(max(seeds, 1))]

    names = None
    cand_parts: dict[str, list] = {}
    ref_parts: dict[str, list] = {}
    in_parts: dict[str, list] = {}
    for s in seed_list:
        with _cpu_inputs():
            inputs = e["inputs"](dict(e.get("dims") or {}), s)
        ref = _listify(e["aten"](_cast_inputs(inputs, ref_dt)))
        if candidate is None:
            cand = _listify(e["aten"](_cast_inputs(inputs, cand_dt)))
        else:
            cand = _listify(candidate(inputs) if callable(candidate) else candidate)
        names = names or output_names(e, len(ref))
        tnames = e.get("tensor_names") or [f"in{j}" for j in range(len(inputs))]
        for i, nm in enumerate(names):
            cand_parts.setdefault(nm, []).append(cand[i])
            ref_parts.setdefault(nm, []).append(ref[i])
        for j, t in enumerate(inputs):
            in_parts.setdefault(str(tnames[j]), []).append(t)

    one = len(seed_list) == 1
    cand_d = {nm: (p[0] if one else _cat(torch, p)) for nm, p in cand_parts.items()}
    ref_d = {nm: (p[0] if one else _cat(torch, p)) for nm, p in ref_parts.items()}
    in_d = {nm: (p[0] if one else _cat(torch, p)) for nm, p in in_parts.items()}
    rlabel = "f64" if "64" in str(reference_dtype) else _dtype_name(reference_dtype)
    return compare_outputs(
        cand_d, ref_d, op=f"{op_name} ({_dtype_name(candidate_dtype)} vs {rlabel})",
        names=names, inputs=in_d, floors=floors,
    )


def _listify(x: Any) -> list:
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _cat(torch: Any, parts: list) -> Any:
    """Concatenate flattened tensors across seeds (preserving dtype)."""
    return torch.cat([p.reshape(-1) for p in parts])


def _torch_dtype(torch: Any, name: Any) -> Any:
    key = str(name).lower().replace("torch.", "")
    return {
        "float64": torch.float64, "fp64": torch.float64, "double": torch.float64,
        "float32": torch.float32, "fp32": torch.float32, "float": torch.float32,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float16": torch.float16, "fp16": torch.float16, "half": torch.float16,
    }.get(key, torch.float64)


def _cast_inputs(inputs: Any, torch_dtype: Any) -> list:
    """Cast the float tensors in an input list to ``torch_dtype``; leave int /
    bool / index tensors untouched."""
    out = []
    for t in inputs:
        out.append(t.to(torch_dtype) if getattr(t, "is_floating_point", lambda: False)() else t)
    return out


def _dtype_name(name: Any) -> str:
    return str(name).lower().replace("torch.", "")


def output_names(entry: dict, n: int) -> list[str]:
    """Canonical per-output label convention for a registry entry: output_specs name attr/dict key, else 'out' (single) / 'outN' (multi)."""
    specs = entry.get("output_specs") or ()
    out = []
    for i in range(n):
        nm = None
        if i < len(specs):
            s = specs[i]
            nm = getattr(s, "name", None) or (s.get("name") if isinstance(s, dict) else None)
        out.append(nm or (f"out{i}" if n > 1 else "out"))
    return out


def main(argv: list[str] | None = None) -> int:
    """The registry check numscope's CLI had (`numscope registry` / `list-registry`)."""
    import argparse
    import sys
    from numscope.cli import add_output_args, emit, parse_float_dtype
    p = argparse.ArgumentParser(prog="python -m kernelbox.registry_ref", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("op", nargs="?", help="a registry op")
    p.add_argument("--list", action="store_true", help="list the ops in the reference registry")
    p.add_argument("--dtype", default="float32", type=parse_float_dtype,
                   help="candidate dtype for the self-test floor")
    p.add_argument("--seed", type=int, default=1)
    add_output_args(p)
    args = p.parse_args(argv)
    if args.list:
        print("\n".join(list_registry_ops()))
        return 0
    if not args.op:
        p.error("name an op, or pass --list")
    try:
        return emit(from_registry(args.op, candidate_dtype=args.dtype, seed=args.seed), args)
    except OSError as exc:      # an unwritable --out is a user error: one line, exit 2 (as numscope's CLI)
        print(f"{p.prog}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
