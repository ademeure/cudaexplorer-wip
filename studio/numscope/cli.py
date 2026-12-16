"""numscope command line — compare a candidate kernel's output to a reference.

    numscope studio    run.h5 y --out report.html
    numscope outputs   --candidate cand.npz --reference ref.npz --inputs in.npz
    numscope reference OP --dtype fp32        # compare a library operation to a golden reference
    numscope binary    OP --dtype fp32 --out h.html   # 2D (a,b) error-map heatmap
    numscope profile   OP --candidate-npy out.npy --inputs-npy in.npy   # 1 output vs golden
    numscope demo [log1p|exp|hypot] --out report.html
    numscope list-golden

Use studio for a comparison downloaded from H5 Explorer. Use outputs for
two .npy arrays, named .npz archives or TorchGraph .h5 dumps. For dumps,
add --with-editable ./torchgraph before numscope in your uv run command.
The --out flag writes a standalone HTML report and --json prints the summary.
NumScope runs without a GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from numscope import (
    __version__,
    available_golden,
    compare_files,
    dtype_params,
    profile_arrays,
    profile_binary,
    profile_op,
    save_html,
)
from numscope.ingest import InputBundleError, MissingDumpReader, _load_numpy, compare_studio_run

# Library evaluators for `reference` and `binary` (_eval_in_dtype): native precision where numpy
# has the dtype (fp16/fp32/fp64); bf16 and fp8 e4m3 round the inputs to the dtype, evaluate in
# fp64 and round the result.
from numscope.references import _NUMPY_FP64 as _NUMPY_OPS

_NUMPY_BIN: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
    "pow": np.power, "atan2": np.arctan2, "hypot": np.hypot,
    "maximum": np.maximum, "minimum": np.minimum,
}


def add_output_args(sp: argparse.ArgumentParser) -> None:
    """--out, --json, --full-json: where a report goes (emit reads them)."""
    sp.add_argument("--out", help="write a self-contained HTML report to this path")
    sp.add_argument("--json", action="store_true", help="emit JSON to stdout")
    sp.add_argument("--full-json", action="store_true",
                    help="with --json, emit the full to_dict() instead of the summary")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="numscope", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"numscope {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sr = sub.add_parser("reference", help="profile a dtype's library fn vs the true golden")
    sr.add_argument("op")
    sr.add_argument("--dtype", default="float32", type=parse_float_dtype)
    sr.add_argument("--sample-n", type=int, default=4000)
    sr.add_argument("--seed", type=int, default=0)
    add_output_args(sr)

    pp = sub.add_parser("profile", help="profile candidate .npy outputs vs golden/truth")
    pp.add_argument("op")
    pp.add_argument("--candidate-npy", required=True, help=".npy of the candidate (kernel) outputs")
    pp.add_argument("--inputs-npy", help=".npy of the inputs fed to the op (for golden + x-axis)")
    pp.add_argument("--truth-npy", help=".npy of a reference; overrides the mpmath golden")
    pp.add_argument("--dtype", default="float32", type=parse_float_dtype)
    add_output_args(pp)

    br = sub.add_parser("binary", help="profile a binary op's library fn vs golden (2D a,b map)")
    br.add_argument("op")
    br.add_argument("--dtype", default="float32", type=parse_float_dtype)
    br.add_argument("--n-side", type=int, default=96)
    add_output_args(br)

    studio = sub.add_parser("studio", help="compare one saved output from KernelScope's H5 Explorer")
    studio.add_argument("file", help="the downloaded .h5 run")
    studio.add_argument("name", help="output name without out_, for example y")
    studio.add_argument("--expected", action="store_true", help="compare with plan values instead of the reference")
    add_output_args(studio)

    op_ = sub.add_parser("outputs", help="compare candidate vs reference output bundles (.h5/.npz/.npy)")
    op_.add_argument("--candidate", required=True, help="candidate output bundle path")
    op_.add_argument("--reference", required=True, help="reference output bundle path")
    op_.add_argument(
        "--inputs",
        help="optional input bundle path; aligned tensors become localization axes",
    )
    op_.add_argument("--op", default=None, help="op name for the report title (default: candidate filename)")
    op_.add_argument(
        "--dtypes",
        default=None,
        type=_parse_dtype_overrides,
        help="per-output dtype override, e.g. y=bfloat16,rstd=float32",
    )
    add_output_args(op_)

    dp = sub.add_parser("demo", help="render a built-in demo report")
    dp.add_argument("which", nargs="?", default="log1p", choices=["log1p", "exp", "hypot"])
    add_output_args(dp)

    sub.add_parser("list-golden", help="list ops with a true (mpmath) golden")

    args = p.parse_args(argv)
    try:
        return _dispatch(args)
    except MissingDumpReader:
        print(
            "numscope outputs: TorchGraph .h5 dumps need --with-editable ./torchgraph before numscope in your uv run "
            "command. For a run from H5 Explorer, use numscope studio FILE OUTPUT.",
            file=sys.stderr,
        )
        return 2
    except (OSError, InputBundleError) as exc:
        # a missing input, corrupt .npy, or unwritable --out is a user error: one line,
        # not a numpy traceback (the argparse-level errors exit 2 too). Any other
        # ValueError is a bug and keeps its traceback.
        print(f"numscope {args.cmd}: {exc}", file=sys.stderr)
        return 2


def _load_npy(path: str) -> np.ndarray:
    return _load_numpy(Path(path), expect_archive=False)


def _dispatch(args: argparse.Namespace) -> int:
    if args.cmd == "list-golden":
        print("\n".join(available_golden()))
        return 0
    if args.cmd == "reference":
        return _golden_command(lambda: _cmd_reference(args))
    if args.cmd == "binary":
        return _golden_command(lambda: _cmd_binary(args))
    if args.cmd == "profile":
        return _golden_command(lambda: _cmd_profile(args))
    if args.cmd == "studio":
        return emit(compare_studio_run(args.file, args.name, expected=args.expected), args)
    if args.cmd == "outputs":
        rep = compare_files(
            args.candidate,
            args.reference,
            op=args.op,
            dtypes=args.dtypes,
            inputs=args.inputs,
        )
        return emit(rep, args)
    if args.cmd == "demo":
        from numscope.examples import DEMOS
        return _golden_command(lambda: emit(DEMOS[args.which](), args))
    return 1


def _golden_command(run: Callable[[], int]) -> int:
    """Give CLI users a useful hint when the optional golden extra is absent."""
    try:
        return run()
    except ModuleNotFoundError as exc:
        if exc.name != "mpmath":
            raise
        print(
            "mpmath is required for golden references. Add --with-editable './studio/numscope[golden]' "
            "before numscope in your uv run command.",
            file=sys.stderr,
        )
        return 2


def _parse_dtype_overrides(value: str) -> dict[str, str]:
    """Parse ``NAME=DTYPE[,NAME=DTYPE...]`` without silent overwrites."""
    result: dict[str, str] = {}
    for raw_item in value.split(","):
        item = raw_item.strip()
        if "=" not in item:
            raise argparse.ArgumentTypeError(
                f"invalid --dtypes item {item!r}; expected NAME=DTYPE"
            )
        name, dtype = (part.strip() for part in item.split("=", 1))
        if not name or not dtype:
            raise argparse.ArgumentTypeError(
                f"invalid --dtypes item {item!r}; name and dtype must be non-empty"
            )
        if name in result:
            raise argparse.ArgumentTypeError(
                f"duplicate --dtypes output name {name!r}"
            )
        try:
            dtype = dtype_params(dtype).name
        except ValueError as e:
            try:
                exact_dtype = np.dtype(dtype.removeprefix("torch."))
            except (TypeError, ValueError):
                raise argparse.ArgumentTypeError(str(e)) from e
            if exact_dtype.kind not in "biu":
                raise argparse.ArgumentTypeError(str(e)) from e
            dtype = exact_dtype.name
        result[name] = dtype
    return result


def parse_float_dtype(value: str) -> str:
    """An argparse type: a float dtype numscope knows, by its canonical name."""
    try:
        return dtype_params(value).name
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


_NUMPY_DTYPES = {
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
}


def _eval_in_dtype(fn: Callable[..., np.ndarray], canonical_dt: str, *arrays: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        npdt = _NUMPY_DTYPES.get(canonical_dt)
        if npdt is not None:
            return fn(*(a.astype(npdt) for a in arrays)).astype(np.float64)
        from numscope.metrics import round_to_dtype
        return round_to_dtype(fn(*(round_to_dtype(a, canonical_dt) for a in arrays)), canonical_dt)


def _cmd_reference(args: argparse.Namespace) -> int:
    op = args.op
    if op not in _NUMPY_OPS:
        print(f"no library evaluator for {op!r}; supported: {sorted(_NUMPY_OPS)}", file=sys.stderr)
        return 2

    fn = _NUMPY_OPS[op]
    from numscope.metrics import dtype_params

    canonical_dt = dtype_params(args.dtype).name
    rep = profile_op(op, lambda xs: _eval_in_dtype(fn, canonical_dt, xs), args.dtype,
                     sample_n=args.sample_n, seed=args.seed)
    return emit(rep, args)


def _cmd_binary(args: argparse.Namespace) -> int:
    op = args.op
    if op not in _NUMPY_BIN:
        print(f"no library evaluator for binary {op!r}; supported: {sorted(_NUMPY_BIN)}",
              file=sys.stderr)
        return 2
    fn = _NUMPY_BIN[op]
    from numscope.metrics import dtype_params

    canonical_dt = dtype_params(args.dtype).name
    rep = profile_binary(op, lambda a, b: _eval_in_dtype(fn, canonical_dt, a, b),
                         args.dtype, n_side=args.n_side)
    return emit(rep, args)


def _cmd_profile(args: argparse.Namespace) -> int:
    cand = _load_npy(args.candidate_npy)
    inputs = _load_npy(args.inputs_npy) if args.inputs_npy else None
    if args.truth_npy:
        rep = profile_arrays(cand, _load_npy(args.truth_npy), args.dtype,
                             op=args.op, inputs=inputs, truth_label="supplied .npy")
    else:
        if inputs is None:
            print("--inputs-npy is required when using the mpmath golden "
                  "(or pass --truth-npy)", file=sys.stderr)
            return 2
        rep = profile_op(args.op, cand, args.dtype, inputs=inputs)
    return emit(rep, args)


def emit(rep: Any, args: argparse.Namespace) -> int:
    """Print the report (--json: its summary) and write --out's HTML; 0."""
    did = False
    if getattr(args, "json", False):
        obj = rep.to_dict() if getattr(args, "full_json", False) else rep.summary()
        from numscope.html import _safe_json  # reuse the NaN/numpy-safe encoder
        print(_safe_json(obj))
        did = True
    if getattr(args, "out", None):
        save_html(rep, args.out)
        print(f"wrote {args.out}", file=sys.stderr)
        did = True
    if not did:
        print(rep.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
