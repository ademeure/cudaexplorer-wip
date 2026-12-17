"""KernelBox-backed runner for the retired QuickRunCUDA CLI: the six-argument ``kernel(A, B, C,
int0, int1, int2)`` ABI, the old buffer and launch flags and the ``output.cubin`` artifact,
everything else delegated to :class:`kernelbox.dev.KernelSession`. ``python -m
kernelbox.quickrun_compat`` or ``kbox quickrun``."""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from rsi_core.io import atomic_write_bytes

_DEFAULT_DWORDS = 64 * 1024 * 1024
_CUBIN_NAME = "output.cubin"
_DUMP_FORMATS = ("raw", "int_csv", "float_csv")
#: lab/quickrun/QuickRunCUDA's reserved exit: no kernel was launched, NOT MEASURED. Any other
#: non-zero exit is read as a statement about the kernel.
NOT_MEASURED = 97


class NotMeasured(RuntimeError):
    """This run cannot reach a kernel (no CUDA GPU here): exit NOT_MEASURED."""


@dataclass(frozen=True)
class QuickRunConfig:
    source: Path | None
    cubin: Path
    reuse_cubin: bool
    dwords_a: int
    dwords_b: int
    dwords_c: int
    threads: int
    blocks: int
    smem: int
    int_args: tuple[int, int, int]
    timed_runs: int
    random_a: bool
    random_b: bool
    random_mask: int
    random_seed: int
    load_c: Path | None
    dump_c: Path | None
    dump_c_format: str
    persistent_blocks: bool
    # KernelSession(math=...): None is fast math (the default), "ieee" is --no-fast-math
    math: str | None = None


def _bounded_int(value: str, *, minimum: int, maximum: int, label: str) -> int:
    try:
        parsed = int(value, 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{label} must be an integer") from exc
    if not minimum <= parsed <= maximum:
        raise argparse.ArgumentTypeError(
            f"{label} must be in [{minimum}, {maximum}], got {parsed}"
        )
    return parsed


def _positive(value: str) -> int:
    return _bounded_int(value, minimum=1, maximum=(1 << 61) - 1,
                        label="value")


def _threads(value: str) -> int:
    return _bounded_int(value, minimum=1, maximum=1024, label="threads")


def _nonnegative(value: str) -> int:
    return _bounded_int(value, minimum=0, maximum=(1 << 31) - 1,
                        label="value")


def _i32(value: str) -> int:
    return _bounded_int(value, minimum=-(1 << 31), maximum=(1 << 31) - 1,
                        label="kernel integer argument")


def _u32(value: str) -> int:
    return _bounded_int(value, minimum=0, maximum=(1 << 32) - 1,
                        label="32-bit mask/seed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kbox quickrun",
        description=(
            "Run the legacy QuickRunCUDA six-argument ABI through KernelBox. "
            "Compilation writes output.cubin in the current directory."
        ),
    )
    parser.add_argument("source", nargs="?", help="CUDA source (overrides -f)")
    parser.add_argument("-f", "--kernel-filename", dest="source_option",
                        help="CUDA source file")
    parser.add_argument("--reuse-cubin", action="store_true",
                        help="load ./output.cubin instead of compiling source")
    parser.add_argument("--no-fast-math", action="store_true",
                        help="the source compiles with --use_fast_math by default; "
                             "this compiles it IEEE (no fast math)")

    parser.add_argument("-A", "--arrayDwordsA", dest="dwords_a", type=_positive,
                        default=_DEFAULT_DWORDS, help="A size in 32-bit words")
    parser.add_argument("-B", "--arrayDwordsB", dest="dwords_b", type=_positive,
                        default=_DEFAULT_DWORDS, help="B size in 32-bit words")
    parser.add_argument("-C", "--arrayDwordsC", dest="dwords_c", type=_positive,
                        default=_DEFAULT_DWORDS, help="C size in 32-bit words")
    parser.add_argument("-t", "--threadsPerBlock", dest="threads", type=_threads,
                        default=32, help="blockDim.x")
    parser.add_argument("-b", "--blocksPerGrid", dest="blocks", type=_positive,
                        default=1, help="gridDim.x")
    parser.add_argument("-s", "--sharedMemoryBlockBytes", dest="smem",
                        type=_nonnegative, default=0,
                        help="dynamic shared memory bytes")
    parser.add_argument("-p", "--persistentBlocks", "--persistent-blocks",
                        dest="persistent_blocks", action="store_true",
                        help="set gridDim.x to the GPU SM count")

    parser.add_argument("-0", "--kernel-int-arg0", dest="int0", type=_i32,
                        default=0)
    parser.add_argument("-1", "--kernel-int-arg1", dest="int1", type=_i32,
                        default=0)
    parser.add_argument("-2", "--kernel-int-arg2", dest="int2", type=_i32,
                        default=0)
    parser.add_argument("-T", "--timedRuns", dest="timed_runs",
                        type=_nonnegative, default=0,
                        help="number of timed launches after the initial run")

    parser.add_argument("-r", "--randomA", dest="random_a", action="store_true",
                        help="initialize A with deterministic random u32 values")
    parser.add_argument("--randomB", dest="random_b", action="store_true",
                        help="initialize B with deterministic random u32 values")
    parser.add_argument("--randomMask", dest="random_mask", type=_u32,
                        default=0xFFFFFFFF, help="bit-mask applied to random words")
    parser.add_argument("--randomSeed", dest="random_seed", type=_u32,
                        default=1234, help="random seed")

    parser.add_argument("--load-c", help="raw C input; must be exactly C*4 bytes")
    parser.add_argument("--dump-c", help="write C after execution")
    parser.add_argument("--dump-c-format", choices=_DUMP_FORMATS, default="raw")
    return parser


def _normalize_legacy_int_argv(argv: Sequence[str]) -> list[str]:
    """Let the legacy digit options consume negative values (``-0 -3``), which argparse would
    read as options; only valid integers are joined."""
    result: list[str] = []
    i = 0
    values = list(argv)
    while i < len(values):
        token = values[i]
        if token in {"-0", "-1", "-2"} and i + 1 < len(values):
            candidate = values[i + 1]
            try:
                int(candidate, 0)
            except ValueError:
                pass
            else:
                result.append(f"{token}={candidate}")
                i += 2
                continue
        result.append(token)
        i += 1
    return result


def parse_config(argv: Sequence[str] | None = None,
                 *, cwd: str | os.PathLike[str] | None = None) -> QuickRunConfig:
    parser = build_parser()
    raw_argv = sys.argv[1:] if argv is None else argv
    ns = parser.parse_args(_normalize_legacy_int_argv(raw_argv))
    root = Path(cwd) if cwd is not None else Path.cwd()
    source_arg = ns.source if ns.source is not None else ns.source_option
    source = Path(source_arg) if source_arg is not None else root / "default_kernel.cu"
    if not source.is_absolute():
        source = root / source
    source = source.resolve()
    cubin = (root / _CUBIN_NAME).resolve()

    if ns.reuse_cubin:
        source_value: Path | None = None
        if not cubin.is_file():
            parser.error(f"--reuse-cubin requires {cubin}")
        if ns.no_fast_math:
            parser.error("--no-fast-math applies to a source compile, not --reuse-cubin")
    else:
        source_value = source
        if not source.is_file():
            parser.error(f"CUDA source not found: {source}")

    load_c = (root / ns.load_c).resolve() if ns.load_c and not Path(ns.load_c).is_absolute() \
        else (Path(ns.load_c).resolve() if ns.load_c else None)
    dump_c = (root / ns.dump_c).resolve() if ns.dump_c and not Path(ns.dump_c).is_absolute() \
        else (Path(ns.dump_c).resolve() if ns.dump_c else None)
    if load_c is not None and not load_c.is_file():
        parser.error(f"--load-c file not found: {load_c}")

    return QuickRunConfig(
        source=source_value,
        cubin=cubin,
        reuse_cubin=bool(ns.reuse_cubin),
        dwords_a=ns.dwords_a,
        dwords_b=ns.dwords_b,
        dwords_c=ns.dwords_c,
        threads=ns.threads,
        blocks=ns.blocks,
        smem=ns.smem,
        int_args=(ns.int0, ns.int1, ns.int2),
        timed_runs=ns.timed_runs,
        random_a=bool(ns.random_a),
        random_b=bool(ns.random_b),
        random_mask=ns.random_mask,
        random_seed=ns.random_seed,
        load_c=load_c,
        dump_c=dump_c,
        dump_c_format=ns.dump_c_format,
        persistent_blocks=bool(ns.persistent_blocks),
        math="ieee" if ns.no_fast_math else None,
    )


def _read_c_words(path: Path | None, dwords: int, np: Any) -> Any:
    if path is None:
        return None
    expected = dwords * 4
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(
            f"C input size ({actual} bytes) does not match -C {dwords} "
            f"({expected} bytes)"
        )
    # Copy: writable after the file-backed bytes die.
    return np.frombuffer(path.read_bytes(), dtype="<u4").view(np.int32).copy()


def _dump_c_words(path: Path, words: Any, fmt: str, np: Any) -> None:
    u32 = np.asarray(words, dtype=np.int32).view(np.uint32).reshape(-1)
    if fmt == "raw":
        with path.open("wb") as fh:
            fh.write(u32.astype("<u4", copy=False).tobytes())
        return

    f32 = u32.view(np.float32) if fmt == "float_csv" else None
    # QuickRunCUDA's sparse CSV: zero dwords are empty fields, separators kept.
    with path.open("w", encoding="utf-8") as fh:
        for start in range(0, u32.size, 65536):
            end = min(start + 65536, u32.size)
            fields = []
            for i in range(start, end):
                raw = int(u32[i])
                if raw == 0:
                    fields.append("")
                elif fmt == "int_csv":
                    fields.append(str(raw))
                else:
                    fields.append(f"{float(f32[i]):.2f}")
            text = ",".join(fields)
            if start:
                fh.write(",")
            fh.write(text)


def _write_cubin(path: Path, data: bytes) -> None:
    # 0600, as the tempfile this replaced made it; flushed before the rename
    atomic_write_bytes(path, data, create_mode=0o600)


def _legacy_params(session: Any, values: tuple[int, int, int], np: Any) -> list[Any]:
    """Build the frozen six-argument ABI in exact parameter order."""
    return [
        session.in_ptr(0),
        session.in_ptr(1),
        session.out_ptr(0),
        np.int32(values[0]),
        np.int32(values[1]),
        np.int32(values[2]),
    ]


def _randomize_words(tensor: Any, generator: Any, mask: int) -> None:
    tensor.random_(-(1 << 31), 1 << 31, generator=generator)
    if mask != 0xFFFFFFFF:
        signed_mask = mask if mask < (1 << 31) else mask - (1 << 32)
        tensor.bitwise_and_(signed_mask)


def _session_source(config: QuickRunConfig) -> dict:
    """The KernelSession source: the .cu, compiled with the run's math (absent: fast math)."""
    out: dict = {"kernel_path": str(config.source)}
    if config.math is not None:
        out["math"] = config.math
    return out


def run(config: QuickRunConfig) -> int:
    """Execute one compatibility run. Heavy CUDA imports stay lazy."""
    import numpy as np
    try:
        import torch
    except ModuleNotFoundError as exc:                  # name the fix, not the symptom
        if exc.name != "torch":
            raise
        raise ModuleNotFoundError(
            f"QuickRun needs PyTorch in {sys.executable}. Run it in a Python "
            "environment with CUDA-enabled PyTorch and access to a GPU. "
            "For KernelBox on Modal, see docs/clients.md."
        ) from exc

    from kernelbox.dev import KernelSession

    if not torch.cuda.is_available():
        raise NotMeasured("kbox quickrun requires a CUDA GPU")

    c_host = _read_c_words(config.load_c, config.dwords_c, np)
    device = torch.device("cuda")
    a = torch.zeros(config.dwords_a, dtype=torch.int32, device=device)
    b = torch.zeros(config.dwords_b, dtype=torch.int32, device=device)
    if config.random_a or config.random_b:
        generator = torch.Generator(device=device)
        generator.manual_seed(config.random_seed)
        if config.random_a:
            _randomize_words(a, generator, config.random_mask)
        if config.random_b:
            _randomize_words(b, generator, config.random_mask)

    blocks = config.blocks
    if config.persistent_blocks:
        blocks = torch.cuda.get_device_properties(device).multi_processor_count
        print(f"Using persistent blocks ({blocks} = 1 per SM)")

    source: str | bytes
    if config.reuse_cubin:
        source = config.cubin.read_bytes()
        if not source.startswith(b"\x7fELF"):
            raise ValueError(f"{config.cubin} is not an ELF cubin")
        session_kw = {"kernel_source": source}
    else:
        session_kw = _session_source(config)

    session = KernelSession(
        **session_kw,
        func_name="kernel",
        outputs=[f"int32;n={config.dwords_c}"],
        grid=blocks,
        block=config.threads,
        smem=config.smem,
        timeout=30.0,
    )
    try:
        if not config.reuse_cubin:
            if not session._is_cubin or not bytes(session._cubin).startswith(b"\x7fELF"):
                raise RuntimeError("NVRTC did not produce a native cubin")
            _write_cubin(config.cubin, bytes(session._cubin))
            # stderr: stdout keeps QuickRunCUDA's own lines
            print(f"Compiled {config.source.name}"
                  f"{session._math_note('--no-fast-math')}", file=sys.stderr)

        params = _legacy_params(session, config.int_args, np)
        resolved = session._resolve_inputs_and_outputs(
            (a, b), n=config.dwords_c, params=params
        )
        inputs, out_specs, n, _grid, _block, _smem, _params = resolved
        session._ensure_persistent_layout(list(inputs), out_specs, n)
        (c_output,) = session._current_outputs(out_specs)
        if c_host is None:
            c_output.zero_()
        else:
            c_output.copy_(torch.from_numpy(c_host))
        torch.cuda.current_stream(device).synchronize()

        result = session(
            a,
            b,
            n=config.dwords_c,
            grid=blocks,
            block=config.threads,
            smem=config.smem,
            params=params,
            clear_outputs=False,
        )
        if config.timed_runs:
            stats = session.benchmark(
                a,
                b,
                warmup=0,
                iters=config.timed_runs,
                n=config.dwords_c,
                grid=blocks,
                block=config.threads,
                smem=config.smem,
                params=params,
                clear_outputs=False,
                l2_flush=0,
                l2_flush_per_iter=0,
            )
            print(f"\n{stats['mean_ms']:.5f} ms\n")

        if config.dump_c is not None:
            _dump_c_words(
                config.dump_c,
                result.detach().cpu().contiguous().numpy(),
                config.dump_c_format,
                np,
            )
        return 0
    finally:
        session.close()


def main(argv: Sequence[str] | None = None) -> int:
    # Legacy contract: kernel printf reaches our stdout (the default DEVNULL keeps iterate clean).
    os.environ.setdefault("KBOX_WORKER_STDOUT", "inherit")
    try:
        config = parse_config(argv)
        return run(config)
    except NotMeasured as exc:
        print(f"kbox quickrun: NOT MEASURED, no kernel was launched: {exc}", file=sys.stderr)
        return NOT_MEASURED
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"kbox quickrun: {exc}", file=sys.stderr)
        # Legacy contract: a fault prints "error = NNN", the worker's numeric CUDA code.
        m = re.search(r"CUDA_ERROR_\w+\s*\((\d+)\)", str(exc))
        if m:
            print(f"error = {m.group(1)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
