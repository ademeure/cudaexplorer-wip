"""kbox iterate — fast iteration on a kernel test file: load inputs and expected outputs, then
hot-reload ``run()`` on every save.

    kbox iterate <test_file.py>

    def init_once():                  # called once, inputs persist
        return {"inputs": [...], "expected": [...]}
    def init():                       # or: called every iteration, fresh inputs
        return {"inputs": [...], "expected": [...]}
    def run(inputs):                  # hot-reloaded on save
        return [output_tensor, ...]
"""
import argparse
import sys
import os


def main():
    p = argparse.ArgumentParser(
        prog="kbox iterate",
        description="Fast iteration on a kernel test file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
test file convention:
  def init_once():                  called once, inputs persist across saves
      return {"inputs": [...], "expected": [...]}
  def init():                       called every iteration, fresh inputs
      return {"inputs": [...], "expected": [...]}
  def run(inputs):                  hot-reloaded on every save
      return [output_tensor, ...]

  one of init() or init_once() is required (mutually exclusive).
  you can switch between them across reloads.

  optional hooks:
  def run(inputs, kernel):         gets KernelSession if "kernel" in state
  def post(outputs, state):         called after run+verify

examples:
  kbox iterate test_scale.py
  kbox iterate test_blend.py --atol 1e-3
  kbox iterate test_scale.py --once
  kbox iterate test_scale.py --once --bench --benchtime 2.0
""",
    )
    # A negative count parses, then fails in range() or silently runs nothing.
    def _nonneg_int(s):
        v = int(s)
        if v < 0:
            import argparse as _ap
            raise _ap.ArgumentTypeError(
                f"must be a non-negative integer, got {v}")
        return v

    def _positive_int(s):
        # 0 is no sentinel for --iters (the loop runs once first): omit it or use --benchtime.
        v = int(s)
        if v < 1:
            import argparse as _ap
            raise _ap.ArgumentTypeError(
                f"must be a positive integer, got {v}")
        return v

    p.add_argument("test_file", help="Path to test .py file")
    p.add_argument("--atol", type=float, default=1e-5,
                   help="Absolute tolerance for verification (default: 1e-5)")
    p.add_argument("--rtol", type=float, default=1e-5,
                   help="Relative tolerance for verification (default: 1e-5)")
    p.add_argument("--interval", type=float, default=0.3,
                   help="File poll interval in seconds (default: 0.3)")
    dump_group = p.add_mutually_exclusive_group()
    dump_group.add_argument("--dump", metavar="PATH",
                   help="Write HDF5/PT diff on failure (all outputs)")
    dump_group.add_argument("--dump_min", metavar="PATH",
                   help="Write HDF5/PT diff on failure (only failed outputs)")
    dump_group.add_argument("--dump_max", metavar="PATH",
                   help="Write HDF5/PT diff on failure (all outputs + inputs)")
    p.add_argument("--once", action="store_true",
                   help="Run once then exit (no file watching)")
    p.add_argument("--bench", action="store_true",
                   help="Benchmark after each successful verification")
    p.add_argument("--warmup", type=_nonneg_int, default=10,
                   help="Benchmark warmup iterations (default: 10)")
    p.add_argument("--iters", type=_positive_int, default=None,
                   help="Benchmark iterations (default: 100, or unlimited with --benchtime)")
    p.add_argument("--benchtime", type=float, default=None,
                   help="Max benchmark time in seconds (default: no limit)")
    p.add_argument("--timeout", type=float, default=None,
                   help="Worker dispatch timeout in seconds (default: KBOX_KERNEL_TIMEOUT_S, else 0.75)")
    p.add_argument("--l2-flush", type=_nonneg_int, default=None, metavar="N",
                   help="L2 flush passes before benchmark loop (default: off for run_fn, 1 for kernel)")
    p.add_argument("--l2-flush-per-iter", type=_nonneg_int, default=None, metavar="N",
                   help="L2 flush passes per benchmark iteration (default: off for run_fn, 1 for kernel)")
    p.add_argument("--l2-dirty", action="store_true",
                   help="Use dirty (read+write) L2 flush instead of read-only")
    p.add_argument("--isolated-kernel-benchmark", action="store_true",
                   help="Run kernel_mode() planning in a one-shot isolated subprocess")
    p.add_argument("--fuzz", type=_nonneg_int, default=0, metavar="N",
                   help="Auto-fuzz with N random+special seeds (requires reference() in test file)")
    p.add_argument("--probe", action="store_true",
                   help="Adversarial probing: inject sentinels (nan/inf/-inf/0/1) at "
                        "strategic positions (requires reference() in test file)")
    p.add_argument("--verify-precision", action="store_true",
                   help="Print precision metrics (RMS, max_rel) after each pass "
                        "(requires reference() in test file)")
    p.add_argument("--no-fast-math", action="store_true",
                   help="CUDA sources compile with --use_fast_math by default; this "
                        "compiles them IEEE (no fast math)")

    args = p.parse_args()

    if not os.path.isfile(args.test_file):
        print(f"Error: file '{args.test_file}' not found.", file=sys.stderr)
        sys.exit(1)

    dump_path = args.dump or args.dump_min or args.dump_max
    dump_mode = "min" if args.dump_min else "max" if args.dump_max else None

    from kernelbox.dev import require_cuda_device
    require_cuda_device()      # before the test file's own torch calls
    from kernelbox.iterate import watch_file
    ok = watch_file(args.test_file, atol=args.atol, rtol=args.rtol,
                    interval=args.interval, dump=dump_path, dump_mode=dump_mode,
                    once=args.once, bench=args.bench, warmup=args.warmup,
                    iters=args.iters, benchtime=args.benchtime,
                    timeout=args.timeout, l2_flush=args.l2_flush,
                    l2_flush_per_iter=args.l2_flush_per_iter,
                    l2_dirty=args.l2_dirty,
                    isolated_kernel_benchmark=args.isolated_kernel_benchmark,
                    fuzz_seeds=args.fuzz, probe=args.probe,
                    verify_precision=args.verify_precision,
                    math="ieee" if args.no_fast_math else None)
    if args.once and ok is False:  # --once reports a FAIL via rc
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        # Matched by name so --help does not import torch.
        if type(exc).__name__ != "NoCudaDeviceError":
            raise
        sys.exit(f"kbox iterate: {exc}")
