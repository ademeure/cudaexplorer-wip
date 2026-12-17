"""CLI: run any script with torch.compile replaced by aten capture+install, patched before the script
runs. torch_graph's flags go before the target; after it only when the script's source does not
mention them; after ``--`` everything is the script's. A flag both claim is refused, never guessed."""

import argparse
import os
import re
import runpy
import sys


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m torch_graph install",
        description="Run a script with torch.compile replaced by aten capture+install.",
        epilog="torch_graph flags go before or after the target; arguments after `--` go to the script verbatim.",
        allow_abbrev=False,
    )
    parser.add_argument("script", nargs="?", help="Path to Python script")
    parser.add_argument("-m", dest="module", help="Run a module (like python -m)")
    parser.add_argument("--cache-dir", default=".torch_graph_cache",
                        help="Directory for cached aten files (default: .torch_graph_cache)")
    parser.add_argument("--recapture", action="store_true",
                        help="Force re-capture even if cache exists")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress auto_install status messages")
    shape_mode = parser.add_mutually_exclusive_group()
    shape_mode.add_argument("--static", action="store_true",
                            help="Capture with static shapes (batch size etc. will be hardcoded)")
    shape_mode.add_argument("--dynamic", action="store_true",
                            help="(default, kept for backwards compatibility)")
    parser.add_argument("--graph", action="store_true",
                        help="Generate HTML graph visualization for each captured variant")
    tensor_mode = parser.add_mutually_exclusive_group()
    tensor_mode.add_argument("--record-tensors", action="store_true",
                             help="Record real tensor values inline in the .py file (large models: uses lots of disk)")
    tensor_mode.add_argument("--no-record-tensors", action="store_true",
                             help="(default) Don't record real tensor values (kept for backwards compatibility)")
    parser.add_argument("--h5", action="store_true",
                        help="Dump H5 tensor files alongside aten captures (implies --record-tensors)")
    parser.add_argument("--h5-functions", action="store_true",
                        help="Also dump H5 for compiled functions (optimizer steps etc.)")
    parser.add_argument("--no-pt", action="store_true",
                        help="Skip saving .pt tensor files (useful with --h5 to avoid duplication)")
    parser.add_argument("--max-steps", type=_nonnegative_int, default=0,
                        help="Exit after this many training steps (0 = run forever). "
                             "Useful for scripts without early stopping.")
    parser.add_argument("--no-capture-optimizer", action="store_true",
                        help="Don't auto-capture optimizer.step() aten graphs")
    parser.add_argument("--replay-optimizer", action="store_true",
                        help="Replay captured optimizer aten on subsequent step() calls "
                             "(instead of running eagerly)")
    parser.add_argument("--verify", type=_nonnegative_int, default=0, metavar="N",
                        help="Run N training steps, print loss summary, write training_summary.json "
                             "in the cache dir, then exit. Implies --replay-optimizer.")
    parser.add_argument("--record-steps", action="store_true",
                        help="Record per-step losses to training_summary.json in cache dir (at exit)")
    parser.add_argument("--json-ir", action="store_true",
                        help="Save a lossless JSON IR file (.json) alongside each captured aten .py")
    parser.add_argument("--capture-batch-size", type=_nonnegative_int, default=0, metavar="N",
                        help="Override batch size during capture (useful to avoid OOM on large models; "
                             "0 = use original batch size)")
    parser.add_argument("--offload-saved", action="store_true",
                        help="Offload saved tensors to CPU during capture to reduce GPU memory usage")
    parser.add_argument("--use-inductor", action="store_true",
                        help="Use Inductor backend instead of aot_eager for capture")
    parser.add_argument("--compile-aten", action="store_true",
                        help="torch.compile the loaded aten forward/backward for Triton fusion")
    return parser


def main():
    # sys.argv[0]="torch_graph", [1]="install"
    args, rest = parse_install_args(sys.argv[2:])

    import torch_graph.auto_install as ai
    # --verify implies --replay-optimizer and sets exit_after_capture
    replay = args.replay_optimizer or args.verify > 0
    exit_after = args.verify if args.verify > 0 else args.max_steps

    ai.configure(
        cache_dir=args.cache_dir,
        verbose=not args.quiet,
        force_recapture=args.recapture,
        dynamic=not args.static,
        generate_graph=args.graph,
        record_real_tensors=args.record_tensors or args.h5,
        dump_h5=args.h5,
        dump_h5_functions=args.h5_functions,
        skip_pt=args.no_pt,
        exit_after_capture=exit_after,
        capture_optimizer=not args.no_capture_optimizer,
        replay_optimizer=replay,
        verify_steps=args.verify,
        record_steps=args.record_steps,
        save_json_ir=args.json_ir,
        capture_batch_size=args.capture_batch_size,
        offload_saved=args.offload_saved,
        use_inductor=args.use_inductor,
        compile_aten=args.compile_aten,
    )
    # auto_install.patch() is called on import, torch.compile is already patched.

    if args.module:
        sys.argv = [args.module] + rest
        runpy.run_module(args.module, run_name="__main__", alter_sys=True)
    else:
        script = os.path.abspath(args.script)
        if not os.path.isfile(script):
            print(f"Error: {script} not found", file=sys.stderr)
            sys.exit(1)
        sys.argv = [script] + rest
        script_dir = os.path.dirname(script)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        runpy.run_path(script, run_name="__main__")


def _option_arity(parser):
    arity = {}
    for action in parser._actions:
        for opt in action.option_strings:
            arity[opt] = action.nargs != 0
    return arity


def _split_args(argv, arity):
    """(pre-target, target tokens, post-target, passthrough, separated): separated means a ``--``
    came before the target, so every later token is the script's."""
    pre = []
    i = 0
    target = []
    while i < len(argv):
        arg = argv[i]
        if arg == "-m":
            target = argv[i:i + 2] if i + 1 < len(argv) else ["-m"]
            i += 2
            break
        if arg.startswith("-m") and not arg.startswith("--"):
            # compact spellings argparse also takes: -mpkg.mod, -m=pkg.mod
            target = ["-m", arg[2:].removeprefix("=")]
            i += 1
            break
        if arg == "--":
            # `install [flags] -- train.py args...`: like python itself, the
            # next token is the script and everything after it is its own.
            target = argv[i + 1:i + 2]
            return pre, target, [], argv[i + 2:], True
        if arg.startswith("-") and arg != "-":
            pre.append(arg)
            i += 1
            if arity.get(arg) and i < len(argv):
                pre.append(argv[i])
                i += 1
            continue
        target = [arg]
        i += 1
        break
    post = argv[i:]
    passthrough = []
    if "--" in post:
        k = post.index("--")
        post, passthrough = post[:k], post[k + 1:]
    return pre, target, post, passthrough, False


def _module_source(module):
    """Source of the file ``python -m module`` would run, via PathFinder (no import), or None; a
    parent rewriting __path__ is not followed."""
    import importlib
    from importlib.machinery import PathFinder

    importlib.invalidate_caches()

    def find(name, path):
        try:
            return PathFinder.find_spec(name, path)
        except (ImportError, ValueError):
            return None

    parts = module.split(".")
    path = None
    spec = None
    for k in range(len(parts)):
        spec = find(".".join(parts[:k + 1]), path)
        if spec is None:
            return None
        if k < len(parts) - 1:
            path = spec.submodule_search_locations
            if path is None:
                return None
    if spec.submodule_search_locations is not None:
        spec = find(module + ".__main__", spec.submodule_search_locations)
    origin = getattr(spec, "origin", None) if spec is not None else None
    if not origin or not origin.endswith(".py") or not os.path.isfile(origin):
        return None
    try:
        with open(origin, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _target_mentions(source, flag):
    """flag appears in the target's source as a dashed token or its prefix (argparse
    abbreviations)."""
    return re.search(r"(?<![\w-])" + re.escape(flag), source) is not None


def parse_install_args(argv):
    """Parse ``python -m torch_graph install`` argv into (args, script_argv); exit 2 on a refused
    command line."""
    parser = _build_parser()
    arity = _option_arity(parser)
    pre, target, post, passthrough, separated = _split_args(argv, arity)
    if not target:
        parser.parse_args(pre)  # --help prints and exits; bad flags error
        parser.error("Provide a script path or -m module")
    if separated:
        # the script is named literally (it may start with a dash), so it
        # never goes through argparse
        args = parser.parse_args(pre)
        if args.module:
            parser.error(f"give a script or -m module, not both "
                         f"(script {target[0]!r}, module {args.module!r})")
        args.script = target[0]
        return args, passthrough
    if target[0] == "-m":
        if len(target) < 2 or not target[1]:
            parser.error("argument -m: expected one argument")
        target_name = target[1]
        source = _module_source(target[1])
    else:
        target_name = target[0]
        try:
            with open(target[0], encoding="utf-8", errors="replace") as f:
                source = f.read()
        except OSError:
            source = None  # main() reports a missing script

    def refuse(flag, why):
        parser.error(
            f"{flag} after {target_name} is ambiguous: {why}. Put it before "
            f"{target_name} for torch_graph ('install {flag} {target_name}'), "
            f"or after '--' for the script ('install {target_name} -- {flag}')."
        )

    ours, rest = [], []
    taken = []
    i = 0
    while i < len(post):
        arg = post[i]
        flag = arg.split("=", 1)[0] if arg.startswith("--") else arg
        if flag not in arity:
            rest.append(arg)
            i += 1
            continue
        if flag in ("-h", "--help"):
            refuse(flag, "torch_graph's help, or the script's")
        if flag == "-m":
            parser.error(f"-m after {target_name}: torch_graph takes one "
                         f"target. To pass -m to the script, put it after "
                         f"'--' ('install {target_name} -- -m ...').")
        if source is None:
            refuse(flag, f"it is a torch_graph flag, and {target_name}'s "
                         "source could not be read to check whether the "
                         "script takes it too")
        if _target_mentions(source, flag):
            refuse(flag, f"it is a torch_graph flag, and {target_name} "
                         "mentions it, so the script may take it too")
        ours.append(arg)
        taken.append(arg)
        i += 1
        if arity[flag] and "=" not in arg:
            if i >= len(post):
                parser.error(f"argument {flag}: expected one argument")
            ours.append(post[i])
            taken.append(post[i])
            i += 1
    args = parser.parse_args(pre + ours + target)
    if args.script and args.module:
        parser.error(f"give a script or -m module, not both "
                     f"(script {args.script!r}, module {args.module!r})")
    if taken and not args.quiet:
        print(f"torch_graph install: using {' '.join(taken)} from after "
              f"{target_name} (put it after '--' to pass it to the script)",
              file=sys.stderr)
    return args, rest + passthrough
