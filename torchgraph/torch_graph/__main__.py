"""CLI entry point — ``python -m torch_graph <subcommand> ...``.

Subcommands (each accepts ``--help`` for its full flags):

  python -m torch_graph <script.py> [flags]   Auto-extract aten graphs (default)
  python -m torch_graph install <script.py>   Run a script with torch.compile
                                              replaced by aten capture+install
  python -m torch_graph dump <script.py>      Dump grouped tensor data
  python -m torch_graph kbox <h5_file>        Render kernelbox test scripts
                                              from an op dump (--list,
                                              --group SEL, --all, --chain),
                                              or run_cubin items (--remote)
  python -m torch_graph kbox-submit <dir>     Check the --remote items on a
                                              hosted GPU (KernelBox MCP)

The default extractor's flags: ``python -m torch_graph <script.py> --help``.
``torch_graph.explain()`` is a Python API only.
"""
import sys


def main() -> None:
    # Keep top-level dispatch lightweight so `--help` and invalid invocations do not import torch.
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__.strip(), file=sys.stdout if args else sys.stderr)
        sys.exit(0 if args else 2)
    cmd = args[0]
    if cmd == "explain":
        sys.exit("python -m torch_graph explain: not a CLI — call torch_graph.explain() from Python.")
    if cmd == "dump":
        from torch_graph.op_dump import dump_cli
        sys.argv = [sys.argv[0] + " dump"] + args[1:]
        dump_cli()
    elif cmd == "install":
        from torch_graph._install_cli import main as install_main
        install_main()
    elif cmd == "kbox":
        from torch_graph.kbox_render import kbox_cli
        sys.argv = [sys.argv[0] + " kbox"] + args[1:]
        kbox_cli()
    elif cmd == "kbox-submit":
        from torch_graph.kbox_remote import submit_cli
        submit_cli(args[1:])
    else:
        from torch_graph.auto import main as auto_main
        auto_main()


if __name__ == "__main__":
    main()
