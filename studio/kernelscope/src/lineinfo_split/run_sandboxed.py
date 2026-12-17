"""``python -P -m lineinfo_split.run_sandboxed [--private-sends] (-m MODULE | SCRIPT) ARGS...``: run
MODULE (or SCRIPT) as ``python -m MODULE ARGS...`` would, inside the tool sandbox of the op that started
this process.

A serve that sandboxes its tools runs our own Python children unwrapped and hands them its op's tool
roots in ``KSCOPE_EPH_TOOLBOX``, which a child installs when it imports this package (toolbox.py). A
child whose code never imports it, such as kbox climb (serve/climb_ops.py), runs here instead, so the
nvcc, ptxas and nvdisasm it starts get only those roots. A sandbox that was handed over but did not
install refuses, so the module never runs with its tools unconfined.

``--private-sends`` is for a person's backend, whose operations send runs only to a KernelBox that
keeps nothing (serve/private_remote.py). Every run this process sends first checks that the KernelBox
still says so (kbox_client._require_storeless_server), as the operation's own runs do. rsi_core.mcp
runs the check in the thread that makes the call, so it holds for a module that calls from its main
thread, as kbox climb does."""
from __future__ import annotations

import contextlib
import os
import runpy
import sys

from . import toolbox

_USAGE = "usage: python -m lineinfo_split.run_sandboxed [--private-sends] (-m MODULE | SCRIPT) ARGS..."


def _private_sends(stack: contextlib.ExitStack) -> None:
    """Hold this process's runs to a KernelBox that keeps nothing, for the life of ``stack``."""
    from rsi_core import mcp, serve_mode
    from . import kbox_client

    def check(tool, _url, _token, _client):
        if tool in kbox_client._RUN_SENDS:
            kbox_client._require_storeless_server()
    stack.enter_context(serve_mode.remote_scope())
    stack.enter_context(kbox_client.private_mode_scope("storeless"))
    stack.enter_context(mcp.observing_calls(check))


def main(argv) -> None:
    private = argv[:1] == ["--private-sends"]
    argv = argv[1:] if private else argv
    module = argv[1] if argv[:1] == ["-m"] and len(argv) > 1 else None
    if module is None and (not argv or argv[0].startswith("-")):
        sys.exit(_USAGE)
    from rsi_core.mcp import CLIENT_ID_ENV
    if private and not os.environ.get(CLIENT_ID_ENV):
        # a person's sends go as the person, never as the serve's own client
        sys.exit(f"{module or argv[0]}: refused, because --private-sends needs the person's KernelBox "
                 f"client id in {CLIENT_ID_ENV}")
    if os.environ.get(toolbox.ENV) and not toolbox.sandboxed():
        sys.exit(f"{module or argv[0]}: refused, because the tool sandbox its serve handed over "
                 "did not install")
    with contextlib.ExitStack() as stack:
        if private:
            _private_sends(stack)
        if module is not None:
            sys.argv = [module, *argv[2:]]
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        else:
            sys.argv = list(argv)
            runpy.run_path(argv[0], run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
