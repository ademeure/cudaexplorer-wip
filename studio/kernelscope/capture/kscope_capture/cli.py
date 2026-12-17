"""The command line: ``run`` a script with capture on, ``push`` a cubin, or ``pull`` an edit.

::

    python -m kscope_capture run my_script.py args…
    python -m kscope_capture run -m my.module args…
    python -m kscope_capture run --load DIR my_script.py args…
    kscope-capture push kernel.cubin --source mm.py --subject mine.gemm [--src-root DIR] \\
        [--ptx k.ptx] [--ir ttgir=k.ttgir] [--dsl triton] [--dsl-version 3.8.0]
    kscope-capture pull triton.vadd_kernel [--patch N] [--out DIR]
    kscope-capture hooks

``run`` and ``push`` send to ``KSCOPE_URL`` or ``KSCOPE_SINK`` (``--sink DIR``
overrides both). With none of them, ``run`` sends nothing and writes each kernel as one
``.tar.gz`` into the current folder, for the page's Import cubin. ``push`` delivers before it returns and exits non-zero when
the bundle cannot be built or sent; ``run`` never changes the script's exit
status, except that it exits 2 without running the script when ``--load`` (or
``KSCOPE_LOAD``) names a directory it cannot use. ``pull`` fetches a verified
SASS edit of an imported kernel from ``KSCOPE_URL`` and writes it as a load
entry under ``--out`` (default ``./kscope_load``).
"""
from __future__ import annotations

import argparse
import atexit
import os
import runpy
import sys

from . import __version__

_DIALECT_BY_EXT = {"mlir": "mlir", "ttir": "mlir", "ttgir": "mlir", "source": "mlir",
                   "ll": "llvm", "llir": "llvm", "ptx": "ptx", "tileir": "tileir"}


def _sink(args):
    from .sinks import DirSink, sink_from_env
    if getattr(args, "sink", None):
        return DirSink(args.sink)
    return sink_from_env()


def cmd_run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="kscope_capture run",
                                 description="Run a Python script with capture on.")
    ap.add_argument("--sink", help="write bundles to this directory (overrides the env)")
    ap.add_argument("--load", metavar="DIR",
                    help="load the edited cubins in DIR in place of the ones the script builds "
                         "(overrides KSCOPE_LOAD)")
    ap.add_argument("-m", dest="module", help="run a module, as python -m does")
    ap.add_argument("script", nargs="?")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if not a.module and not a.script:
        ap.error("give a script, or -m module")
    import kscope_capture
    from .load import LoadError
    from .runtime import say
    from .sinks import SinkError, TarSink
    try:
        sink = _sink(a)
    except Exception as e:       # noqa: BLE001 - the script runs regardless
        say(f"capture is off: {e if isinstance(e, SinkError) else type(e).__name__}")
        sink = False
    if sink is None and not (a.load or os.environ.get("KSCOPE_LOAD")):
        sink = TarSink(os.getcwd())
        # registered before the runtime's own exit handler, so it runs after that one has written the last kernel
        atexit.register(_say_what_was_written, sink)
    try:
        if sink:
            rt = kscope_capture.enable(sink, load=a.load)
            if isinstance(sink, TarSink):
                # With KSCOPE_LAUNCH=off this run records no launch, so it never keeps a file that holds another run's.
                # The sink asks the runtime when it first needs to know, not now, because the script may set
                # KSCOPE_LAUNCH before its first launch.
                sink.runtime = rt
        elif sink is None:
            kscope_capture.enable(load=a.load)   # no sink: the edits load and nothing is captured
        elif a.load or os.environ.get("KSCOPE_LOAD"):
            kscope_capture.enable(load=a.load, capture=False)
    except LoadError as e:
        # the user asked for the edited kernels: running the built ones instead would mislead
        say(f"cannot load {a.load or os.environ.get('KSCOPE_LOAD')}: {e}")
        return 2
    if a.module:
        if not getattr(sys.flags, "safe_path", False) and sys.path[:1] not in ([""], [os.getcwd()]):
            sys.path.insert(0, os.getcwd())      # first, as python -m puts it; a .pyz puts itself there instead
        sys.argv = [a.module] + ([a.script] if a.script else []) + a.args
        runpy.run_module(a.module, run_name="__main__", alter_sys=True)
    else:
        path = os.path.abspath(a.script)
        sys.argv = [a.script] + a.args
        sys.path.insert(0, os.path.dirname(path))
        runpy.run_path(path, run_name="__main__")
    return 0


def _say_what_was_written(sink) -> None:
    from .runtime import say
    for line in sink.report() or [
            "nothing was written: the message above says why, or this program built no kernel that can be captured. Those "
            "are a Triton kernel when it is first launched or given to triton.compile, and a CuTe DSL kernel given to "
            "cute.compile, in this process and not in one it starts"]:
        say(line)


def cmd_push(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="kscope-capture push",
                                 description="Send one cubin to KernelScope.")
    ap.add_argument("cubin")
    ap.add_argument("--subject", required=True, help="e.g. mine.gemm")
    ap.add_argument("--source", action="append", default=[],
                    help="a Python/CUDA file the line table names; by default each "
                         "file the line table names is read from its own path")
    ap.add_argument("--src-root", action="append", default=[], metavar="DIR",
                    help="a folder the line table's relative paths may be relative to (repeat it "
                         "for a build whose relative paths start in more than one folder)")
    ap.add_argument("--ptx", help="the PTX (default: the cubin's embedded PTX)")
    ap.add_argument("--ir", action="append", default=[], metavar="STAGE=PATH",
                    help="an IR stage, in pipeline order (dialect from the extension)")
    ap.add_argument("--dsl", default="other", help="triton, cutedsl, cutile or other")
    ap.add_argument("--dsl-version", default="unknown")
    ap.add_argument("--sink", help="write the bundle to this directory")
    ap.add_argument("--out", help="write the bundle here (a dir or .tar.gz) and send nothing")
    a = ap.parse_args(argv)
    from . import assemble, bundle as B
    from .runtime import say
    from .sinks import SinkError, verdict_words
    with open(a.cubin, "rb") as fh:
        cubin = fh.read()
    named = B.line_table_files(cubin)
    overrides = {}
    for s in a.source:
        full = os.path.abspath(s)
        match, why = assemble.source_for(full, named)
        if why:
            say(f"--source {s}: {why}; ignored")
            continue
        with open(full, encoding="utf-8") as fh:
            overrides[match] = fh.read()
    ptx = None
    if a.ptx:
        with open(a.ptx, encoding="utf-8") as fh:
            ptx = fh.read()
    ir = []
    for spec in a.ir:
        stage, sep, path = spec.partition("=")
        if not sep:
            ap.error(f"--ir {spec!r}: expected STAGE=PATH")
        ext = path.rsplit(".", 1)[-1] if "." in path else ""
        with open(path, encoding="utf-8") as fh:
            ir.append((stage, _DIALECT_BY_EXT.get(ext, "text"), fh.read()))
    try:
        files, notes = assemble.build(cubin=cubin, dsl=a.dsl, version=a.dsl_version,
                                      subject=a.subject, ptx=ptx, ir=ir,
                                      source_overrides=overrides, source_roots=a.src_root,
                                      capture=f"kscope-capture push {__version__}")
    except B.BundleError as e:
        say(f"cannot build the bundle: [{e.code}] {e.message}")
        return 2
    for n in notes:
        say(f"placeholder: {n}")
    if a.out:
        B.write_bundle(a.out, files)
        say(f"wrote {a.out}")
        return 0
    try:
        sink = _sink(a)
    except SinkError as e:
        say(str(e))
        return 2
    if sink is None:
        say("no sink: set KSCOPE_URL (with KSCOPE_AUTH) or KSCOPE_SINK, or pass --sink/--out")
        return 2
    try:
        reply = sink.deliver(files)
    except SinkError as e:
        say(f"push to {sink.where} failed: {e}")
        return 1
    verdict = verdict_words(reply)
    say(f"sent {a.subject} to {sink.where}: "
        + str(reply.get("version_id") or reply.get("path") or "ok")
        + (f" ({verdict})" if verdict else ""))
    return 0


def _artifact_name(kernel: str) -> str:
    """The import's artifact name: ``imp__<subject>`` with every character outside
    ``[A-Za-z0-9_-]`` as ``_`` (a name given as such is kept)."""
    import re
    return kernel if kernel.startswith("imp__") else "imp__" + re.sub(r"[^A-Za-z0-9_-]", "_",
                                                                      kernel)


def _kernel_name(kernel: str) -> str:
    """The name ``pull`` asks the serve for: a subject (``<dsl>.<kernel>``, with a dot) as its
    import's ``imp__`` name, and any other name as it is, since a workspace may know an import by a
    name of its own (a starting kernel's, such as demo_triton_dsl)."""
    return _artifact_name(kernel) if "." in kernel or kernel.startswith("imp__") else kernel


def cmd_pull(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="kscope-capture pull",
        description="Fetch a verified SASS edit of an imported kernel from KernelScope "
                    "(KSCOPE_URL, KSCOPE_AUTH) and write it as a load entry.")
    ap.add_argument("kernel", help="the import's subject (triton.vadd_kernel) or its name in the "
                                   "workspace (imp__triton_vadd_kernel, demo_triton_dsl)")
    ap.add_argument("--patch", type=int, help="the patch id (default: the active patch)")
    ap.add_argument("--out", default="kscope_load",
                    help="the load directory the entry goes into (default ./kscope_load)")
    a = ap.parse_args(argv)
    import base64
    from . import load as L
    from .runtime import say
    from .sinks import SinkError, http_sink_from_env
    try:
        sink = http_sink_from_env()
    except SinkError as e:
        say(str(e))
        return 2
    if sink is None:
        say("pull needs KSCOPE_URL (with KSCOPE_AUTH): the KernelScope that holds the edit")
        return 2
    body = {"name": _kernel_name(a.kernel)}
    if a.patch is not None:
        body["patch_id"] = a.patch
    try:
        # a cubin of up to 64 MiB, as base64, inside the JSON reply
        reply = sink.call_op("load_export", body, what="export", max_reply=96 << 20)
    except SinkError as e:
        say(f"pull from {sink.where} failed: {e}")
        return 1
    entry, files = reply.get("entry"), reply.get("files")
    if not isinstance(entry, str) or not isinstance(files, dict):
        say(f"{sink.where} answered without an entry and its files")
        return 1
    # the entry is named for the import's subject, which the loader looks up, whatever the
    # workspace calls the kernel
    want = _artifact_name(str(reply.get("subject") or ""))
    if reply.get("name", body["name"]) != body["name"] or entry != want:
        say(f"{sink.where} answered with entry {entry[:80]!r} for {str(reply.get('name'))[:80]!r}, "
            f"not {want!r} for {body['name']!r}; nothing was written")
        return 1
    prefix = entry + "/"
    try:
        local = {rel[len(prefix):]: base64.b64decode(data, validate=True)
                 for rel, data in files.items() if rel.startswith(prefix)}
        path = L.write_entry(a.out, entry, local)
    except (L.LoadError, ValueError, TypeError) as e:
        say(f"the entry from {sink.where} was not written: {e}")
        return 1
    except OSError as e:
        say(f"cannot write under {a.out}: {e.strerror or type(e).__name__}")
        return 1
    say(f"wrote {path} ({reply.get('subject')}, patch p{reply.get('patch_id')}); run "
        f"python -m kscope_capture run --load {a.out} <your script>")
    return 0


def cmd_hooks(argv: list[str]) -> int:
    """Which DSLs are installed here, and whether their hook can be armed."""
    import importlib.util
    from . import HOOKS
    for dsl, (trigger, _) in HOOKS.items():
        try:
            ok = importlib.util.find_spec(trigger.split(".")[0]) is not None
        except (ImportError, ValueError):
            ok = False
        print(f"{dsl:8s} {'installed' if ok else 'not installed'} (hooks on import of {trigger})")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmds = {"run": cmd_run, "push": cmd_push, "pull": cmd_pull, "hooks": cmd_hooks}
    if not argv or argv[0] not in cmds:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    return cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
