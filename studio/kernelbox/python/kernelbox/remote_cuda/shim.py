"""The local half: a CUDA tool's command line run on Modal; ``bin/<tool>`` execs this module.
Arguments naming files are sent (with headers beside sources and under ``-I``); the cwd and
directories of not-yet-existing paths are watched, and only changed files inside them come
back. ``--version`` answers are cached. Unreachable Modal exits 125, which nvdisasm callers
read as "the tool did not run"."""
from __future__ import annotations

import json
import os
import re
import select
import stat
import sys
import time

from . import APP_NAME, FUNCTION_NAME, PROTOCOL, READONLY_FUNCTION_NAME, TOOLS
from ._remote import is_readonly

_T_IMPORT = time.monotonic()

# nvdisasm's memory grows with the cubin and read-only calls share a container.
READONLY_MAX_BYTES = 16 << 20

HEADER_EXTS = (".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl", ".inc", ".ipp",
               ".tcc", ".def", ".cu", ".c", ".cc", ".cpp", ".cxx")
SOURCE_EXTS = (".cu", ".cuh", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".ptx")
PATH_FLAGS = ("-I", "-isystem", "-include", "-L", "-o", "-odir",
              "--include-path", "--system-include", "--pre-include",
              "--output-file", "--output-directory", "--library-path")
INCLUDE_FLAGS = ("-I", "-isystem", "--include-path", "--system-include")
MAX_STAGE_BYTES = 256 << 20
MAX_HEADER_FILES = 4000
EXIT_TRANSPORT = 125
VERSION_ARGVS = (["--version"], ["-V"])
PASS_ENV = ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")


def cuda_home() -> str:
    env = os.environ.get("KG_REMOTE_CUDA_HOME")
    if not env:
        raise SystemExit("remote-cuda: KG_REMOTE_CUDA_HOME is unset (the installed "
                         "bin/<tool> scripts set it; see python -m kernelbox.remote_cuda)")
    return os.path.abspath(env)


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _path_candidates(argv):
    """(value, is_include_dir) for every argument that could be a path."""
    out = []
    prev = None
    for a in argv:
        if prev is not None:
            out.append((a, prev in INCLUDE_FLAGS))
            prev = None
            continue
        if a in PATH_FLAGS:
            prev = a
            continue
        if not a.startswith("-"):
            out.append((a, False))
            continue
        if "=" in a:
            flag, val = a.split("=", 1)
            out.append((val, flag in INCLUDE_FLAGS))
            continue
        for f in ("-I", "-L", "-o"):
            if a.startswith(f) and len(a) > len(f):
                out.append((a[len(f):], f == "-I"))
                break
    return out


class BudgetExceeded(SystemExit):
    """More headers than one request carries: refuse rather than compile against the remote's."""


_QUOTED = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*"([^"\n]+)"', re.M)


def _quoted_includes(src: str, exclude: str, limit: int = MAX_HEADER_FILES) -> list:
    """Files reached through ``#include "..."``, transitively; -I directories go whole."""
    seen, todo = {}, [src]
    while todo:
        cur = todo.pop()
        try:
            with open(cur, "rb") as f:
                text = f.read()
        except OSError:
            continue
        for m in _QUOTED.finditer(text):
            name = m.group(1).decode("utf-8", "surrogateescape")
            p = os.path.normpath(os.path.join(os.path.dirname(cur), name))
            if p in seen or _under(p, exclude) or not os.path.isfile(p):
                continue
            seen[p] = None
            if len(seen) > limit:
                raise BudgetExceeded(f"remote-cuda: {src} includes more than {limit} files")
            todo.append(p)
    return list(seen)


def _headers_under(top: str, budget: list, exclude: str, recursive: bool = True):
    """Header-like files under ``top`` within ``budget`` = [files, bytes]."""
    walker = os.walk(top) if recursive else [(top, [], sorted(os.listdir(top)))]
    for root, dirs, names in walker:
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for n in names:
            if not n.endswith(HEADER_EXTS):
                continue
            p = os.path.join(root, n)
            if _under(p, exclude):
                continue
            try:
                st = os.stat(p)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            if budget[0] <= 0 or budget[1] < st.st_size:
                raise BudgetExceeded(
                    f"remote-cuda: more than {MAX_HEADER_FILES} header files or "
                    f"{MAX_STAGE_BYTES >> 20} MiB under {top} (at {p}); refusing a "
                    "partial upload. Move the sources to a smaller directory or pass "
                    "narrower -I paths")
            budget[0] -= 1
            budget[1] -= st.st_size
            yield p


def build_request(tool: str, argv, *, cwd: str, home: str,
                  stdin: bytes | None = None, env=None) -> tuple[dict, list[str]]:
    """One call's request and its watched directories."""
    if tool not in TOOLS:
        raise SystemExit(f"remote-cuda: {tool!r} is not a remote tool ({', '.join(TOOLS)})")
    env = os.environ if env is None else env
    stage: dict[str, None] = {}
    watch: dict[str, None] = {cwd: None}
    budget = [MAX_HEADER_FILES, MAX_STAGE_BYTES]
    scanned: set = set()
    for val, is_inc in _path_candidates(argv):
        if not val or val == "-":
            continue
        p = os.path.normpath(os.path.join(cwd, val))
        if _under(p, home):
            continue
        if os.path.isfile(p):
            stage[p] = None
            # A file rewritten in place returns only from a watched directory.
            watch[os.path.dirname(p)] = None
            top = os.path.dirname(p)
            if p.endswith(SOURCE_EXTS):
                for h in _quoted_includes(p, home):
                    stage[h] = None
                if top not in scanned:       # same-dir headers a macro names
                    scanned.add(top)
                    for h in _headers_under(top, budget, home, recursive=False):
                        stage[h] = None
        elif os.path.isdir(p):
            watch[p] = None
            if is_inc and p not in scanned:
                scanned.add(p)
                for h in _headers_under(p, budget, home):
                    stage[h] = None
        elif os.path.isdir(os.path.dirname(p)):
            watch[os.path.dirname(p)] = None
    # Headers under -I may reach outside it.
    for p in list(stage):
        if p.endswith(HEADER_EXTS):
            for h in _quoted_includes(p, home):
                stage[h] = None
    files, total = [], 0
    for p in stage:
        with open(p, "rb") as f:
            data = f.read()
        total += len(data)
        if total > MAX_STAGE_BYTES:
            raise SystemExit(f"remote-cuda: inputs exceed {MAX_STAGE_BYTES >> 20} MiB at {p}")
        files.append([p, data, os.stat(p).st_mode & 0o777])
    req = {
        "protocol": PROTOCOL, "tool": tool, "argv": list(argv), "cwd": cwd,
        "files": files, "watch": list(watch), "cuda_home_alias": home,
        "env": {k: env[k] for k in PASS_ENV if env.get(k)},
        "stdin": stdin,
        "timeout_s": float(env.get("KG_REMOTE_CUDA_TIMEOUT_S", "900")),
        "expect_sha256": env.get("KG_REMOTE_CUDA_EXPECT_SHA256") or None,
    }
    if is_readonly(tool, argv) and total <= READONLY_MAX_BYTES:
        # Writes nothing: shares a warm container (big inputs keep their own).
        req["readonly"] = True
        req["watch"] = []
        return req, []
    return req, list(watch)


def apply_reply(reply: dict, watch) -> list[str]:
    """Write the reply's files inside ``watch`` -> their paths. Containment is checked on
    resolved paths and a symlink target is replaced, never written through."""
    if reply.get("protocol") != PROTOCOL:
        raise RuntimeError(f"reply protocol {reply.get('protocol')!r}, expected {PROTOCOL}")
    roots = [os.path.realpath(w) for w in watch]
    written = []
    for path, data, mode in reply.get("files") or []:
        path = os.path.normpath(path)
        parent = os.path.dirname(path)
        inside = any(_under(path, w) for w in watch)
        if inside:
            # Deepest existing ancestor first, so a refusal creates no directories.
            probe = parent
            while not os.path.exists(probe) and os.path.dirname(probe) != probe:
                probe = os.path.dirname(probe)
            real = os.path.realpath(probe)
            # Inside a root, or above one not yet created.
            inside = any(_under(real, r) or _under(r, real) for r in roots)
        if inside:
            os.makedirs(parent, exist_ok=True)
            inside = any(_under(os.path.realpath(parent), r) for r in roots)
        if not inside:
            print(f"remote-cuda: ignored an output outside the watched directories: {path}",
                  file=sys.stderr)
            continue
        target = os.path.join(os.path.realpath(parent), os.path.basename(path))
        tmp = f"{target}.remote-cuda.{os.getpid()}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, mode & 0o777)
        os.replace(tmp, target)
        written.append(path)
    for p in reply.get("truncated") or []:
        print(f"remote-cuda: output too large to return: {p}", file=sys.stderr)
    return written


def _read_stdin() -> bytes | None:
    """Piped stdin bytes, or None when reading could block."""
    try:
        st = os.fstat(0)
    except OSError:
        return None
    if stat.S_ISREG(st.st_mode):
        return sys.stdin.buffer.read()
    if not stat.S_ISFIFO(st.st_mode) and not stat.S_ISSOCK(st.st_mode):
        return None
    ready, _, _ = select.select([0], [], [], 0.05)
    return sys.stdin.buffer.read() if ready else None


def _version_cache(home: str, tool: str) -> str:
    """Keyed by the remote tool's sha256, so a changed toolkit never replays an old banner."""
    sha = (os.environ.get("KG_REMOTE_CUDA_EXPECT_SHA256") or "unpinned")[:16]
    return os.path.join(home, ".remote-cuda", f"{tool}.{sha}.version.json")


def _cpu_only_refusal() -> str | None:
    """A cpu-only server (KG_CPU_ONLY, rsi_core.serve_mode's switch) calls neither KernelBox nor
    Modal, and these tools run on Modal. Any value but unset, empty or 0 refuses, as a typo
    must never open a connection. Read here, not through rsi_core, which this shim does not
    import."""
    raw = (os.environ.get("KG_CPU_ONLY") or "").strip()
    if raw in ("", "0"):
        return None
    return (f"KG_CPU_ONLY={raw!r}: this server is cpu-only and calls no Modal app; "
            "install the CUDA toolkit on this machine to compile here")


def call_remote(req: dict, home: str) -> dict:
    """Through the relay when one runs, else directly. A lost reply
    raises rather than run twice."""
    off = _cpu_only_refusal()
    if off is not None:
        raise RuntimeError(off)
    from . import _daemon
    if os.environ.get("KG_REMOTE_CUDA_RELAY", "1") != "0":
        try:
            return _daemon.call(home, req, req["timeout_s"] + 120)
        except _daemon.RelayUnavailable:
            try:
                _daemon.spawn(home)
            except OSError:
                pass
    import modal
    return _daemon.invoke(req, modal.Function.from_name(APP_NAME, FUNCTION_NAME),
                          modal.Function.from_name(APP_NAME, READONLY_FUNCTION_NAME))


def _trace_line(tool: str, argv, cwd: str, fields: dict) -> None:
    """A JSON trace line per call to ``$KG_REMOTE_CUDA_TRACE_FILE``
    (0600: argv may carry -D values)."""
    path = os.environ.get("KG_REMOTE_CUDA_TRACE_FILE")
    if not path or not os.path.isabs(path):
        return
    rec = {"t": round(time.time(), 3), "pid": os.getpid(), "ppid": os.getppid(),
           "tool": tool, "argv": [a if len(a) < 120 else a[:117] + "..." for a in argv][:24],
           "cwd": cwd, "since_start_s": round(time.monotonic() - _T_IMPORT, 3), **fields}
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)          # an older trace may predate the 0600
        except OSError:
            pass
        with os.fdopen(fd, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def run(tool: str, argv, *, home: str | None = None, cwd: str | None = None) -> int:
    off = _cpu_only_refusal()
    if off is not None:
        print(f"remote-cuda: {tool} runs on Modal, and {off}", file=sys.stderr)
        return EXIT_TRANSPORT
    home = home or cuda_home()
    cwd = cwd or os.getcwd()
    cache = _version_cache(home, tool) if list(argv) in VERSION_ARGVS else None
    if cache and os.path.exists(cache):
        with open(cache) as f:
            reply = json.load(f)
        _trace_line(tool, argv, cwd, {"cached": True})
        sys.stdout.write(reply["stdout"])
        sys.stderr.write(reply["stderr"])
        return reply["rc"]
    # Only "-" or a bare cu++filt reads stdin; touching fd 0 would take the caller's input.
    wants_stdin = "-" in argv or (tool == "cu++filt" and not any(
        not a.startswith("-") for a in argv))
    try:
        req, watch = build_request(tool, argv, cwd=cwd, home=home,
                                   stdin=_read_stdin() if wants_stdin else None)
    except SystemExit as exc:          # BudgetExceeded and the stage cap
        if isinstance(exc.code, int):
            raise
        print(exc, file=sys.stderr)
        _trace_line(tool, argv, cwd, {"rc": EXIT_TRANSPORT, "failed": "budget"})
        return EXIT_TRANSPORT
    t0 = time.monotonic()
    try:
        reply = call_remote(req, home)
    except Exception as exc:  # the transport, not the tool
        print(f"remote-cuda: {tool} could not run on Modal ({APP_NAME}): "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)
        _trace_line(tool, argv, cwd, {"rc": EXIT_TRANSPORT, "failed": "transport",
                                      "readonly": bool(req.get("readonly")),
                                      "call_s": round(time.monotonic() - t0, 3)})
        return EXIT_TRANSPORT
    try:
        apply_reply(reply, watch)
    except (OSError, RuntimeError) as exc:
        print(f"remote-cuda: could not write {tool}'s outputs: {exc}", file=sys.stderr)
        _trace_line(tool, argv, cwd, {"rc": EXIT_TRANSPORT, "failed": "outputs",
                                      "readonly": bool(req.get("readonly")),
                                      "call_s": round(time.monotonic() - t0, 3)})
        return EXIT_TRANSPORT
    sys.stdout.buffer.write(reply["stdout"])
    sys.stdout.flush()
    sys.stderr.buffer.write(reply["stderr"])
    sys.stderr.flush()
    _trace_line(tool, argv, cwd, {
        "rc": reply["rc"], "readonly": bool(req.get("readonly")), "remote_s": reply["elapsed_s"],
        "call_s": round(time.monotonic() - t0, 3),
        "sent": len(req["files"]), "sent_bytes": sum(len(d) for _, d, _ in req["files"]),
        "back": len(reply["files"]), "back_bytes": sum(len(d) for _, d, _ in reply["files"])
                 + len(reply["stdout"]) + len(reply["stderr"])})
    if os.environ.get("KG_REMOTE_CUDA_TRACE"):
        print(f"remote-cuda: {tool} rc={reply['rc']} remote={reply['elapsed_s']}s "
              f"total={time.monotonic() - t0:.2f}s sent={len(req['files'])} "
              f"back={len(reply['files'])}", file=sys.stderr)
    if reply.get("truncated"):
        # Partial outputs are never a success, or a stale file reads as fresh.
        return EXIT_TRANSPORT
    if cache and reply["rc"] == 0:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        tmp = f"{cache}.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump({"rc": 0, "stdout": reply["stdout"].decode(),
                       "stderr": reply["stderr"].decode()}, f)
        os.replace(tmp, cache)
    return reply["rc"]


def main(args=None) -> int:
    args = list(sys.argv[1:] if args is None else args)
    if not args:
        print(f"usage: python -m kernelbox.remote_cuda.shim <{'|'.join(TOOLS)}> [args...]",
              file=sys.stderr)
        return 2
    try:
        rc = run(args[0], args[1:])
    except SystemExit as exc:
        if isinstance(exc.code, int):
            raise
        print(exc.code, file=sys.stderr)
        return EXIT_TRANSPORT
    except Exception as exc:          # the shim's own failure, never the tool's
        print(f"remote-cuda: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_TRANSPORT
    if rc < 0:
        return _die_like(-rc)
    return rc


# Linux signal numbers by name: macOS numbers differ.
_LINUX_SIGNALS = {1: "SIGHUP", 2: "SIGINT", 3: "SIGQUIT", 4: "SIGILL",
                  5: "SIGTRAP", 6: "SIGABRT", 7: "SIGBUS", 8: "SIGFPE",
                  9: "SIGKILL", 10: "SIGUSR1", 11: "SIGSEGV", 12: "SIGUSR2",
                  13: "SIGPIPE", 14: "SIGALRM", 15: "SIGTERM", 24: "SIGXCPU",
                  25: "SIGXFSZ", 31: "SIGSYS"}


def _die_like(linux_sig: int) -> int:
    """Die of the remote tool's signal so callers see it; else exit 125."""
    import signal
    try:
        sig = getattr(signal, _LINUX_SIGNALS[linux_sig])
        if sig != signal.SIGKILL:
            signal.signal(sig, signal.SIG_DFL)
        sys.stdout.flush()
        sys.stderr.flush()
        os.kill(os.getpid(), sig)
    except (KeyError, AttributeError, OSError, ValueError):
        pass
    print(f"remote-cuda: the remote tool died of signal {linux_sig}", file=sys.stderr)
    return EXIT_TRANSPORT


if __name__ == "__main__":
    sys.exit(main())
