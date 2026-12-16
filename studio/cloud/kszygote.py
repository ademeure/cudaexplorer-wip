"""Import KernelScope before restoring its state.
The serve starts after its stdin start line supplies restored data.
Snapshot restoration must not retain a live server or request state."""
import time

T_RUNNING = time.time()        # the interpreter is up (its own start can be slow on a cold container)

import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402

READY = "kg-zygote.ready"           # in /tmp, or --dir D
TIMELINE = "kg-zygote.timeline"

# Each phase is a function path from the serve package, wrapped where the serve's boot reads it
# (serve/startup.py), and a path that names nothing is skipped, so a test checks each one resolves.
_PHASES = (("startup.make_server", "make_server"),
           ("startup._prewarm_sassdump", "sassdump_prewarm"),
           ("pipe_ops.start_prewarm_pipes", "pipes_prewarm"))


def _phase_owner(serve_mod, path: str):
    """The object that holds a phase's function and the function's name in it, or None."""
    *parents, attr = path.split(".")
    owner = serve_mod
    for p in parents:
        owner = getattr(owner, p, None)
    return None if owner is None else (owner, attr)


def _timed(marks: dict, serve_mod, timeline: str) -> None:
    def wrap(owner, attr, phase):
        fn = getattr(owner, attr, None)
        if not callable(fn):
            return

        def timed(*a, **kw):
            try:
                return fn(*a, **kw)
            finally:
                marks.setdefault(phase, time.time())
        setattr(owner, attr, timed)

    for path, phase in _PHASES:
        found = _phase_owner(serve_mod, path)
        if found is not None:
            wrap(*found, phase)

    cls = getattr(serve_mod, "LiveServer", None)
    finish = getattr(cls, "finish_request", None)
    if callable(finish):
        def first(self, *a, **kw):
            if "first_request" not in marks:
                marks["first_request"] = time.time()
                _write(marks, timeline)
            return finish(self, *a, **kw)
        cls.finish_request = first


#: Without --warm (no memory snapshot, the installer's default) the serve warms its pipe catalogs
#: itself as it starts: about 3 s of pure Python on a thread that holds the GIL just as the first page
#: is asked for, so each of that page's small reads waits for the lock (on every cold gate from
#: release C to F the page answered 1.7-2.6 s after the studio's MCP). The studio's serve starts that
#: warm this many seconds later instead, once the first page is out; --pipes-defer S changes it.
PIPES_DEFER_S = 20.0


def _defer_pipes(pipe_ops, delay_s: float) -> None:
    start = pipe_ops.start_prewarm_pipes

    def deferred(archs=None):
        if archs is not None:
            # Only defer the speculative full warm. The user has opened this listing.
            return start(archs=archs)
        if os.environ.get("KERNELSCOPE_NO_PREWARM"):   # the serve's own call skips: say nothing
            return start()

        def later():
            time.sleep(delay_s)
            try:
                start()
            except Exception:                      # noqa: BLE001 — advisory, like the serve's own
                pass
        t = threading.Thread(target=later, daemon=True, name="pipe-prewarm-deferred")
        t.start()
        print(f"[zygote] the serve's pipe-catalog warm starts {delay_s:g} s after the serve", flush=True)
        return t
    pipe_ops.start_prewarm_pipes = deferred


def _warm_status() -> None:
    for mod, fn in (("lineinfo_split.serve.textedit", "textedit_caps"),
                    ("lineinfo_split.crossval_asm", "available")):
        try:
            getattr(__import__(mod, fromlist=[fn]), fn)()
        except Exception:                          # noqa: BLE001
            pass


def _warm_assets(state: str) -> None:
    """Use the same web root and private roots as the hosted serve.

    This process always starts in studio/kernelscope and later receives
    --data STATE/data and --workdir STATE/work. The UI still checks each
    file's signature before reusing the digest for a request.
    """
    from lineinfo_split.serve import page_identity
    private = tuple(os.path.realpath(os.path.join(state, name)) for name in ("data", "work", "people"))
    page_identity.webui_token(os.path.abspath("webui"), private)


def _warm_start(args: list[str], marks: dict) -> None:
    if "--webui-state" not in args:
        _warm_status()
        marks["status_warmed"] = time.time()
        return
    from concurrent.futures import ThreadPoolExecutor
    state = args[args.index("--webui-state") + 1]

    def assets():
        try:
            _warm_assets(state)
        except Exception:  # Optional. The first shell or status read will try again.
            return None
        return time.time()

    # The UI digest and the text editor probes read different parts of the
    # image. Finish both before a memory snapshot can capture this process.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="webui") as pool:
        warmed = pool.submit(assets)
        _warm_status()
        marks["status_warmed"] = time.time()
        if (at := warmed.result()) is not None:
            marks["webui_warmed"] = at


def _write(marks: dict, path: str) -> None:
    # imported here, like lineinfo_split, because a child that multiprocessing spawns runs this
    # file's top level again
    from rsi_core.io import atomic_write_json
    try:
        atomic_write_json(path, marks, fsync=False)   # a start's timings: never flushed
    except OSError:
        pass


def main() -> int:
    args = sys.argv[1:]
    where = args[args.index("--dir") + 1] if "--dir" in args else "/tmp"
    ready, timeline = os.path.join(where, READY), os.path.join(where, TIMELINE)
    try:   # read now: a bad value must not end the zygote after its start line
        pipes_defer = float(args[args.index("--pipes-defer") + 1]) if "--pipes-defer" in args else PIPES_DEFER_S
    except (IndexError, ValueError):
        pipes_defer = PIPES_DEFER_S
    marks = {"running": T_RUNNING, "started": time.time()}
    try:   # when app.py launched this process
        marks["launched"] = float(os.environ["KG_ZYGOTE_LAUNCHED"])
    except (KeyError, ValueError):
        pass
    from lineinfo_split import cli
    import lineinfo_split.serve as serve_mod
    serve_mod.load_server()   # the heavy part: the package import alone loads no server module
    marks["imported"] = time.time()
    _warm_start(args, marks)
    note = (f"imports {marks['imported'] - marks['started']:.2f}s, "
            f"status probes {marks['status_warmed'] - marks['imported']:.2f}s")
    if "--warm" in args:
        try:   # advisory, like the serve's own prewarm: a failure costs the first call time
            from lineinfo_split.serve import pipe_ops
            got = pipe_ops.prewarm_pipes()
            marks["warmed"] = time.time()
            note += (f", pipe catalogs {marks['warmed'] - marks['status_warmed']:.2f}s"
                     f" ({len(got.get('archs') or [])} arches)")
        except Exception as exc:                   # noqa: BLE001
            note += f", pipe catalogs failed: {type(exc).__name__}: {exc}"
    # the last start's timeline, and the temp file of a write of it that was killed
    from rsi_core.io import is_temp_name
    try:
        names = os.listdir(where)
    except OSError:
        names = []
    for name in names:
        if name == TIMELINE or (name.startswith(f".{TIMELINE}.") and is_temp_name(name)):
            try:
                os.unlink(os.path.join(where, name))
            except OSError:
                pass
    with open(ready, "w") as f:
        f.write(note)
    print(f"[zygote] ready: {note}", flush=True)

    line = sys.stdin.readline()
    if not line.strip():
        return 0
    marks["start_line"] = time.time()
    spec = json.loads(line)
    os.environ.clear()
    os.environ.update(spec["env"])
    os.chdir(spec["cwd"])
    sys.argv = ["lineinfo-split"] + list(spec["argv"])
    sys.stdin.close()
    if "--warm" not in args:        # with --warm the catalogs are warm already: the serve's call skips
        from lineinfo_split.serve import pipe_ops
        _defer_pipes(pipe_ops, pipes_defer)
    _timed(marks, serve_mod, timeline)
    return cli.main(list(spec["argv"]))


if __name__ == "__main__":
    sys.exit(main())
