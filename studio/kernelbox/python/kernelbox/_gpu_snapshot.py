"""CPU memory snapshots of KernelBox's Modal GPU containers.

A snapshot holds the slow CPU-side start (torch and kernelbox imports, NVRTC) and nothing of the
GPU, its driver or any input. Modal gives the snapshot phase no GPU, every input arrives after the
restore, and the CUDA driver is chosen after the restore (tools/cuda_compat_entrypoint.py), so each
restored container creates its CUDA context fresh on the host it landed on.
"""
from __future__ import annotations

import ctypes
import importlib
import importlib.util
import os
import subprocess
import sys
import time

SNAPSHOT_ENV = "KBOX_GPU_MEMORY_SNAPSHOT"
# where modal_shared._add_kernelbox_gpu_runtime stages the entrypoint that every GPU container starts through
COMPAT_SCRIPT = "/opt/kbox-cuda-compat.py"


def deploy_setting(environ=None) -> bool:
    """The deploy shell's KBOX_GPU_MEMORY_SNAPSHOT. Unset, empty or "0" is off and "1" is on.
    Anything else refuses."""
    env = os.environ if environ is None else environ
    raw = (env.get(SNAPSHOT_ENV) or "").strip()
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise RuntimeError(f"{SNAPSHOT_ENV}={raw!r}: set it to 1 (on) or 0 (off)")
    return True


def _compat(path: str = COMPAT_SCRIPT):
    """The staged entrypoint as a module, or None in an image without it."""
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("kbox_cuda_compat", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mapped_libcuda(strict: bool = False) -> str | None:
    """The real path of the libcuda this process has mapped, or None. ``strict`` raises when the
    map cannot be read, where a check must not take that as "none"."""
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split(maxsplit=5)
                if len(parts) == 6 and os.path.basename(parts[5].strip()).startswith("libcuda.so"):
                    return os.path.realpath(parts[5].strip())
    except OSError:
        if strict:
            raise
        return None
    return None


def _proc_start_epoch() -> float | None:
    try:
        with open("/proc/self/stat") as f:
            ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/stat") as f:
            btime = next(int(x.split()[1]) for x in f if x.startswith("btime "))
        return round(btime + ticks / os.sysconf("SC_CLK_TCK"), 3)
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def _children() -> list:
    """This process's child pids, from every process's parent in /proc (listing /proc failing
    raises). A process that exits during the scan is gone, so it is skipped."""
    me, kids = os.getpid(), []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if ppid == me:
            kids.append(int(name))
    return sorted(kids)


def before_snapshot(obj, warm=()) -> None:
    """The snapshot phase (``@modal.enter(snap=True)``), which an ordinary start runs too. It makes
    no CUDA call: Modal gives this phase no GPU, and torch would keep the device count it saw. In a
    container that Modal snapshots it imports ``warm`` and loads NVRTC, and refuses by name when
    the driver was already chosen, libcuda is loaded or a child process runs. A second call after
    a success is a no-op, so the first step after a restore may call it too: Modal does not keep
    the order of a class's enter methods of one phase, and an ordinary start has only that one."""
    if getattr(obj, "_boot", None) is not None:
        return
    t0, epoch = time.monotonic(), time.time()
    # Torch imports NumPy, which otherwise starts a BLAS pool for the host's
    # visible cores. These JSON workers run the submitted arithmetic on the
    # GPU. Avoid creating idle threads in every snapshot and ordinary start.
    # The separate Python harness class never calls this hook.
    from rsi_core import distribution
    from ._container_usage import in_modal_container
    if distribution.SOURCE_DISTRIBUTION and in_modal_container():
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    compat = _compat()
    boot = {"snapshot": "off", "proc_start_epoch": _proc_start_epoch(),
            "load_start_epoch": round(epoch, 3)}
    taking = os.environ.get("MODAL_ENABLE_SNAP_RESTORE") == "1"
    deferred = compat is not None and compat.deferred(os.environ)
    if taking:
        if compat is None:
            raise RuntimeError(f"memory snapshot refused: the image has no {COMPAT_SCRIPT}, so "
                               "nothing can choose the CUDA driver after the restore")
        if not deferred:
            raise RuntimeError("memory snapshot refused: the CUDA driver was chosen before the "
                               "snapshot (the entrypoint did not defer it), so a restore on "
                               "another host would keep this host's choice")
        import torch  # noqa: F401
        for name in warm:
            importlib.import_module(name)
        from kerneltools.cuda_toolchain import ensure_nvrtc
        ensure_nvrtc(strict=False)
        from cuda.bindings import nvrtc  # noqa: F401  (loads NVRTC, which needs no GPU)
        try:
            lib, kids = mapped_libcuda(strict=True), _children()
        except OSError as exc:
            raise RuntimeError(f"memory snapshot refused: /proc cannot be read ({exc}), so "
                               "neither libcuda nor a child process can be ruled out") from None
        if lib is not None:
            raise RuntimeError(f"memory snapshot refused: {lib} was loaded before the snapshot, "
                               "so a restore would keep it whatever the host's driver")
        if kids:
            # a child (a worker) could hold a CUDA context or GPU memory that this check
            # cannot see
            raise RuntimeError(f"memory snapshot refused: child processes {kids} run before it")
    boot["load_s"] = round(time.monotonic() - t0, 4)
    obj._snapshot_task = os.environ.get("MODAL_TASK_ID")
    obj._snapshot_taking, obj._driver_deferred = taking, deferred
    obj._boot = boot
    if taking:
        print(f"[kbox_gpu_snapshot] snapshot phase: no libcuda mapped and no child process, "
              f"{boot['load_s']} s", file=sys.stderr, flush=True)


_HOST_LIBCUDA = ("import ctypes, os; ctypes.CDLL('libcuda.so.1'); "
                 "print(next(os.path.realpath(p) for p in (l.split(maxsplit=5)[-1].strip() "
                 "for l in open('/proc/self/maps')) if os.path.basename(p).startswith('libcuda.so')))")


def _host_libcuda_dir(env) -> str | None:
    """Where a fresh process finds the host's libcuda. A restored process cannot see a driver
    directory that appeared after it started (the loader keeps the search state and the
    ld.so.cache it had before the snapshot), but a new process can."""
    try:
        p = subprocess.run([sys.executable, "-c", _HOST_LIBCUDA], env=env, capture_output=True,
                           text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lib = p.stdout.strip().splitlines()[-1] if p.returncode == 0 and p.stdout.strip() else ""
    return os.path.dirname(lib) or None


def redraw_randomness() -> None:
    """Every restore is a copy of the process that took the snapshot, so whatever that process
    held at random is the same in all of them until it is drawn again. Four restores of one
    snapshot gave the same ``ssl.RAND_bytes`` (measured 2026-11-12), while ``os.urandom``
    differed in each, because it asks the kernel. So OpenSSL's generator and Python's ``random``
    are reseeded from the kernel here, and the byte fingerprints' key is drawn again. What Modal's
    own runtime draws before this step runs is out of reach."""
    import random
    import ssl
    ssl.RAND_add(os.urandom(64), 64.0)
    random.seed(os.urandom(32))
    bench = sys.modules.get("kernelbox._run_bench")
    if bench is not None:
        bench.draw_fingerprint_key()


def after_restore(obj) -> None:
    """The first step after a restore (``@modal.enter(snap=False)``), before anything loads
    libcuda: in a container whose entrypoint deferred the driver, choose it for this host, load
    it without initialising CUDA, and refuse by name unless the loaded libcuda is the chosen one."""
    t0 = time.monotonic()
    boot = obj._boot
    boot["enter_epoch"] = round(time.time(), 3)
    redraw_randomness()
    if obj._snapshot_taking:
        restored = obj._snapshot_task != os.environ.get("MODAL_TASK_ID")
        boot["snapshot"] = "restored" if restored else "taken"
    if not obj._driver_deferred:
        return
    compat = _compat()
    # A restore may set the environment back to the image's. Child processes (the worker, NCU)
    # must search the deferred directory first, as this process does.
    rest = [d for d in (os.environ.get("LD_LIBRARY_PATH") or "").split(":")
            if d and d != compat.DEFERRED_DIR]
    os.environ["LD_LIBRARY_PATH"] = ":".join([compat.DEFERRED_DIR, *rest])
    versions = [v.strip() for v in compat.host_driver_versions() if v.strip()]
    if not versions:
        raise RuntimeError("CUDA driver refused after the restore: nvidia-smi gave no driver "
                           "version, so neither libcuda can be chosen")
    host_dir = None
    if not compat.uses_compat(versions):
        compat._clear(compat.DEFERRED_DIR)       # the fresh process must not find a stale link
        host_dir = _host_libcuda_dir(dict(os.environ))
        if host_dir is None:
            raise RuntimeError(f"CUDA driver refused after the restore: the host driver "
                               f"{','.join(sorted(set(versions)))} calls for the host libcuda, "
                               "but a fresh process could not load libcuda.so.1")
    linked = compat.link_driver(versions, host_dir=host_dir)
    try:
        ctypes.CDLL("libcuda.so.1")    # no cuInit: no context and no GPU memory yet
    except OSError as exc:
        raise RuntimeError(f"CUDA driver refused after the restore: libcuda.so.1 does not load "
                           f"({exc})") from None
    lib = mapped_libcuda(strict=True)
    want = os.path.realpath(compat.COMPAT_DIR if linked else host_dir) + os.sep
    if lib is None or not lib.startswith(want):
        raise RuntimeError(f"CUDA driver refused after the restore: the host driver "
                           f"{','.join(sorted(set(versions)))} calls for the libcuda in {want}, "
                           f"but this process loaded {lib}")
    boot["driver_s"] = round(time.monotonic() - t0, 4)
    boot["host_driver"] = ",".join(sorted(set(versions)))
    print(f"[kbox_gpu_snapshot] {boot['snapshot']}: host driver {boot['host_driver']}: "
          f"libcuda {lib} ({boot['driver_s']} s)", file=sys.stderr, flush=True)
