"""Pluggable GPU execution backends: "local" (the C worker daemon, default) or "modal"
(single-use Modal GPUs), chosen by the MCP server's --gpu-backend flag."""
from __future__ import annotations

import asyncio
from abc import ABC
import os
from dataclasses import dataclass, field



@dataclass
class BackendConfig:
    """Process-wide backend selection; mutate only through ``configure()``."""
    gpu: str = "local"       # "local" or "modal"
    modal_gpu_type: str = field(
        default_factory=lambda: (
            os.environ.get("KBOX_MCP_MODAL_GPU")
            or os.environ.get("KBOX_VALIDATE_GPU")
            or os.environ.get("KBOX_MODAL_GPU")
            or "H100"
        ))
    modal_timeout: int = 120    # seconds

    def __post_init__(self):
        # An old "H100!" default (KBOX_MCP_MODAL_GPU=H100!) is the catalog's "H100".
        from kerneltools.gpu_arch import normalize_gpu_label
        self.modal_gpu_type = normalize_gpu_label(self.modal_gpu_type)

_config = BackendConfig()

# The default untrusted posture stays local, needing no Modal client import.
_POSTURES = ("untrusted", "trusted")


def _refuse_unknown_posture(posture) -> None:
    if posture not in _POSTURES:
        raise ValueError(f"unknown posture {posture!r}; expected one of {_POSTURES}")

# Concurrent to_thread calls must not see a half-swapped config or build two instances.
import threading as _threading
_backend_init_lock = _threading.Lock()


def configure(gpu="local", **kwargs):
    """Set the process-wide backend config (``gpu``: "local" or "modal"; kwargs:
    ``modal_gpu_type``, ``modal_timeout``), once at startup. Swaps under the init lock and
    closes the previous singleton deterministically (tests that flip configs rely on it)."""
    global _config, _gpu
    with _backend_init_lock:
        prev_gpu = _gpu
        _config = BackendConfig(gpu=gpu, **kwargs)
        _gpu = None
    if prev_gpu is not None:
        close = getattr(prev_gpu, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


def get_config() -> BackendConfig:
    """Return the current process-wide BackendConfig (never None)."""
    return _config



class GPUBackend(ABC):
    """Runs cubin payloads on a GPU (run_cubin@1, ncu_profile@1)."""

    def run_cubin_batch(self, items: list,
                        gpu_type: str | None = None,
                        timeout: float | None = None, *,
                        posture: str = "untrusted") -> list:
        """Execute run_cubin@1 payloads (kernelbox.one_off_run). Not abstract, so a backend
        without it fails with a precise message. ``posture`` (GPU_POSTURE_REFACTOR §4), default
        "untrusted", is part of the base contract; backends without the axis ignore it."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support run_cubin_batch; "
            "use the local or modal GPU backend")

    def profile_cubin_batch(self, items: list,
                            gpu_type: str | None = None,
                            timeout: float | None = None, *,
                            posture: str = "untrusted") -> list:
        """NCU-profile ncu_profile@1 payloads (kernelbox.ncu_run); not abstract, as above.
        ``posture`` as for run_cubin_batch."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support profile_cubin_batch; "
            "use the local or modal GPU backend")

    def precompile_kernel_sources(self, sources: list,
                                  gpu_type: str | None = None,
                                  **kwargs) -> dict:
        raise NotImplementedError(
            f"{type(self).__name__} does not support CPU precompile")

    async def precompile_kernel_sources_async(
            self, sources: list, gpu_type: str | None = None,
            **kwargs) -> dict:
        return await asyncio.to_thread(
            self.precompile_kernel_sources, sources,
            gpu_type=gpu_type, **kwargs)


def _mark_local_container(results: list) -> list:
    """Annotate local evaluation results without claiming a Modal container."""
    for result in results:
        if isinstance(result, dict):
            security = result.get("security")
            if isinstance(security, dict):
                security["container"] = "local_worker_daemon"
    return results


def _decode_local_results(encoded: list) -> list:
    """Decode local evaluator results without claiming a Modal container."""
    import json
    return _mark_local_container([json.loads(r) for r in encoded])


def _local_payload_results(items, evaluate):
    """Encode items, run the local evaluator, decode its results."""
    import json
    return _decode_local_results(evaluate([json.dumps(it) for it in items]))


class LocalGPU(GPUBackend):
    """Run cubins on the local GPU via the C worker daemon."""

    def run_cubin_batch(self, items: list,
                        gpu_type: str | None = None,
                        timeout: float | None = None, *,
                        posture: str = "untrusted") -> list:
        """Execute run_cubin@1 payloads on the local GPU. A ``gpu_type`` cannot retarget local
        hardware: the run goes ahead and the result's ``gpu`` names the real device. ``posture``
        is validated only: each item gets its own local worker anyway."""
        _refuse_unknown_posture(posture)
        from . import _torch_warm, gpu_session, one_off_run as _oor
        from ._local_worker_pool import local_worker_reserve
        _torch_warm.step_aside()     # the start's torch warm-up loads no further module
        # Opt-in batch sessions share a worker, context and arena per state-equivalent group.
        grouped = gpu_session.local_batch_session_requested()
        if _oor._can_bypass_json():
            # Object-level local execution skips encode -> decode -> re-encode -> decode.
            with local_worker_reserve():
                results = _oor.evaluate_run_payloads(
                    items, clock_snapshot=False, batch_session=grouped)
            _mark_local_container(results)
        else:
            import json
            payloads = [json.dumps(it) for it in items]
            with local_worker_reserve():
                encoded = _oor.evaluate_run_payloads_json(
                    payloads, clock_snapshot=False, batch_session=grouped)
            results = _decode_local_results(encoded)
        _oor.attach_batch_clock_snapshot(results)
        return results

    # Prewarm the real run path once on a daemon thread (without nvcc: import, bind, refill).
    # Failures are logged, never raised; this runs outside the MCP concurrency gate.

    _PREWARM_SRC = (
        'extern "C" __global__ void kbox_prewarm(float* o, unsigned n) {\n'
        '    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n'
        '    if (i < n) o[i] = 1.f;\n'
        '}\n')

    def _prewarm_bind(self) -> str:
        """Import torch, bind the CUDA context on this thread, and name
        the device's plain ``sm_XY``."""
        import torch
        from . import vmm
        torch.cuda.init()
        vmm.ensure_context()
        maj, mnr = torch.cuda.get_device_capability(0)
        return f"sm_{maj}{mnr}"

    def _prewarm_seed_mix(self) -> str:
        """Load the device randbytes fill's kernel and run its self-check, so that no Run does
        either -> "on", or "off: <why>" (``_seed_device.prewarm_device_mix``)."""
        import torch
        from ._seed_device import prewarm_device_mix
        return prewarm_device_mix(torch)

    def _prewarm_cubin(self, arch: str):
        """The trivial kernel built for ``arch`` by an nvcc on PATH, CUDA_HOME
        or /usr/local/cuda, or None."""
        import shutil
        import subprocess
        import tempfile
        from rsi_core import toolkit

        def ambient():
            return shutil.which("nvcc") or next(
                (c for c in (os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"),
                             "/usr/local/cuda/bin/nvcc") if os.path.isfile(c)), None)
        try:
            nvcc = toolkit.resolve("nvcc", ambient)     # under an epoch the root's alone
        except ValueError:
            return None
        if nvcc is None:
            return None
        with tempfile.TemporaryDirectory(prefix="kbox_prewarm_") as d:
            src = os.path.join(d, "kbox_prewarm.cu")
            out = os.path.join(d, "kbox_prewarm.cubin")
            with open(src, "w") as f:
                f.write(self._PREWARM_SRC)
            # nvcc's own temp files go in this directory too
            r = subprocess.run([nvcc, "-cubin", f"-arch={arch}", "-o", out,
                                src], capture_output=True, text=True,
                               timeout=120, env=dict(os.environ, TMPDIR=d))
            if r.returncode != 0:
                return None
            with open(out, "rb") as f:
                return f.read()

    @staticmethod
    def _prewarm_payload(cubin: bytes) -> dict:
        import base64
        return {
            "cubins_b64": [base64.b64encode(cubin).decode()],
            "func_names": ["kbox_prewarm"], "n": 32, "inputs": [],
            "plan": {"steps": [{"kernel": 0, "grid": 1, "block": 32,
                                "params": [{"ptr": "output", "idx": 0},
                                           {"scalar": "uint32",
                                            "expr": "n"}]}]},
            "outputs": [{"spec": "float32;n=32"}],
        }

    def _prewarm_bind_quiet(self):
        """``_prewarm_bind``, or None when torch finds no NVIDIA driver. Its warning is hidden
        by ``kick_local_prewarm``'s filter: this thread never touches the process-wide warnings
        state (``catch_warnings`` here once swallowed the main thread's warnings for good)."""
        try:
            return self._prewarm_bind()
        except RuntimeError as exc:
            if _NO_DRIVER_TEXT not in str(exc):
                raise
            return None

    # the most the warm-up waits for the reserve's worker starts; past it, it does not start
    _RESERVE_WAIT_S = 30

    def prewarm(self, log=None) -> dict:
        """Pay the process's one-time GPU costs now -> ``bind_s``, ``seed_mix`` and
        ``seed_mix_s`` (the device randbytes fill's load and self-check), ``ran``,
        ``reserve_wait_s``, ``torch_warm`` (torch's modules a benchmarked Run loads, last, once
        the worker reserve has started, so that it competes with none of that, until a GPU call
        steps it aside: ``_torch_warm``; ``log`` gets its lines), ``total_s`` (``skipped``
        without a driver, ``error`` on failure). Never raises."""
        import time
        from . import _torch_warm
        from ._local_worker_pool import wait_reserve_ready
        t0 = time.monotonic()
        report: dict = {}
        try:
            arch = (self._prewarm_bind_quiet() if _cuda_driver_loadable()
                    else None)
            if arch is None:
                report["skipped"] = _PREWARM_NO_DRIVER
                report["total_s"] = round(time.monotonic() - t0, 3)
                return report
            report["bind_s"] = round(time.monotonic() - t0, 3)
            t1 = time.monotonic()
            report["seed_mix"] = self._prewarm_seed_mix()
            report["seed_mix_s"] = round(time.monotonic() - t1, 3)
            cubin = self._prewarm_cubin(arch)
            if cubin is None:
                from ._local_worker_pool import get_pool, local_worker_reserve
                with local_worker_reserve():
                    get_pool()
                report["ran"] = False
                report["reserve"] = "kicked (no nvcc for a prewarm run)"
            else:
                with _torch_warm.prewarm_run():     # this run leaves the warm-up below alone
                    res = self.run_cubin_batch([self._prewarm_payload(cubin)])[0]
                report["ran"] = bool(res.get("ok"))
                if not res.get("ok"):
                    report["error"] = str(res.get("error"))[:200]
            t = time.monotonic()
            ready = wait_reserve_ready(self._RESERVE_WAIT_S)
            report["reserve_wait_s"] = round(time.monotonic() - t, 3)
            if ready:
                report["torch_warm"] = _torch_warm.warm_run_modules(log=log)
            else:     # the server then behaves as main does: the Runs load what they need
                report["torch_warm"] = {"skipped": "the worker reserve was still starting after "
                                        f"{self._RESERVE_WAIT_S} s, so the warm-up did not start"}
        except Exception as exc:  # noqa: BLE001 - a prewarm never fails boot
            report["error"] = f"{type(exc).__name__}: {exc}"[:200]
        report["total_s"] = round(time.monotonic() - t0, 3)
        return report

    def profile_cubin_batch(self, items: list,
                            gpu_type: str | None = None,
                            timeout: float | None = None, *,
                            posture: str = "untrusted") -> list:
        """NCU-profile on the local GPU; fails closed without a local ncu
        or perf-counter permission. ``posture`` is validated only: each
        profile gets its own local worker anyway."""
        _refuse_unknown_posture(posture)
        from . import _torch_warm
        _torch_warm.step_aside()     # the start's torch warm-up loads no further module
        from .ncu_run import evaluate_ncu_payloads_json
        return _local_payload_results(items, evaluate_ncu_payloads_json)


class ModalGPU(GPUBackend):
    """Run cubins in Modal Functions; only the result dict comes back."""

    def run_cubin_batch(self, items: list,
                        gpu_type: str | None = None,
                        timeout: float | None = None, *,
                        posture: str = "untrusted") -> list:
        """Execute run_cubin@1 payloads on a Modal GPU of the requested type. "untrusted"
        (default) takes the frozen route to the single-use ``OneOffGpuEvaluator``; "trusted"
        goes through ``_gpu_client.run_batch_on_modal_gpu`` to warm ``TrustedGpu``.
        Authorization is the MCP boundary's job (``resolve_posture``)."""
        _refuse_unknown_posture(posture)
        from .modal_sandbox import run_cubin_batch_on_modal_gpu
        if posture == "trusted":
            # Late import: the default route does not depend on the posture API.
            from ._gpu_client import run_batch_on_modal_gpu
            return run_batch_on_modal_gpu(
                items,
                posture="trusted",
                gpu_type=gpu_type or _config.modal_gpu_type,
                timeout=(timeout if timeout is not None
                         else _config.modal_timeout))
        return run_cubin_batch_on_modal_gpu(
            items,
            gpu_type=gpu_type or _config.modal_gpu_type,
            timeout=timeout if timeout is not None else _config.modal_timeout)

    def profile_cubin_batch(self, items: list,
                            gpu_type: str | None = None,
                            timeout: float | None = None, *,
                            posture: str = "untrusted") -> list:
        """NCU-profile on a Modal GPU; perf counters are a capability of the deployed workspace.
        "untrusted" (default) takes the frozen route to the single-use ``OneOffGpuEvaluator``;
        "trusted" goes through ``_gpu_client.trusted_profile_batch_on_modal_gpu`` to the warm
        ``TrustedGpu``. Authorization is the MCP boundary's job (``resolve_posture``)."""
        _refuse_unknown_posture(posture)
        # NCU replay multiplies kernel wall time: never below 180 s.
        timeout = timeout if timeout is not None else max(float(_config.modal_timeout), 180.0)
        if posture == "trusted":
            from ._gpu_client import trusted_profile_batch_on_modal_gpu
            return trusted_profile_batch_on_modal_gpu(
                items,
                gpu_type=gpu_type or _config.modal_gpu_type,
                timeout=timeout)
        from .modal_sandbox import profile_cubin_batch_on_modal_gpu
        return profile_cubin_batch_on_modal_gpu(
            items,
            gpu_type=gpu_type or _config.modal_gpu_type,
            timeout=timeout)

    def run_harness_batch(self, items: list,
                          gpu_type: str | None = None,
                          timeout: float | None = None,
                          ext_cache=None) -> list:
        """Evaluate run_harness@1 payloads (posted harness Python) in a single-use hardened
        Modal container. Deliberately absent from GPUBackend and LocalGPU: posted Python never
        runs on a local host, and this absence backs the MCP tool's refusal. ``ext_cache`` is
        the build cache's dispatch session, when it is on."""
        from .modal_sandbox import run_harness_batch_on_modal_gpu
        extra = {} if ext_cache is None else {"ext_cache": ext_cache}
        return run_harness_batch_on_modal_gpu(
            items,
            gpu_type=gpu_type or _config.modal_gpu_type,
            timeout=timeout if timeout is not None else _config.modal_timeout,
            **extra)

    async def run_cubin_batch_async(self, items: list,
                                    gpu_type: str | None = None,
                                    timeout: float | None = None, *,
                                    posture: str = "untrusted") -> list:
        # The async and sync routes share posture policy.
        _refuse_unknown_posture(posture)
        if posture == "trusted":
            from ._gpu_client import run_batch_on_modal_gpu_async
            return await run_batch_on_modal_gpu_async(
                items,
                posture="trusted",
                gpu_type=gpu_type or _config.modal_gpu_type,
                timeout=(timeout if timeout is not None
                         else _config.modal_timeout))
        from .modal_sandbox import run_cubin_batch_on_modal_gpu_async
        return await run_cubin_batch_on_modal_gpu_async(
            items,
            gpu_type=gpu_type or _config.modal_gpu_type,
            timeout=timeout if timeout is not None else _config.modal_timeout)

    def precompile_kernel_sources(self, sources, gpu_type=None, **kwargs):
        from .modal_sandbox import precompile_on_modal_cpu
        return precompile_on_modal_cpu(
            sources,
            gpu_type=gpu_type or _config.modal_gpu_type,
            **kwargs,
        )



_gpu: GPUBackend | None = None


def get_gpu() -> GPUBackend:
    """The cached GPU backend, built on first call under double-checked locking (two to_thread
    callers once built two). Raises ValueError for an unknown ``config.gpu``."""
    global _gpu
    if _gpu is not None:
        return _gpu
    with _backend_init_lock:
        if _gpu is None:
            if _config.gpu == "local":
                _gpu = LocalGPU()
            elif _config.gpu == "modal":
                _gpu = ModalGPU()
            else:
                raise ValueError(
                    f"Unknown GPU backend: {_config.gpu!r}. "
                    "Valid: 'local', 'modal'.")
        return _gpu


# The one line a driverless host gets instead of torch's text.
_PREWARM_NO_DRIVER = "no NVIDIA driver on this host"
_NO_DRIVER_TEXT = "no NVIDIA driver"
# torch's "CUDA initialization: Found no NVIDIA driver on your system. ..."
_NO_DRIVER_WARNING_RE = r".*Found no NVIDIA driver on your system"


def _cuda_driver_loadable() -> bool:
    """False when the CUDA driver library cannot load on this Linux host, so the prewarm skips
    without importing torch; True elsewhere."""
    import sys
    if not sys.platform.startswith("linux"):
        return True
    import ctypes
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    return True


def kick_local_prewarm(log=None):
    """Start ``LocalGPU.prewarm`` on a daemon thread -> the thread, or None when the backend
    is not local, ``KBOX_LOCAL_PREWARM`` is off, or there is no driver (one "prewarm
    skipped" line). Called once from the CLI after ``configure``; the Modal control-plane
    server never imports torch."""
    from kerneltools import knobs
    if _config.gpu != "local" or not knobs.env_bool("KBOX_LOCAL_PREWARM", True):
        return None
    gpu = get_gpu()
    if not isinstance(gpu, LocalGPU):
        return None
    if not _cuda_driver_loadable():
        if log is not None:
            log.info("prewarm skipped: %s", _PREWARM_NO_DRIVER)
        return None
    # Fold only torch's no-driver warning into the skip line.
    import warnings
    warnings.filterwarnings("ignore", message=_NO_DRIVER_WARNING_RE)

    def _run():
        report = gpu.prewarm(log)
        if log is not None and report.get("skipped"):
            log.info("prewarm skipped: %s", report["skipped"])
        elif log is not None:
            emit = log.warning if report.get("error") else log.info
            emit("local GPU prewarm: %s", report)

    t = _threading.Thread(target=_run, name="kbox-local-prewarm", daemon=True)
    t.start()
    return t
