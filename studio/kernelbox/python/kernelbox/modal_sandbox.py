"""Modal GPU execution and CPU NVRTC workers. OneOff and TrustedGpu take structured
JSON and cubins, never posted Python; only the single-use, network-blocked HarnessGpuEvaluator
runs posted code. The MCP boundary authorizes warm postures; the torch-free router is mcp.modal.
NCU profiles of a caller the boundary trusts run on the warm TrustedGpu, which cleans up after
each batch and retires a container it cannot show clean (kernelbox._warm_profile_guard); every
other profile runs on the single-use OneOffGpuEvaluator."""
from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from pathlib import Path

import modal

from . import _gpu_cuda_gdb, _gpu_diet, _gpu_full_diet, _harness_ext_check, _modal_prebuilt, _torch_stubs
from . import _gpu_cancel, _gpu_snapshot, _gpu_warm, _warm_profile_guard
from . import _modal_committer, _modal_gpu_warm, _modal_nvrtc
from .gpu_app_state import GPU_APP_NAME
from ._gpu_verification import mark_call
from . import returns_store as _returns_store
from .result_spill import HARNESS_SPILL_ROOT as _HARNESS_SPILL_ROOT

sys.modules.setdefault("kernelbox.modal_sandbox", sys.modules[__name__])
from .modal_shared import (
    _add_nsight_compute,
    APP_NAME,
    CPU_MAX_CONTAINERS,
    DEFAULT_REGION,
    GPU_FULL_LABEL,
    GPU_REGION,
    GPU_MAX_CONTAINERS,
    TASK_STORE_MOUNT as _TASK_STORE_MOUNT,
    TASK_STORE_VOLUME as _TASK_STORE_VOLUME,
    SLIM_BASE_REGISTRY,
    package,
    package_has_harness,
    switch_value,
    sweep_schedule_on,
    CUDA_BASE,
    finish_cuda_base,
    _add_cuda_toolkit_slim,
    _link_nvrtc_from_wheel,
    _add_kernelbox_gpu_runtime,
    _add_kernelbox_python,
    _add_sass_assembler,
    _pin_cuda_python_nvrtc,
    app,
    gpu_app,
    env_bool as _env_bool_mod,
    env_int as _env_int_mod,
    env_int_lenient as _env_int_lenient,
)
from kerneltools.gpu_arch import modal_gpu_request as _modal_gpu_request, normalize_gpu_label


# Decorator knobs are frozen at import; set them before deploying.
import os as _os
import re as _re



# The default GPU's label (an old "H100!" reads as "H100"); the decorators ask Modal for it in
# Modal's spelling (_modal_gpu_request: "H100" is the strict "H100!").
DEFAULT_GPU = normalize_gpu_label(
    _os.environ.get("KBOX_MODAL_GPU")
    or _os.environ.get("KBOX_VALIDATE_GPU")
    or _os.environ.get("KBOX_MCP_MODAL_GPU")
    or "B200"  # KBOX_MODAL_GPU overrides
)
# 0 would time every call out at once; cap at 24 h.
DEFAULT_GPU_TIMEOUT = _env_int_mod(
    "KBOX_MODAL_GPU_TIMEOUT", 300, min_val=1, max_val=24 * 3600)
# A trusted pool's idle window by default: one client's back-to-back requests find the container
# still up. 5 s (10 s before; the replay of live's GPU ops
# kept 44% of them warm at 5 s against 45% at 10 s, because live's gaps are mostly under 1.5 s or
# over 40 s; never 30 s by default). Longer is asked for: gpu_warm set or keep_warm_s.
TRUSTED_GPU_SCALEDOWN = _env_int_mod(
    "KBOX_TRUSTED_GPU_IDLE_S", 5, min_val=2, max_val=1200)
# CPU memory snapshots of TrustedGpu and OneOffGpuEvaluator (KBOX_GPU_MEMORY_SNAPSHOT=1; off for
# a bare deploy, on for a new installation through studio/cloud/bootstrap.py; kernelbox._gpu_snapshot).
# The GPU image carries the setting (GPU_ENV_KNOBS), because Modal refuses snap=True without it and
# a container re-import must mark the same phases.
GPU_MEMORY_SNAPSHOT = _gpu_snapshot.deploy_setting()
# What a snapshot imports ahead: the modules the run and profile paths of both classes load on
# their first call.
_SNAPSHOT_WARM = ("kernelbox.one_off_run", "kernelbox.ncu_run", "kernelbox.result_spill",
                  "kernelbox.vmm", "kernelbox._worker_pool", "kernelbox._worker_spawn",
                  "kernelbox.nvrtc")



CPU_WORKER_SCALEDOWN = _env_int_mod(
    "KBOX_CPU_COMPILER_SCALEDOWN_S", 5, min_val=2, max_val=1200)

# Cubins shared across containers, keyed by the request and by the image that compiles them
# (_cubin_cache.compiler_identity).
from ._cubin_cache import CubinCache as _CubinCache  # noqa: E402
_cubin_cache = _CubinCache()

_CUBIN_TTL_DAYS = _env_int_mod(
    "KBOX_CUBIN_TTL_DAYS", 7, min_val=1, max_val=365)



# Each image is _modal_prebuilt.image(label, build): built, or pulled by digest.
_CUDA_PULL_BLOCKERS = _modal_prebuilt.set_knobs("KBOX_SASS_ASSEMBLER_DIR")


def _sweep_schedule():
    """The sweep's daily schedule or None, decided once at import so the decorator and the
    deploy log agree; a container re-import never deploys and uses the default."""
    return modal.Period(days=1) if SWEEP_SCHEDULE_ON else None


SWEEP_SCHEDULE_ON = True if not modal.is_local() else sweep_schedule_on()


def _sweep_image():
    """The MCP router's image (modal and kernelbox only), from ``kernelbox.mcp.modal_image``,
    which registers no function."""
    if not modal.is_local():
        return None
    from .mcp.modal_image import mcp_image
    return mcp_image

_GPU_SLIM = switch_value("KBOX_GPU_BASE") == "slim"


def _gpu_base():
    if _GPU_SLIM:
        return (modal.Image.from_registry(SLIM_BASE_REGISTRY)
                .apt_install("build-essential"))
    return (modal.Image.from_registry(CUDA_BASE, add_python="3.12")
            .apt_install("gcc", "make"))


def _install_torch(image):
    from rsi_core import distribution

    # This pin and index match the reference numerics. Stream the large wheels
    # into personal images without retaining a second copy in the package cache.
    torch = "torch==2.12.1+cu132"
    index = "https://download.pytorch.org/whl/cu132"
    if distribution.SOURCE_DISTRIBUTION:
        return image.uv_pip_install(torch, index_url=index, uv_version="0.13.5",
                                    extra_options="--no-cache")
    return image.pip_install(torch, index_url=index)


_GPU_DEPS_IMAGE = (
    _install_torch(_gpu_base())
    .pip_install(
        "numpy",
        "h5py",
        "cuda-python",
        # In-process NVML for clock/power samples; absent, they report unavailable.
        "nvidia-ml-py==13.610.43",
        # The worker checks recipes' blake3 digests (scripts/venv_requirements.txt's pin).
        "blake3==1.0.10",
    )
)

for _name in ("KBOX_GPU_TORCH_STUBS", "KBOX_GPU_TORCH_STUBS_KEEP_TRITON"):
    if switch_value(_name) not in ("0", "1"):  # "false" would mean on
        raise RuntimeError(f"{_name}={switch_value(_name)!r}: set it to 0 or 1")
_GPU_DEPS_STUBBED = (
    _torch_stubs.add_torch_stubs(
        _GPU_DEPS_IMAGE,
        keep_triton=switch_value("KBOX_GPU_TORCH_STUBS_KEEP_TRITON") != "0")
    if switch_value("KBOX_GPU_TORCH_STUBS") != "0" else None)

# After cuda-python (cuda.bindings ignores CUDA_HOME); toolkit last
# keeps bumps off the torch layer.
def _gpu_toolchain(deps):
    if not _GPU_SLIM:
        return _pin_cuda_python_nvrtc(finish_cuda_base(deps))
    if package() == "fast":
        image = _link_nvrtc_from_wheel(_pin_cuda_python_nvrtc(
            _add_cuda_toolkit_slim(deps, gpu=True, trim=True)))
    else:
        image = _pin_cuda_python_nvrtc(_add_cuda_toolkit_slim(deps, gpu=True))
    # cuda-gdb for the coredump summary, before the overlay so the .deb layer stays cached.
    return _add_nsight_compute(image.run_commands(*_gpu_cuda_gdb.image_commands()))


_GPU_DEPS_IMAGE = _gpu_toolchain(_GPU_DEPS_IMAGE)

def _gpu_image_env() -> dict:
    """Only allowlisted non-secret runtime knobs: containers do not inherit the deploy shell."""
    env = {}
    for name in _modal_prebuilt.GPU_ENV_KNOBS:
        value = _os.environ.get(name)
        if value is not None:
            env[name] = value
    return env


_GPU_IMAGE_ENV = _gpu_image_env()


def _finish_gpu_image(deps, *, stubbed=False, label="gpu"):
    from rsi_core import distribution

    harness = package_has_harness() and not stubbed
    if harness:
        deps = deps.pip_install(_harness_ext_check.NINJA)
    # Personal installs use the toolkit as shipped. Check it before copying
    # Python and SASS so normal updates can reuse the CUDA extension build.
    early_check = harness and distribution.SOURCE_DISTRIBUTION and not package()
    image = _add_kernelbox_gpu_runtime(deps, label, early_check=early_check)
    if package() == "fast" and label == "gpu":
        # Pip goes with the fast diet, so this is the last install.
        image = image.run_commands(*_gpu_diet.image_commands())
    if package() == "full":
        # Under full the stubs are off, so _GPU_IMAGE_FULL is GPU_IMAGE.
        image = image.run_commands(*_gpu_full_diet.image_commands())
    if harness and not early_check:
        image = image.run_commands(_harness_ext_check.CHECK)
    if stubbed:
        image = image.run_commands(_torch_stubs.FINAL_CHECK)
    return image


def _with_gpu_env(label, image):
    # .env({}) still adds a layer; pulled images get one too (frozen decorators).
    return _modal_prebuilt.attach_env(label, image, _GPU_IMAGE_ENV, functions=False)


# KBOX_GPU_TORCH_STUBS is a BASE_SWITCHES entry, so records say which image they hold.
GPU_IMAGE = _with_gpu_env("gpu", _modal_prebuilt.image(
    "gpu",
    lambda: (_finish_gpu_image(_GPU_DEPS_IMAGE) if _GPU_DEPS_STUBBED is None
             else _finish_gpu_image(_gpu_toolchain(_GPU_DEPS_STUBBED), stubbed=True)),
    blockers=_CUDA_PULL_BLOCKERS))
# run_harness's image: the same object with stubs off. Fast has no harness.
_GPU_IMAGE_FULL = (None if not package_has_harness()
                   else GPU_IMAGE if _GPU_DEPS_STUBBED is None
                   else _with_gpu_env(GPU_FULL_LABEL, _modal_prebuilt.image(
                       GPU_FULL_LABEL, lambda: _finish_gpu_image(_GPU_DEPS_IMAGE, label=GPU_FULL_LABEL),
                       blockers=_CUDA_PULL_BLOCKERS)))



def _cpu_nvrtc_base():
    """Devel or slim with the same pinned NVRTC; CPU workers need no GPU."""
    if switch_value("KBOX_CPU_NVRTC_BASE") == "slim":
        return _pin_cuda_python_nvrtc(
            _add_cuda_toolkit_slim(modal.Image.from_registry(SLIM_BASE_REGISTRY))
            .pip_install("cuda-python", "numpy"))
    return _pin_cuda_python_nvrtc(
        finish_cuda_base(modal.Image.from_registry(CUDA_BASE, add_python="3.12"))
        .pip_install("cuda-python", "numpy"))


def _build_cpu_nvrtc_image():
    return _add_kernelbox_python(
        _add_sass_assembler(_cpu_nvrtc_base(), "cpu-nvrtc"),
        repo_overlay=False, assembler_label="cpu-nvrtc",
    )


_CPU_NVRTC_IMAGE = _modal_prebuilt.image("cpu-nvrtc", _build_cpu_nvrtc_image, blockers=_CUDA_PULL_BLOCKERS)
_CPU_NVRTC_ENABLE_SNAPSHOT = _env_bool_mod("KBOX_MODAL_CPU_NVRTC_SNAPSHOT")

# Re-exported task-store reload helpers from _modal_committer.
_FILE_MARK_RE = _modal_committer._FILE_MARK_RE
_STAGING_TEXT_RE = _modal_committer._STAGING_TEXT_RE
_IMMUTABLE_BLOB_RE = _modal_committer._IMMUTABLE_BLOB_RE
_HIDING_ESCAPE_RE = _modal_committer._HIDING_ESCAPE_RE
_hides_by_escape = _modal_committer._hides_by_escape
_may_read_files = _modal_committer._may_read_files
_reload_refs = _modal_committer._reload_refs
_maybe_reload_task_store = _modal_committer._maybe_reload_task_store


def _container_up(self, enter_t0: float) -> None:
    """What mark_call reads, set as a GPU container's enter step ends: the container's id, the
    step's seconds (``enter_s``, from ``enter_t0``), when the container became ready, and the
    counters of its real calls (in all and per method) and of its boot inputs."""
    self._container_id = (
        _os.environ.get("MODAL_TASK_ID")
        or _os.environ.get("HOSTNAME")
        or hex(id(self))
    )
    self._container_enter_s = round(time.monotonic() - enter_t0, 4)
    self._container_ready_t0 = time.monotonic()
    self._container_ready_epoch = round(time.time(), 4)
    self._container_call_lock = threading.Lock()
    self._container_call_count = 0
    self._container_boot_calls = 0


def _one_off_enter(self) -> None:
    """OneOffGpuEvaluator's start after the driver step: torch's import (unless a snapshot holds
    it) and CUDA's initialisation, which the call's session, or a profile's arch check, would
    otherwise pay inside the call. It makes no context and starts no worker, because the call's
    own session does both and nothing in this class may outlive its one call. A failure is only
    recorded (``boot.cuda_init``), never raised, so the call meets it again and fails per item,
    as it did before this step existed."""
    enter_t0 = time.monotonic()
    try:
        import torch
        torch.cuda.init()
    except Exception as exc:  # noqa: BLE001 — the call reports it per item
        self._boot["cuda_init"] = f"failed: {type(exc).__name__}"
    _container_up(self, enter_t0)


def _single_use_call(self, kind: str, evaluate) -> list:
    """One call of a single-use class: ``evaluate()`` gives the results and the task-store
    reload's stamps (or None). The first result alone carries the function epochs, the reload
    and mark_call's block, because a hardened container returns at most its call's inline
    budget (kernelbox.result_spill; SPILL_BUDGET_BYTES for a spawned call) and a copy per item
    would push a batch onto the volume
    sooner. The block leaves out the host's driver version, a host detail that the timeline does
    not need and this class's less trusted callers should not see. The caller spills after
    this, so a spilled result keeps the stamps."""
    t0 = time.time()
    container = mark_call(self, kind)
    container["boot"].pop("host_driver", None)
    results, reload = evaluate()
    return (_stamp_fn_epochs(results[:1], t0, time.time(), container=container, reload=reload)
            + results[1:])


@gpu_app.cls(image=GPU_IMAGE, gpu=_modal_gpu_request(DEFAULT_GPU),
         timeout=DEFAULT_GPU_TIMEOUT,
         serialized=True,
         region=GPU_REGION,
         max_containers=GPU_MAX_CONTAINERS,
         restrict_modal_access=True,
         single_use_containers=True,
         block_network=True,
         retries=0,
         volumes={_TASK_STORE_MOUNT: _TASK_STORE_VOLUME},
         scaledown_window=2,
         enable_memory_snapshot=GPU_MEMORY_SNAPSHOT)
class OneOffGpuEvaluator:
    """Single-use, hardened GPU evaluator for run_cubin@1 and
    ncu_profile@1: JSON and cubins only."""

    # Hardened workers cannot use blob uploads: large results spill through the Volume.

    if GPU_MEMORY_SNAPSHOT:
        # Modal runs this, and takes the snapshot, before the container asks for its first
        # input, so no posted cubin or data can be in the snapshot, and the phase reads nothing
        # from the task-store mount. Each restore is a new container, which takes one input.
        @modal.enter(snap=True)
        def _load(self):
            _gpu_snapshot.before_snapshot(self, warm=_SNAPSHOT_WARM)

    @modal.enter(snap=False)
    def _enter(self):
        # an ordinary start runs the phase here; after a snapshot it has run, and this is a no-op
        _gpu_snapshot.before_snapshot(self, warm=_SNAPSHOT_WARM)
        _gpu_snapshot.after_restore(self)
        _one_off_enter(self)

    # start_by and spawned_at: _gpu_cancel.refusal, the first line of every GPU method.
    # reply_budget: the inline bytes the router's call allows its reply, sent with a SYNC call
    # (kernelbox.result_spill, _gpu_client._start_call); a spawned call has none.
    @modal.method()
    def run_batch(self, payloads_json: list, start_by=None, spawned_at=None,
                  reply_budget=None) -> list:
        refused = _gpu_cancel.refusal(payloads_json, start_by, spawned_at, read_mark=False)
        if refused is not None:
            return refused
        from kernelbox.result_spill import spill_results
        from kernelbox.returns_store import scope

        def evaluate():
            from kernelbox.one_off_run import evaluate_run_payloads_json
            reload = _maybe_reload_task_store(payloads_json)
            return evaluate_run_payloads_json(payloads_json), reload
        with scope():   # the spill never evicts the batch's own head returns
            return spill_results(_single_use_call(self, "run_batch", evaluate),
                                 budget=reply_budget)

    @modal.method()
    def profile_batch(self, payloads_json: list, start_by=None, spawned_at=None,
                      reply_budget=None) -> list:
        """ncu_profile@1 payloads; an NCU-capable workspace grants counters without sudo."""
        refused = _gpu_cancel.refusal(payloads_json, start_by, spawned_at, read_mark=False)
        if refused is not None:
            return refused
        from kernelbox.result_spill import spill_results

        def evaluate():
            from kernelbox.ncu_run import evaluate_ncu_payloads_json
            return evaluate_ncu_payloads_json(payloads_json), None
        return spill_results(_single_use_call(self, "profile_batch", evaluate),
                             budget=reply_budget)


if package_has_harness():
    @gpu_app.cls(image=_GPU_IMAGE_FULL, gpu=_modal_gpu_request(DEFAULT_GPU),
             timeout=DEFAULT_GPU_TIMEOUT,
             serialized=True,
             region=GPU_REGION,
             max_containers=GPU_MAX_CONTAINERS,
             restrict_modal_access=True,
             single_use_containers=True,
             block_network=True,
             retries=0,
             scaledown_window=2)
    class HarnessGpuEvaluator:
        """The one GPU class running posted Python (``run_harness@1``), single-use,
        network-blocked and access-restricted; separate so the postures never blur."""

        # A fresh ephemeral Volume, never the task store; the router confines and verifies refs.

        @modal.method()
        def run_batch(self, payloads_json: list, spill_volume=None, start_by=None,
                      spawned_at=None, reply_budget=None) -> list:
            refused = _gpu_cancel.refusal(payloads_json, start_by, spawned_at, read_mark=False)
            if refused is not None:
                return refused
            # Modal unpickles returns in the router, where __reduce__ could run code: posted code
            # runs in a child, results are rebuilt from bytes, exceptions become strings.
            from kernelbox.harness_eval import (
                _dead_results, run_harness_batch_isolated)
            from kernelbox.result_spill import commit_spill, spill_results
            n = len(payloads_json) if isinstance(payloads_json, list) else 1
            try:
                # Child deadlines stay under the container's.
                budget = max(5.0, DEFAULT_GPU_TIMEOUT - min(15.0,
                                                            DEFAULT_GPU_TIMEOUT * 0.1))
                # The extension cache is the router's; workers get explicit artifacts only.
                results = run_harness_batch_isolated(
                    payloads_json, timeout_s=budget,
                    ext_cache_root=_HARNESS_SPILL_ROOT)
                out = spill_results(results, root=_HARNESS_SPILL_ROOT, budget=reply_budget)
                from kernelbox.harness_ext_cache import asked_for, wrote_entries
                if spill_volume is not None and asked_for(payloads_json) \
                        and wrote_entries(_HARNESS_SPILL_ROOT):
                    try:
                        spill_volume.commit()
                    except Exception:                    # noqa: BLE001 — the router
                        pass
                return commit_spill(out, spill_volume)
            except BaseException as exc:                 # noqa: BLE001
                return _dead_results(
                    n, f"the harness container failed to return a result "
                       f"({type(exc).__name__})")


# TrustedGpu (GPU_POSTURE_REFACTOR.md §4/§5): stamped here, authorized by the server.

_TRUSTED_CONTAINER_LABEL = "warm_trusted_modal_gpu"
_VOLUME_FILE_WORDS = _modal_committer._VOLUME_FILE_WORDS
_HEAD_FULL_FILE_RE = _modal_committer._HEAD_FULL_FILE_RE
# The SDK's commit retries with no deadline of its own, and a finished run must not wait on it.
# A trusted call waits for a commit, the ones behind it before it runs and its own after, at most
# this long, and gives up at once on a commit that has been in flight this long, so a slow commit
# costs a later call nothing. Real commits took 0.33 to 0.73 s, median about 0.47 s
# (RTX-PRO-6000 on dev env kg-runspeed5).
_COMMIT_WAIT_S = 10.0
# How long a spill waits for a commit in flight before it writes, whatever that commit's age,
# since no commit may reload the mount under the spill's files (_spill_reply); past this the
# reply is one retryable spill_unavailable failure. Longer than _COMMIT_WAIT_S, because the
# finished batch is lost then, and shorter than _STOP_BEHIND_WEDGED_COMMIT_S.
_SPILL_HOLD_WAIT_S = 30.0
# How many commits a spilled reply asks for in all when they fail (_commit_spill).
_SPILL_COMMIT_TRIES = 3
# How long the container's exit waits for the commits behind it (Modal commits at exit too).
_EXIT_COMMIT_WAIT_S = 3.0
# A commit in flight this long is wedged, and this container should go. The SDK's VolumeCommit
# cannot be cancelled (Retry(max_retries=90), no attempt timeout) and holds the volume lock, so
# every item that reads a staged file is refused here until it ends. A client's retries are
# inputs, which keep the idle stop from ever firing, so the first call that finds a commit this
# old asks Modal, once and gracefully, to stop the container. Inputs then go to a fresh one with
# a fresh mount, though one handed over just after the request still runs here and is refused.
_STOP_BEHIND_WEDGED_COMMIT_S = 60.0
_COMMITTER = None
_FILE_FREE_FILLS = _modal_committer._FILE_FREE_FILLS

_stamp_results = _modal_committer._stamp_results
_stamp_fn_epochs = _modal_committer._stamp_fn_epochs
_stamp_trusted_provenance = _modal_committer._stamp_trusted_provenance
_Committer = _modal_committer._Committer
_committer = _modal_committer._committer
_wait_for_commits_behind = _modal_committer._wait_for_commits_behind
_wait_for_compare_compile = _modal_committer._wait_for_compare_compile
_stop_behind_wedged_commit = _modal_committer._stop_behind_wedged_commit
_stop_beside_stuck_compile = _modal_committer._stop_beside_stuck_compile
_ask_this_containers_stop = _modal_committer._ask_this_containers_stop
_drain_commits_at_exit = _modal_committer._drain_commits_at_exit
_names_file = _modal_committer._names_file
_count_named_files = _modal_committer._count_named_files
_commit_kind = _modal_committer._commit_kind
_commit_named_volume_files = _modal_committer._commit_named_volume_files
_spill_reply = _modal_committer._spill_reply
_commit_spill = _modal_committer._commit_spill
_staged_path_ok = _modal_committer._staged_path_ok
_staged_file_refs = _modal_committer._staged_file_refs
_stale_refusal = _modal_committer._stale_refusal
_reload_problem = _modal_committer._reload_problem
_item_refusal = _modal_committer._item_refusal
_evaluate_unless_stale = _modal_committer._evaluate_unless_stale
_trusted_batch = _modal_committer._trusted_batch


def _trusted_run_batch_impl(payloads_json: list, container: dict | None = None) -> list:
    """run_cubin@1 in the warm class, grouped (``batch_session``). The method spills the reply
    (TrustedGpu.run_batch)."""
    from kernelbox._run_buffers import _MAX_RUN_BATCH_ITEMS
    from kernelbox.one_off_run import evaluate_run_payloads_json
    return _trusted_batch(lambda p: evaluate_run_payloads_json(p, batch_session=True),
                          payloads_json, container, kind="run_cubin_result@1",
                          max_items=_MAX_RUN_BATCH_ITEMS)


def _trusted_profile_batch_impl(payloads_json: list, container: dict | None = None) -> list:
    from kernelbox.ncu_run import _MAX_NCU_BATCH_ITEMS, evaluate_ncu_payloads_json
    return _trusted_batch(evaluate_ncu_payloads_json, payloads_json, container,
                          kind="ncu_profile_result@1", max_items=_MAX_NCU_BATCH_ITEMS)


def _nvml_gpu_count(torch) -> int:
    """NVML's count of the GPUs this process may use, as torch reads it before CUDA starts (it
    honours CUDA_VISIBLE_DEVICES) -> -1 when NVML fails, the devices are MIG ones, or this torch
    has no such count. It takes 12 to 55 ms (L4 and B300) before this process's CUDA
    start, so a container that then starts its pool after that start pays it on top, with
    nothing to overlap. That cost is accepted rather than count on a thread beside
    torch.cuda.init()."""
    count = getattr(torch.cuda, "_device_count_nvml", None)
    if count is None:
        return -1
    try:
        return int(count())
    except Exception:  # noqa: BLE001 - as NVML failing
        return -1


def _warm_gpu_enter(self) -> None:
    """TrustedGpu's container start, paid once per container. It runs after the driver step
    (_gpu_snapshot.after_restore), never in the snapshot phase, which refuses a child process.

    In a one-GPU container, the usual one, the worker pool starts first, so the reserve worker's
    own start (its process, CUDA context, L2 helper and the 384 MiB of arenas this process maps
    for it) runs beside this process's CUDA start below rather than after it, and the first
    input, which checks that worker out, waits less for it. The pool's spawn needs only the
    environment the driver step left (its env is frozen here) and the GPU count, which NVML gives
    before CUDA starts. Every other container (several GPUs, MIG ones, NVML failing, or a torch
    without that count) starts its pool after CUDA's start, on CUDA's count, as it did before.
    With no GPU, torch.cuda.init() raises before any pool starts, and with
    KBOX_TRUSTED_WORKER_RESERVE=0 no pool starts at all."""
    enter_t0 = time.monotonic()
    import torch
    self._torch = torch
    # Workers stay single-use; the pool moves spawn time, not isolation.
    reserve = _env_int_lenient("KBOX_TRUSTED_WORKER_RESERVE", "1")
    reserve = max(0, min(4, reserve))
    self._worker_pool = None
    early = reserve > 0 and _nvml_gpu_count(torch) == 1
    try:
        if early:
            _start_worker_pool(self, reserve, 1)
        # the first call's clock sample would otherwise pay NVML's start (about 0.2 s on H100)
        from ._run_gpu import warm_clock_sample
        warm_clock_sample()
        torch.cuda.init()
        if early:
            # Once CUDA has started, torch counts what the CUDA runtime sees. Two or more here,
            # after NVML's one, should not happen; the early pool's workers would then be made for
            # the wrong devices, and replacing the pool would leave its worker still starting
            # beside the first input, so the start fails: the except below closes the pool, Modal
            # stops a task whose enter raises, and a worker still starting dies with this process
            # (the daemon's --parent-pid). None here has already failed torch.cuda.init().
            cuda_count = torch.cuda.device_count()
            if cuda_count != 1:
                raise RuntimeError(
                    f"the warm start counted 1 GPU through NVML before CUDA started and "
                    f"{cuda_count} once it had, so its worker pool was made for the wrong "
                    "devices; this container does not start")
        from . import vmm
        vmm.ensure_context()  # binds this thread; a cached torch.empty(1) does not
        if reserve > 0 and not early:
            _start_worker_pool(self, reserve, torch.cuda.device_count())
    except BaseException:
        # the pool may already be the default, and a worker still starting would join it after
        # this failure and be handed out; a pool whose own start failed (one of its reserve
        # threads could not start) has its first worker on the way, and goes the same way
        _stop_worker_pool(self)
        raise
    # the whole-buffer compare's kernels, where torch has no SASS built for exactly this GPU (L4,
    # B300): warmed between calls, from the first call's end on, off the path to the first input
    from ._run_returns import arm_compare_kernels
    arm_compare_kernels(torch)
    _container_up(self, enter_t0)


def _start_worker_pool(self, reserve: int, gpu_count: int) -> None:
    """Make the container's pool of ``reserve`` single-use workers on ``gpu_count`` devices, start
    its first spawn and install it as the default pool."""
    from kernelbox._worker_pool import KernelWorkerPool, set_default_worker_pool
    from kernelbox._worker_spawn import _worker_spawn_env
    input_mib = _env_int_lenient("KBOX_GPU_WORKER_INPUT_ARENA_MIB", "256")
    output_mib = _env_int_lenient("KBOX_GPU_WORKER_OUTPUT_ARENA_MIB", "128")
    side_in_mib = _env_int_lenient("KBOX_GPU_WORKER_SIDE_INPUT_ARENA_MIB", "64")
    side_out_mib = _env_int_lenient("KBOX_GPU_WORKER_SIDE_OUTPUT_ARENA_MIB", "64")
    # Start 2-arena only so cold start and unplaced runs pay zero side cost; side pre-warming
    # activates lazily after a placed checkout on two-die GPUs.
    prealloc_arenas = {
        "input_arena_size": max(1, input_mib) * 1024 * 1024,
        "output_arena_size": max(1, output_mib) * 1024 * 1024,
    }
    side_prealloc_sizes = None
    if side_in_mib > 0 or side_out_mib > 0:
        side_in = max(0, side_in_mib) * 1024 * 1024
        side_out = max(0, side_out_mib) * 1024 * 1024
        side_prealloc_sizes = (side_in, side_out, side_in, side_out)
    self._worker_pool = KernelWorkerPool(
        reserve=reserve,
        prealloc_arenas=prealloc_arenas,
        prealloc_limit=reserve,
        spawn_env=_worker_spawn_env(),
        # a "GPU:N" container serves only N-GPU batches (_gpu_client._requested_device_count),
        # so its reserve workers come ready on all N devices
        gpu_count=gpu_count,
        **({"side_prealloc_sizes": side_prealloc_sizes} if side_prealloc_sizes is not None else {}))
    self._worker_pool.start(wait=False)
    set_default_worker_pool(self._worker_pool)


def _stop_worker_pool(self) -> None:
    """Uninstall the container's pool and close it: its ready workers are discarded, and so is
    each one still starting, once it lands."""
    from kernelbox._worker_pool import set_default_worker_pool
    set_default_worker_pool(None)
    pool, self._worker_pool = getattr(self, "_worker_pool", None), None
    if pool is not None:
        pool.close()


def _warm_gpu_exit(self) -> None:
    try:
        _stop_worker_pool(self)
    finally:
        from kernelbox._worker_spawn import drain_arena_pool
        drain_arena_pool()


@gpu_app.cls(image=GPU_IMAGE, gpu=_modal_gpu_request(DEFAULT_GPU),
         timeout=DEFAULT_GPU_TIMEOUT,
         serialized=True,
         region=GPU_REGION,
         max_containers=GPU_MAX_CONTAINERS,
         block_network=True,
         retries=0,
         volumes={_TASK_STORE_MOUNT: _TASK_STORE_VOLUME},
         scaledown_window=TRUSTED_GPU_SCALEDOWN,
         enable_memory_snapshot=GPU_MEMORY_SNAPSHOT)
class TrustedGpu:
    """Warm JSON-only evaluator, never posted Python; keep-warm is explicit and bounded. One
    container runs several callers' cubins in turn, so it reaches no network. It keeps Modal's API,
    which its pool's Dicts, its volume reloads and commits and its stop request use, but its
    network block stops the blob upload of a large return, so a reply past its call's inline
    budget (``reply_budget``, kernelbox.result_spill) spills to the task store
    (docs/HARNESS_SECURITY.md, "The warm trusted class")."""

    if GPU_MEMORY_SNAPSHOT:
        @modal.enter(snap=True)
        def _load(self):
            _gpu_snapshot.before_snapshot(self, warm=_SNAPSHOT_WARM)

    @modal.enter(snap=False)
    def _enter(self):
        # an ordinary start runs the phase here; after a snapshot it has run, and this is a no-op
        _gpu_snapshot.before_snapshot(self, warm=_SNAPSHOT_WARM)
        _gpu_snapshot.after_restore(self)
        _warm_gpu_enter(self)
        self._boot["libcuda"] = _gpu_snapshot.mapped_libcuda()
        # Modal kept these containers up about 37 s past a 2 s or 5 s window and
        # billed it all, so each one also stops itself once no input has run for its pool's window
        # (kernelbox._gpu_idle_stop). Its state lives on this instance, one per container.
        self._idle_stop = _trusted_idle_stop()
        # A trusted caller's NCU profiles run here too, and the next input may be another
        # caller's: each profile batch is cleaned up after and checked, and a container the check
        # cannot show clean takes no other input (kernelbox._warm_profile_guard).
        self._profile_guard = _warm_profile_guard.container_guard()
        self._retirement = _warm_profile_guard.Retirement(stop=_stop_this_container)

    @modal.exit()
    def _exit(self):
        exit_t0, exit_epoch = time.monotonic(), time.time()
        idle_stop = getattr(self, "_idle_stop", None)
        if idle_stop is not None:
            idle_stop.close()
        try:
            _warm_gpu_exit(self)
            if idle_stop is not None:
                # when the exit came, so the time a graceful stop takes shows in the log
                print(idle_stop.exit_line(exit_epoch, time.monotonic() - exit_t0),
                      file=sys.stderr, flush=True)
        finally:
            # A commit left behind by the last call gets a few seconds here, even when the pool
            # close raised, and after the exit line so its pool-close time is the pool's alone;
            # Modal commits the volume at exit as well, so the exit never waits longer. A behind
            # commit runs after its reply, outside the idle stop's input(), so it never holds
            # the container up: the stop comes at least the idle window after the reply (2 s or
            # more, for a 0.4 s commit), and a commit still running then is what this wait and
            # Modal's exit commit are for. A function, never the committer itself: the deploy
            # pickles this method and the globals it names.
            _drain_commits_at_exit()

    # The refusal's reads run inside the input, so the idle stop sees the call it serves, and
    # learns whether the call was refused, which a stop of the pool asks (kernelbox._gpu_idle_stop).
    # A reply past the inline cap spills to the task store, committed before it leaves unless the
    # commit keeps failing or outlasts its wait (_spill_reply), because block_network stops this
    # container's upload of a large return to Modal's blob storage. A refusal of the whole call
    # before it runs is not spilled, as the single-use class's is not: its items never pass 6 KiB
    # together, however many there are (_gpu_cancel.one_per_item), and the router reads a retired
    # container's refusal before it resolves anything (_gpu_cancel.retired_refusal).
    @modal.method()
    def run_batch(self, payloads_json: list, start_by=None, spawned_at=None, reply_budget=None, *,
                  accept_zlib=False) -> list | dict:
        with self._idle_stop.input(spawned_at) as call:   # a boot input (an empty batch) too
            refused = _trusted_refusal(self, payloads_json, start_by, spawned_at)
            if refused is not None:
                call.refused = True
                return refused
            from kernelbox.returns_store import scope
            # One call of the returns store, as in the single-use class, so the spill never evicts
            # the batch's own returns; a head return's commit waits for the reply, so a spilled
            # one has one commit (_Committer.ask).
            with scope(), _committer().reply_follows():
                out = _trusted_run_batch_impl(
                    payloads_json, container=mark_call(self, "run_batch", boot=not payloads_json))
                return _spill_reply(out, budget=reply_budget, accept_zlib=accept_zlib)

    # Only a caller the MCP boundary trusts profiles here (_gpu_client.
    # trusted_profile_batch_on_modal_gpu); the guard cleans up after each batch and retires a
    # container it cannot show clean. ``warm_guard`` is the cleanup version the router asks for,
    # and it has no default: a build without it fails the call at its binding, before any of this
    # runs, and this build refuses another version (kernelbox._warm_profile_guard, "Which build
    # vouches"). No TypeError leaves its body, because the router reads Modal's binding failure, a
    # TypeError, as an older build (_gpu_client._older_build_error).
    @modal.method()
    def profile_batch(self, payloads_json: list, start_by=None, spawned_at=None,
                      reply_budget=None, *, warm_guard: int) -> list:
        try:
            with self._idle_stop.input(spawned_at) as call:
                refused = (_warm_profile_guard.refuse_version(payloads_json, warm_guard)
                           if warm_guard != _warm_profile_guard.VERSION else
                           _trusted_refusal(self, payloads_json, start_by, spawned_at))
                if refused is not None:
                    call.refused = True
                    return refused
                container = mark_call(self, "profile_batch", boot=not payloads_json)
                out = self._profile_guard.run(
                    lambda: _trusted_profile_batch_impl(payloads_json, container=container),
                    retire=self._retirement.retire, pool=self._worker_pool)
                # spilled as run_batch's reply is, after the guard stamped its verdict on each result
                return _spill_reply(out, budget=reply_budget)
        except TypeError as exc:
            raise RuntimeError(f"the warm profile failed: TypeError: {exc}") from exc


def _trusted_refusal(gpu, payloads_json: list, start_by, spawned_at) -> "list | None":
    """A TrustedGpu input's first step: one refusal per item when its container was retired after
    a profile (kernelbox._warm_profile_guard) or when the router gave up on the call
    (_gpu_cancel.refusal), else None and the call runs."""
    refused = gpu._retirement.refusal(payloads_json)
    if refused is not None:
        return refused
    return _gpu_cancel.refusal(payloads_json, start_by, spawned_at, read_mark=True,
                               pool_stop=gpu._idle_stop.stop_at_now)


# Keep-warm changes the autoscaler pool; windows are recorded until a redeploy. A client may ask
# for 0..GPU_WARM_MAX_S seconds (10 min at most, and no 30 s floor), and anything
# else is refused by name, never clamped.
GPU_WARM_STATE_DICT = "kbox-gpu-warm"
# The window bounds a request may ask for, its refusal and its check live in _gpu_warm, which a
# local server without Modal reads too; they are re-exported here.
GPU_WARM_MAX_S = _gpu_warm.GPU_WARM_MAX_S
GPU_WARM_OFF_WINDOW_S = _gpu_warm.GPU_WARM_OFF_WINDOW_S
KEEP_WARM_CODE = _gpu_warm.KEEP_WARM_CODE
KeepWarmOutOfRange = _gpu_warm.KeepWarmOutOfRange
keep_warm_s_ok = _gpu_warm.keep_warm_s_ok

POSTURE_POOL = {"trusted": ("TrustedGpu", "run_batch"),
                 "untrusted": ("OneOffGpuEvaluator", "run_batch")}
# The warm pool a window applies to.
_WARM_POSTURES = ("trusted",)
_SINGLE_USE_STOP = _modal_gpu_warm._SINGLE_USE_STOP
#: How long gpu_warm status names a pool's last stop (``stop_at``), so a client can show the pool
#: as stopping while its containers end. It is the time of the last stop, not a state: a container
#: that warmed after it for a run sent after the stop is up while status still names it.
STOP_SHOWN_S = 120.0
# gpu_warm boot: at most one empty input per pool every BOOT_SPACING_S (a capture renews every 0.4
# of the pool's idle window, 2 s at the 5 s default), per server process; one Modal has not taken
# in BOOT_EXPIRY_S is cancelled, so a GPU that frees up later than that boots no container for a
# capture long gone (sooner, it still does).
BOOT_SPACING_S = 1.5
BOOT_EXPIRY_S = _gpu_warm.BOOT_EXPIRY_S
_BOOT_LAST: dict = {}
# Past this many keys, the ones older than the spacing go.
_BOOT_LAST_MAX = 256
_BOOT_LOCK = threading.Lock()
# The boots this process sent to each pool (by _gpu_warm_key) that a container may not have taken
# yet, as (FunctionCall, its spawned_at or None), newest last, so a stop can take the pool's own
# warm-up back (gpu_warm_stop). At most _BOOTS_PER_POOL are kept: an older one is forgotten, so a
# stop counts it as someone's input and a Start as a boot in flight. Each take-back leaves its
# input queued for as long as Modal holds it (8 to 31 minutes on L4), so the cap is one
# take-back a minute for half an hour; at 8, the ninth one in a row made the next plain stop
# pool_busy and the Start after it send nothing. So the cap also
# bounds how many boots one stop polls and cancels, but not how long those take: that is
# STOP_RPC_S's (gpu_warm_stop).
_BOOTS: dict = {}
_BOOTS_PER_POOL = 32
# The pools (by _gpu_warm_key) whose boot this process has claimed in _BOOT_LAST and is still
# sending: from the claim until the spawn is registered in _BOOTS or has failed. A Start whose
# snapshot finds its pool here cannot count that boot in its stats read, so it sends none
# (_send_boot); a spawn that hangs holds the pool's next Starts back until it returns or raises.
_SPAWNING: set = set()
# How far past SKEW_MARGIN_S after a boot's send time a stop that takes it back is written, so
# the boot compares as clearly sent before it (_gpu_cancel.sent_before_stop is a strict "<").
_BOOT_STOP_PAST_S = 0.001
# gpu_warm_stop's wait for that moment; tests replace it.
_sleep = time.sleep
#: How long gpu_warm_stop's Modal calls may hold its reply after its wait, all together: the
#: pool's stats read, the polls of the boots it may take back and the take-back. The stop time's
#: write is not bounded, since whether it landed decides the reply. So a stop answers within
#: SKEW_MARGIN_S (its wait), plus this, plus the write, and a forced one (mcp/pool_stop.py) then
#: waits up to 5 s more for what it cancelled to leave: 9 s and the write, inside KernelScope's
#: 10 s for the call (kbox_client.gpu_warm).
STOP_RPC_S = 2.0
# How long status waits for Modal to say the window it holds: well inside a caller's 10 s status
# request, so a stalled autoscaler call never costs the stats and the record their answer.
HELD_WINDOW_READ_S = 3.0
_LAST_APPLY = "last apply (a redeploy resets the pool until the next apply)"
_IDLE_DEFAULT_SOURCE = "deploy default, KBOX_TRUSTED_GPU_IDLE_S"

_warm_dict = _modal_gpu_warm._warm_dict
_unsupported_posture = _modal_gpu_warm._unsupported_posture
gpu_warm_window = _modal_gpu_warm.gpu_warm_window
_gpu_warm_pool = _modal_gpu_warm._gpu_warm_pool
_gpu_pool_label = _modal_gpu_warm._gpu_pool_label
_gpu_warm_key = _modal_gpu_warm._gpu_warm_key
_gpu_stop_key = _modal_gpu_warm._gpu_stop_key
gpu_warm_set = _modal_gpu_warm.gpu_warm_set
gpu_warm_reset = _modal_gpu_warm.gpu_warm_reset
gpu_warm_stop = _modal_gpu_warm.gpu_warm_stop
_take_back = _modal_gpu_warm._take_back
_read_recent_stop = _modal_gpu_warm._read_recent_stop
_held_window = _modal_gpu_warm._held_window
gpu_warm_boot = _modal_gpu_warm.gpu_warm_boot
_send_boot = _modal_gpu_warm._send_boot
_waiting_boots = _modal_gpu_warm._waiting_boots
_refused_boots = _modal_gpu_warm._refused_boots
_boot_waits = _modal_gpu_warm._boot_waits
_raised_by_the_poll = _modal_gpu_warm._raised_by_the_poll
_boot_expire = _modal_gpu_warm._boot_expire
trusted_idle = _modal_gpu_warm.trusted_idle
gpu_warm_status = _modal_gpu_warm.gpu_warm_status
_read_held_window = _modal_gpu_warm._read_held_window
_gpu_warm_deploy_default = _modal_gpu_warm._gpu_warm_deploy_default
_gpu_warm_in_force = _modal_gpu_warm._gpu_warm_in_force
_reset_by_deploy = _modal_gpu_warm._reset_by_deploy
gpu_app_ready_at = _modal_gpu_warm.gpu_app_ready_at
_container_gpu_type = _modal_gpu_warm._container_gpu_type
_trusted_idle_window = _modal_gpu_warm._trusted_idle_window
_stop_this_container = _modal_gpu_warm._stop_this_container
_hard_stop_this_container = _modal_gpu_warm._hard_stop_this_container
_trusted_pool_stop_at = _modal_gpu_warm._trusted_pool_stop_at
_trusted_idle_stop = _modal_gpu_warm._trusted_idle_stop


# backends.py and tests monkeypatch ``ms.<dispatcher>``.
from ._gpu_client import (  # noqa: F401 — re-exports
    precompile_on_modal_cpu,
    profile_cubin_batch_on_modal_gpu,
    run_cubin_batch_on_modal_gpu,
    run_cubin_batch_on_modal_gpu_async,
    run_harness_batch_on_modal_gpu,
)


# Deploy through kernelbox.deploy so its gates run.


# Keep this module's cache owner when another checkout imports its own copy.
_cubin_cache_key = _cubin_cache.key
_cubin_cache_ref = _cubin_cache.ref
_cubin_cache_load_key = _cubin_cache.load_key
_cubin_cache_store_failure = _cubin_cache.store_failure
_cubin_cache_load = _cubin_cache.load
_cubin_cache_store = _cubin_cache.store
_populate_cubin_cache_from_session = _cubin_cache.populate
_resolve_cubins_via_cache = _cubin_cache.resolve

_SASS_LIMIT = 1024 * 1024
_PTX_LIMIT = 256 * 1024
# Full PTX/SASS is cached under the cubin identity before the wire caps.
_DISASM_CACHE_DICT: "dict | None" = None

_cpu_nvrtc_enter_state = _modal_nvrtc._cpu_nvrtc_enter_state
_linux_proc_status_metrics = _modal_nvrtc._linux_proc_status_metrics
_process_resource_metrics = _modal_nvrtc._process_resource_metrics
_wire_truncate = _modal_nvrtc._wire_truncate
_get_disasm_cache_dict = _modal_nvrtc._get_disasm_cache_dict
_disasm_cache_load = _modal_nvrtc._disasm_cache_load
_disasm_cache_store = _modal_nvrtc._disasm_cache_store
_nvdisasm_tag = _modal_nvrtc._nvdisasm_tag
_disasm_cubin_to_sass = _modal_nvrtc._disasm_cubin_to_sass
_nvrtc_rejected_source = _modal_nvrtc._nvrtc_rejected_source
_compile_failed_item = _modal_nvrtc._compile_failed_item
_cpu_nvrtc_compile_payload = _modal_nvrtc._cpu_nvrtc_compile_payload
_cpu_nvrtc_compile_batch = _modal_nvrtc._cpu_nvrtc_compile_batch


@app.cls(image=_CPU_NVRTC_IMAGE,
         timeout=300,
         cpu=1.0,
         memory=2048,
         serialized=True,
         region=DEFAULT_REGION,
         max_containers=CPU_MAX_CONTAINERS,
         retries=0,
         scaledown_window=CPU_WORKER_SCALEDOWN,
         enable_memory_snapshot=_CPU_NVRTC_ENABLE_SNAPSHOT)
class CpuNvrtcCompiler:
    """Trusted CPU NVRTC seeding the cubin Dict: source and an operator SM in, cubins out."""

    @modal.enter(snap=_CPU_NVRTC_ENABLE_SNAPSHOT)
    def _enter(self):
        _cpu_nvrtc_enter_state(self)

    @modal.method()
    def compile(self, payload_json: str) -> str:
        return _cpu_nvrtc_compile_payload(self, payload_json)


@app.cls(image=_CPU_NVRTC_IMAGE,
         timeout=300,
         cpu=1.0,
         memory=2048,
         serialized=True,
         region=DEFAULT_REGION,
         max_containers=CPU_MAX_CONTAINERS,
         retries=0,
         scaledown_window=CPU_WORKER_SCALEDOWN,
         enable_memory_snapshot=_CPU_NVRTC_ENABLE_SNAPSHOT)
class CpuNvrtcBatchCompiler:
    """Dynamically batched NVRTC; Dict writes overlap the next compile."""

    @modal.enter(snap=_CPU_NVRTC_ENABLE_SNAPSHOT)
    def _enter(self):
        _cpu_nvrtc_enter_state(self)

    @modal.batched(max_batch_size=8, wait_ms=20)
    def compile(self, payload_jsons: list[str]) -> list[str]:
        return _cpu_nvrtc_compile_batch(self, payload_jsons)


@app.function(
    # Not hardened: it runs no user code, only walks the Dict.
    image=_sweep_image(),
    secrets=_modal_prebuilt.function_secrets("mcp"),  # the router's knobs
    region=DEFAULT_REGION,
    timeout=300,
    cpu=0.5,
    memory=256,
    schedule=_sweep_schedule(),
    serialized=True,
)
def cubin_cache_sweep():
    """Evict expired cubins and malformed metadata; transient errors log and keep."""
    import time as _time
    cache = modal.Dict.from_name(
        "kbox-cubin-cache", create_if_missing=True)
    cutoff = _time.time() - _CUBIN_TTL_DAYS * 86400
    evicted = 0
    kept = 0
    legacy_evicted = 0
    failed = 0
    try:
        keys = list(cache.keys())
    except Exception as exc:
        print(f"[cubin_cache_sweep] keys() failed: {exc}", flush=True)
        return {
            "evicted": 0,
            "legacy_evicted": 0,
            "kept": 0,
            "failed": 1,
            "ttl_days": _CUBIN_TTL_DAYS,
        }
    for key in keys:
        try:
            val = cache.get(key)
        except Exception as _get_exc:
            failed += 1
            print(
                f"[cubin_cache_sweep] get({key!r}) failed: "
                f"{type(_get_exc).__name__}: {_get_exc}",
                file=sys.stderr,
                flush=True,
            )
            continue
        if isinstance(val, dict):
            ts = val.get("ts", 0)
            if isinstance(ts, (int, float)) and ts >= cutoff:
                kept += 1
                continue
        elif isinstance(val, bytes):
            legacy_evicted += 1
            # A pre-TTL raw entry has no age: evict.
        else:
            # Unknown shape: keep for debugging.
            kept += 1
            continue
        try:
            cache.pop(key)
            evicted += 1
        except Exception as _pop_exc:
            failed += 1
            print(
                f"[cubin_cache_sweep] pop({key!r}) failed: "
                f"{type(_pop_exc).__name__}: {_pop_exc}",
                file=sys.stderr,
                flush=True,
            )
    print(
        f"[cubin_cache_sweep] evicted={evicted} legacy_evicted="
        f"{legacy_evicted} kept={kept} failed={failed} "
        f"ttl_days={_CUBIN_TTL_DAYS}",
        flush=True,
    )
    return {
        "evicted": evicted,
        "legacy_evicted": legacy_evicted,
        "kept": kept,
        "failed": failed,
        "ttl_days": _CUBIN_TTL_DAYS,
    }
