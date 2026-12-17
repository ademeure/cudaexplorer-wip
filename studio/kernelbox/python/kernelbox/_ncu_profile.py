"""Nsight Compute helpers for worker-daemon profiling. Stdlib only: dev.py imports it while
spawning the C worker, so it must not initialize torch or CUDA."""
from __future__ import annotations

import base64
import csv
import io
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


_MAX_NCU_IMPORT_BYTES = 2 * 1024 * 1024
_MAX_NCU_REPORT_ARTIFACT_BYTES = 16 * 1024 * 1024
# Every section Nsight Compute 2026.2 to 2026.4 offers (`ncu --list-sections`), the names a request may use: the
# GPU images and hosts run all three. A test checks that the ncu on the box offers no name outside it.
NCU_SECTIONS = (
    "C2CLink", "ComputeWorkloadAnalysis", "InstructionStats", "LaunchStats", "MemoryWorkloadAnalysis",
    "MemoryWorkloadAnalysis_Chart", "MemoryWorkloadAnalysis_Tables", "NumaAffinity", "Nvlink", "Nvlink_Tables",
    "Nvlink_Topology", "Occupancy", "PmSampling", "SchedulerStats", "SourceCounters", "SpeedOfLight",
    "SpeedOfLight_HierarchicalDoubleRooflineChart", "SpeedOfLight_HierarchicalHalfRooflineChart",
    "SpeedOfLight_HierarchicalSingleRooflineChart", "SpeedOfLight_HierarchicalTensorRooflineChart",
    "SpeedOfLight_RooflineChart", "Tile", "WarpStateStats", "WorkloadDistribution",
    "gr10x_UTCMMA_HighPrecision", "gr10x_UTCMMA_LowPrecision",
    # what 2026.2 and 2026.3 call PM sampling sections that 2026.4 names otherwise or folds away
    "PmSampling_WarpStates", "gr10x_UTCMMA_Inference", "gr10x_UTCMMA_Training",
)
# The PM sampling sections: PmSampling and the timelines that extend it, under each version's names. They sample
# counters over the kernel's whole run, so they grow with its run time, and they are what "full_no_pm" leaves out.
PM_SAMPLING_SECTIONS = ("PmSampling", "PmSampling_WarpStates", "gr10x_UTCMMA_HighPrecision",
                        "gr10x_UTCMMA_LowPrecision", "gr10x_UTCMMA_Inference", "gr10x_UTCMMA_Training")
# Nsight Compute 2026.4's `full` set (`ncu --list-sets`) without the PM sampling sections: every ordinary counter,
# SourceCounters and WarpStateStats included.
FULL_NO_PM_SECTIONS = (
    "ComputeWorkloadAnalysis", "InstructionStats", "LaunchStats", "MemoryWorkloadAnalysis",
    "MemoryWorkloadAnalysis_Chart", "MemoryWorkloadAnalysis_Tables", "NumaAffinity", "Nvlink_Tables",
    "Nvlink_Topology", "Occupancy", "SchedulerStats", "SourceCounters", "SpeedOfLight",
    "SpeedOfLight_HierarchicalDoubleRooflineChart", "SpeedOfLight_HierarchicalHalfRooflineChart",
    "SpeedOfLight_HierarchicalSingleRooflineChart", "SpeedOfLight_HierarchicalTensorRooflineChart",
    "SpeedOfLight_RooflineChart", "Tile", "WarpStateStats", "WorkloadDistribution",
)
_NCU_SET_ALIASES = {
    # full without PM sampling: the report of a long kernel's full set without the timelines that make it large
    "full_no_pm": ("section", list(FULL_NO_PM_SECTIONS)),
    "sol": ("section", ["SpeedOfLight"]),
    "speedoflight": ("section", ["SpeedOfLight"]),
    "speed_of_light": ("section", ["SpeedOfLight"]),
    "speed-of-light": ("section", ["SpeedOfLight"]),
    "kernelbox": ("section", [
        "SpeedOfLight",
        "LaunchStats",
        "Occupancy",
    ]),
    "kbox": ("section", [
        "SpeedOfLight",
        "LaunchStats",
        "Occupancy",
    ]),
}
_NCU_VALID_SETS = {"basic", "detailed", "full", "roofline", "nvlink", "pmsampling"}


def _full_like(cfg: dict) -> bool:
    """Whether a profile collects the full set's sections, PM sampling aside (``full`` or ``full_no_pm``): it then
    gets the full set's extra harvest too (the per-pipe and tensor rows, the stall breakdown)."""
    return cfg.get("set") == "full" or set(FULL_NO_PM_SECTIONS) <= set(cfg.get("section") or ())


def _as_bool(raw, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


# $TMPDIR/kbox-ncu-<uid>/
REPORT_DIR_PURPOSE = "kbox-ncu"


def new_report_dir() -> str:
    """A fresh ``$TMPDIR/kbox-ncu-<uid>/<pid>-<start>-*`` dir for one profile. Making one
    reclaims dirs whose process is gone (rsi_core.pidreclaim); they used to pile up (3,495 on
    the build box's RAM /tmp). Without a usable parent it is a flat ``kbox_ncu_*``."""
    from rsi_core import pidreclaim
    return pidreclaim.make(REPORT_DIR_PURPOSE, flat_prefix="kbox_ncu_")



def ncu_sudo_on_this_host() -> bool:
    """Does ncu on this host default to ``sudo -n``? Never as root (a Modal
    container), else KBOX_NCU_SUDO."""
    is_root = getattr(os, "geteuid", lambda: 1)() == 0
    return (not is_root) and _as_bool(os.environ.get("KBOX_NCU_SUDO"), False)


def ncu_version(ncu_bin: str) -> "str | None":
    """``2026.4.0.0`` as ``ncu --version`` prints it, or None when it prints no dotted number.
    Asked on every call, never cached: a toolkit's bin/ncu is a fixed script that runs the newest
    Nsight Compute installed under it, so no stat of the path says which one runs. The ask costs
    about 50 ms (5 runs of CUDA 13.5's ncu on the build box, the first 110 ms), once per profile."""
    try:
        # the exact path the profile runs, never resolved: a launcher that picks its target from
        # $0 would pick another one through its symlink's target; a bare name is looked up on PATH
        path = ncu_bin if os.sep in ncu_bin else shutil.which(ncu_bin) or ncu_bin
        raw = subprocess.run([path, "--version"], capture_output=True, timeout=15).stdout
    except (OSError, TypeError, subprocess.SubprocessError):
        return None
    # bytes, decoded leniently: a copyright line in another encoding never fails the profile
    out = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else ""
    m = re.search(r"^Version\s+(\d+(?:\.\d+)+)(?:\s|$)", out, re.MULTILINE)
    return m.group(1) if m else None


def normalize_ncu_config(raw) -> dict | None:
    """A bounded, allowlisted NCU config: trusted admin input, but it builds a subprocess argv."""
    if raw in (None, False):
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise TypeError(
            f"profile_ncu must be a dict/bool/None, got {type(raw).__name__}")

    ncu_bin = raw.get("bin") or os.environ.get("KBOX_NCU_BIN") or shutil.which("ncu")
    if not ncu_bin:
        why = os.environ.get("KBOX_NO_NCU")      # set by an image that ships no Nsight Compute
        raise RuntimeError(
            f"ncu is not available: {why}" if why else
            "ncu not found in PATH; install Nsight Compute or set KBOX_NCU_BIN")

    report_base = raw.get("report_base")
    if report_base is None:
        report_dir = Path(raw.get("report_dir") or new_report_dir())
        report_base = str(report_dir / "profile")
    # a relative base is joined to the server's working folder, because a confined ncu starts in a folder of its own
    # (_worker_spawn._confine_exec_prefix), and never shortened by its text, so the kernel follows a link on the way
    # as it did when ncu started in the server's working folder: ``current/../profile`` lies beside ``current``'s
    # target, and ncu's -f overwrites only the report it would have overwritten there. An absolute base needs no
    # working folder, which may have been removed.
    report_base = str(Path(report_base))
    if not os.path.isabs(report_base):
        report_base = os.path.join(os.getcwd(), report_base)
    report_file = report_base + REPORT_EXTS[0]
    log_path = str(raw.get("log_path") or (report_base + ".ncu.log"))

    launch_count = int(raw.get("launch_count", 1))
    if launch_count < 1 or launch_count > 1024:
        raise ValueError("ncu.launch_count must be in [1, 1024]")

    start_timeout_s = float(raw.get("start_timeout_s", 30.0))
    if start_timeout_s <= 0 or start_timeout_s > 300:
        raise ValueError("ncu.start_timeout_s must be in (0, 300]")

    import_timeout_s = float(raw.get("import_timeout_s", 20.0))
    if import_timeout_s <= 0 or import_timeout_s > 300:
        raise ValueError("ncu.import_timeout_s must be in (0, 300]")

    # Root-NCU wrapping isolates GPU hangs (docs/MEASUREMENT_SUBSTRATE.md). sudo=None: never as
    # root, else KBOX_NCU_SUDO. A root ncu always gets a root-owned KILL timeout (30 s by default):
    # the non-root parent cannot reap it.
    sudo_raw = raw.get("sudo")
    if sudo_raw is None:
        sudo = ncu_sudo_on_this_host()
    else:
        sudo = _as_bool(sudo_raw, False)
    kill_raw = raw.get("kill_timeout_s")
    if kill_raw is not None:
        kill_timeout_s = float(kill_raw)
        if kill_timeout_s <= 0 or kill_timeout_s > 600:
            raise ValueError("ncu.kill_timeout_s must be in (0, 600]")
    else:
        kill_timeout_s = 30.0 if sudo else None
    report_artifact_max_bytes = int(raw.get(
        "report_artifact_max_bytes", _MAX_NCU_REPORT_ARTIFACT_BYTES))
    if report_artifact_max_bytes < 0 or report_artifact_max_bytes > 64 * 1024 * 1024:
        raise ValueError(
            "ncu.report_artifact_max_bytes must be in [0, 67108864]")

    raw_set = str(raw.get("set", "full")).strip()
    set_key = raw_set.replace(" ", "").lower()
    # A metrics-only request (no explicit set) collects just those metrics; an explicit
    # set plus metrics is additive.
    set_explicit = bool(str(raw.get("set") or "").strip())
    preset_kind, preset_sections = _NCU_SET_ALIASES.get(
        set_key, ("set", None))
    if preset_kind == "set" and raw_set and set_key not in _NCU_VALID_SETS:
        raise ValueError(
            f"unknown ncu.set {raw_set!r}; valid sets are "
            f"{sorted(_NCU_VALID_SETS)} or presets "
            f"{sorted(_NCU_SET_ALIASES)}")

    cfg = {
        "bin": str(ncu_bin),
        "report_base": report_base,
        "report_file": report_file,
        "log_path": log_path,
        "log_only": _as_bool(raw.get("log_only"), False),
        "set": raw_set if preset_kind == "set" else "",
        "launch_count": launch_count,
        "profile_from_start": _as_bool(raw.get("profile_from_start"), False),
        "target_processes": str(raw.get("target_processes", "application-only")),
        "start_timeout_s": start_timeout_s,
        "import_timeout_s": import_timeout_s,
        # Per-instance values (one per hardware unit instance), off by default: the report grows.
        "metric_instances": _as_bool(raw.get("metric_instances"), False),
        # The function-discovery pre-pass faults on the dsv41 SASS kernel under NCU 2026.2 and
        # 2026.3; off still collects HW and SW metrics and keeps SASS patching.
        "software_prepass": _as_bool(raw.get("software_prepass"), False),
        "include_report_b64": _as_bool(
            raw.get("include_report_b64", raw.get("include_report", False)),
            False),
        "report_artifact_max_bytes": report_artifact_max_bytes,
        "sudo": sudo,
        "kill_timeout_s": kill_timeout_s,
    }
    if preset_sections:
        cfg["section"] = list(preset_sections)

    for key in (
        "kernel_name",
        "kernel_id",
        "kernel_name_base",
        "launch_skip",
        "launch_skip_before_match",
        "range_filter",
        "replay_mode",
        "cache_control",
        "clock_control",
    ):
        value = raw.get(key)
        if value is not None:
            cfg[key] = str(value)

    sections = raw.get("section")
    if sections is not None:
        if isinstance(sections, str):
            sections = [sections]
        if not isinstance(sections, (list, tuple)) or len(sections) > 64:
            raise ValueError("ncu.section must be a string or list of <=64 strings")
        # Merge onto a preset: an alias set ("sol") resolved to sections above, and replacing it
        # made {"set": "sol", "section": ["Occupancy"]} run Occupancy alone.
        want = [str(item) for item in sections]
        base = list(preset_sections or [])
        cfg["section"] = base + [s for s in want if s not in base]
        # Drop the implicit set only for a section/metrics-only request: ``--set full --metrics X``
        # is additive, and dropping it would silently stop the full harvest.
        if not set_explicit:
            cfg["set"] = ""

    metrics = raw.get("metrics")
    if metrics is not None:
        if isinstance(metrics, str):
            metrics = [metrics]
        if not isinstance(metrics, (list, tuple)) or len(metrics) > 256:
            raise ValueError("ncu.metrics must be a string or list of <=256 strings")
        cfg["metrics"] = [str(item) for item in metrics]
        if not set_explicit:
            cfg["set"] = ""

    return cfg


# ncu picks the extension: `.ncu-rep` on 2024-era builds, `.ncu-repz` on newer ones.
REPORT_EXTS = (".ncu-rep", ".ncu-repz")


def resolve_report(path_or_base):
    """The report ncu actually wrote for a base or a path with either extension, or None."""
    base = str(path_or_base)
    for ext in REPORT_EXTS:
        if base.endswith(ext):
            base = base[: -len(ext)]
            break
    for ext in REPORT_EXTS:
        cand = base + ext
        if os.path.exists(cand):
            return cand
    return None


def _remake_report_dir(report_base: str) -> None:
    """Remake a default report dir a reclaimer took before the launch; a
    caller's own dir is left alone."""
    d = os.path.dirname(report_base)
    if os.path.isdir(d):
        return
    from rsi_core import pidreclaim
    parent = pidreclaim.parent(REPORT_DIR_PURPOSE)
    if parent is None or os.path.dirname(d) != parent:
        return
    try:
        os.mkdir(d, 0o700)
    except OSError:
        pass                    # ncu then refuses to write, as before


def build_ncu_worker_command(cfg: dict, daemon_cmd: list[str], sudo_env: "dict | None" = None,
                             confine_exec: "list[str] | None" = None) -> list[str]:
    """The profiler's command that starts the worker ``daemon_cmd``. Under sudo, ``sudo_env`` holds
    the worker's settings that must reach it as root, because sudo's env_reset drops the rest.
    ``confine_exec`` is the exec wrapper's part of the command (_worker_spawn._confine_exec_prefix), which
    applies the outer layer of the worker's rule set before ncu starts; a root ncu never gets one."""
    if not cfg.get("log_only"):
        _remake_report_dir(cfg["report_base"])
    # `sudo -n timeout --signal=KILL <s> ncu`: the timeout runs under sudo, so the reaper is root
    # and can kill a hung root ncu (sass_pipeline/measure.py's pattern). Spawn argv only.
    cmd = []
    if cfg.get("sudo"):
        cmd += ["sudo", "-n"]
        # The daemon will be root and would bind its socket 0600 for root only: hand it our uid
        # so it chowns the socket and authorizes exactly us. ``env``, because sudoers env_reset
        # drops command-line assignments and the spawner's environment, which is why the
        # settings in ``sudo_env`` go here too; and no rule set: a root worker binds its socket in /tmp
        # and chowns it by path, so it runs without one where the server does not require it, and the
        # spawner refuses it where the server does (_worker_spawn._root_profile_refusal). The rule set's
        # word comes last, so env's last assignment keeps it off whatever sudo_env holds.
        cmd += ["env", f"KBOX_WORKER_PEER_UID={os.getuid()}",
                *(f"{name}={value}" for name, value in (sudo_env or {}).items()),
                "KBOX_WORKER_CONFINE=off"]
    # inside the lock supervisor (profiler_lock.spawn), which reads /run/lock and its admission folder, and
    # outside timeout and ncu, so both run under the outer layer
    cmd += confine_exec or []
    if cfg.get("kill_timeout_s"):
        cmd += ["timeout", "--signal=KILL", str(cfg["kill_timeout_s"])]
    # Set on the NCU command: the isolated worker env and sudo's env_reset drop parent variables.
    cmd += ["env", "NV_COMPUTE_PROFILER_DISABLE_SW_PRE_PASS="
            + ("0" if cfg.get("software_prepass") else "1")]
    cmd += [
        cfg["bin"],
        "--target-processes", cfg["target_processes"],
        "--profile-from-start", "on" if cfg["profile_from_start"] else "off",
        "--launch-count", str(cfg["launch_count"]),
    ]
    if cfg.get("devices") is not None:
        cmd += ["--devices", str(cfg["devices"])]
    if not cfg.get("log_only"):
        cmd += ["-o", cfg["report_base"], "-f"]
    if cfg.get("set"):
        cmd += ["--set", cfg["set"]]
    for section in cfg.get("section") or []:
        cmd += ["--section", section]
    collect_metrics = list(cfg.get("metrics") or [])
    # Collect the harvest metrics explicitly beside the full set: ``--import --metrics`` only sees
    # collected metrics, and the full set missed them on sm_100.
    if _full_like(cfg):
        have = set(collect_metrics)
        collect_metrics += [m for m in _NCU_COLLECT_EXTRAS_METRICS if m not in have]
    # NCU rejects a repeated `--metrics` flag.
    if collect_metrics:
        cmd += ["--metrics", ",".join(collect_metrics)]
    if cfg.get("metric_instances"):
        cmd += ["--print-metric-instances", "values"]
    # Clocks the host's admin declared fixed stay as they are (clock_lock.py): ncu's base, boost
    # or reset would move them for every user of the GPU. Every ncu argv is built here, so every
    # caller gets this, the MCP path (which already sends 'none') and direct captures alike.
    control = str(cfg.get("clock_control", "base"))      # ncu's own default is base
    if control != "none":
        from .clock_lock import declared, fixed_words
        decl, _why = declared()
        if decl:
            raise ValueError(
                f"ncu --clock-control {control} refused: this host's admin fixed the GPU clocks "
                f"({fixed_words(decl)}), and ncu would move them for every user of the GPU; "
                "profile with clock_control 'none'")
    option_map = {
        "kernel_name": "--kernel-name",
        "kernel_id": "--kernel-id",
        "kernel_name_base": "--kernel-name-base",
        "launch_skip": "--launch-skip",
        "launch_skip_before_match": "--launch-skip-before-match",
        "range_filter": "--range-filter",
        "replay_mode": "--replay-mode",
        "cache_control": "--cache-control",
        "clock_control": "--clock-control",
    }
    for key, flag in option_map.items():
        if key in cfg:
            cmd += [flag, str(cfg[key])]
    cmd.extend(daemon_cmd)
    return cmd


# Harvested for ``set: full`` by a CSV re-import: --page details drops the per-pipe and
# per-precision tensor rows. Absent metrics are skipped by ncu (rc 0). Warp stall reasons are the
# latency-bound signal and resolve Volta through Blackwell.
_NCU_STALL_REASONS = (
    "long_scoreboard", "short_scoreboard", "barrier", "membar", "wait",
    "mio_throttle", "math_pipe_throttle", "lg_throttle", "tex_throttle",
    "drain", "not_selected", "no_instruction", "imc_miss", "dispatch_stall",
    "misc", "sleeping", "branch_resolving",
)

_NCU_FULL_EXTRAS_METRICS = (
    # Per-pipe issue utilization, the full Hopper/Blackwell SMSP pipe list.
    "smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active",
    # Sub-pipes of fma/alu (Blackwell, silicon-validated on sm_120a, sass_pipeline/M2_RESULTS.md):
    # FFMA dual-issues on fmaheavy and fmalite, IMAD only on fmaheavy, LOP3/IADD3/SHF on aluheavy
    # or light alu. They go under pipe_subpipe_utilization_pct. aluheavy exists only on a GB202.
    "smsp__inst_executed_pipe_fmaheavy.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_fmalite.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_aluheavy.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_cbu.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
    # General tensor-pipe activity: tcgen05 MMAs do not count in the per-op hmma/imma/qmma rows.
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    # Per-precision (Hopper; absent on Blackwell tcgen05). qmma is FP8.
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_op_imma_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_op_qmma_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_op_dmma_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_op_bmma_cycles_active.avg.pct_of_peak_sustained_elapsed",
    *(f"smsp__average_warps_issue_stalled_{r}_per_issue_active.ratio"
      for r in _NCU_STALL_REASONS),
    # Absolute DRAM throughput, for cross-set continuity.
    "dram__bytes.sum.per_second",
)

# Collected with --set full. The per-op precision rows (Hopper only) and aluheavy
# (a GB202 only; it hard-fails or reads '(!) n/a' on H100/B200) stay in the CSV
# re-import, which adds no replay passes.
_NCU_COLLECT_EXTRAS_METRICS = tuple(
    m for m in _NCU_FULL_EXTRAS_METRICS
    if "_op_" not in m and "pipe_aluheavy" not in m)

_NCU_PIPE_NAME_RE = re.compile(
    r"smsp__inst_executed_pipe_(?P<pipe>[a-z]+)"
    r"\.avg\.pct_of_peak_sustained_active$")
# Kept out of pipe_utilization_pct: fma=95 plus its 48s would crowd lsu=40 out of the top-N views.
_NCU_SUBPIPE_NAMES = frozenset({"fmaheavy", "fmalite", "aluheavy"})
_NCU_TENSOR_PRECISION_RE = re.compile(
    r"sm__pipe_tensor_op_(?P<prec>[a-z]+)_cycles_active"
    r"\.avg\.pct_of_peak_sustained_elapsed$")
_NCU_TENSOR_GENERAL_RE = re.compile(
    r"sm__pipe_tensor_cycles_active"
    r"\.avg\.pct_of_peak_sustained_(?P<basis>active|elapsed)$")
_NCU_STALL_RE = re.compile(
    r"smsp__average_warps_issue_stalled_(?P<reason>[a-z_]+)"
    r"_per_issue_active\.ratio$")

# ``==PROF== Profiling "kname" - 0 (1/1): 100% - 39 passes`` per profiled kernel.
_NCU_PASSES_RE = re.compile(r"(\d+)\s+passes")


def _extract_ncu_passes(launcher_log: object) -> int | None:
    """The last ``"<N> passes"`` count in NCU's worker log (the final kernel run's), or None."""
    if not isinstance(launcher_log, str) or not launcher_log:
        return None
    matches = _NCU_PASSES_RE.findall(launcher_log)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except (ValueError, TypeError):
        return None


_NUMBER_RE = re.compile(
    r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def _split_instances(value_text: str) -> "tuple[float | None, list]":
    """Parse an aggregate and its ordered values without shifting missing slots: NCU 2026.3's
    ``80 (24; 16; 8; ...)`` and the older brace / comma-space form. Commas in numbers are
    thousands separators; anything else refuses."""
    def number(text):
        text = text.strip()
        if text.lower() in ("", "n/a", "(!) n/a", "nan"):
            return None
        if not _NUMBER_RE.fullmatch(text):
            raise ValueError("unsupported numeric or instance separator syntax")
        value = float(text.replace(",", ""))
        if not math.isfinite(value):
            raise ValueError("nonfinite numeric value")
        return value

    for pattern, separator in ((r"((?:\(!\))?[^(){}]*)\((.*)\)\s*", ";"),
                               (r"([^{}]*)\{([^{}]*)\}\s*", r",\s+")):
        match = re.fullmatch(pattern, value_text)
        if match:
            aggregate, body = match.groups()
            return number(aggregate), ([number(part) for part in re.split(separator, body)]
                                       if body.strip() else [])
    return number(value_text), []


def _import_metrics_csv(
    ncu_bin: str,
    report_file: str,
    metrics,
    env: dict | None,
    timeout_s: float,
    instances: bool = False,
    all_metrics: bool = False,
) -> dict:
    """CSV re-import: ``{full_metric_name: {value, numeric?, unit?}}``, ``{"_error": ...}`` on
    failure. ``instances=True`` adds ``item["instances"]`` and ``item["raw"]``."""
    argv = [
        ncu_bin, "--import", report_file, "--csv",
        "--print-units", "base",
    ]
    if instances:
        argv += ["--print-metric-instances", "values"]
    if all_metrics:
        argv += ["--page", "raw"]
    else:
        argv += ["--metrics", ",".join(metrics)]
    try:
        proc = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            env=env,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"_error": f"{type(exc).__name__}: {exc}"}
    if proc.returncode != 0:
        msg = (proc.stderr or b"").decode(errors="replace")[-1024:]
        return {"_error": f"ncu --csv exit {proc.returncode}: {msg}"}

    text = proc.stdout.decode(errors="replace")
    # A long-format table; we read Metric Name, Unit and Value (one kernel per report).
    extras: dict = {}
    try:
        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
    except csv.Error as exc:
        return {"_error": f"csv parse failed: {exc}"}
    if not rows:
        return {}
    # ncu may print ==WARNING== lines on stdout first: the header is
    # the first row with the columns.
    header_idx = next(
        (i for i, row in enumerate(rows)
         if "Metric Name" in row and "Metric Value" in row), None)
    if header_idx is None and all_metrics:
        # NCU's raw page is a wide table: metric names, units, then launches.
        # Normalize it to the same cells as the long-format details export.
        wide = next((i for i, row in enumerate(rows)
                     if "ID" in row and "Kernel Name" in row
                     and any("__" in cell for cell in row)), None)
        if wide is not None and len(rows) > wide + 1:
            header, units = rows[wide], rows[wide + 1]
            columns = [(i, name) for i, name in enumerate(header) if "__" in name]
            rows = [["Metric Name", "Metric Unit", "Metric Value"]] + [
                [name, units[i] if i < len(units) else "", row[i]]
                for row in rows[wide + 2:]
                for i, name in columns if i < len(row)]
            header_idx = 0
    if header_idx is None:
        return {"_error": "ncu csv missing Metric Name/Value columns"}
    header = rows[header_idx]
    name_col = header.index("Metric Name")
    value_col = header.index("Metric Value")
    unit_col = header.index("Metric Unit") if "Metric Unit" in header else None
    for row in rows[header_idx + 1:]:
        if len(row) <= max(name_col, value_col):
            continue
        metric = row[name_col].strip()
        value_text = row[value_col].strip()
        if not metric or metric == "Metric Name":
            continue
        item: dict = {"value": value_text}
        if instances:
            item["raw"] = value_text
            try:
                agg, item["instances"] = _split_instances(value_text)
                if agg is not None:
                    item["numeric"] = agg
            except ValueError as e:
                item["instances"] = []
                item["parse_error"] = str(e)
        else:
            try:
                item["numeric"] = float(value_text.replace(",", ""))
            except ValueError:
                pass
        if unit_col is not None and len(row) > unit_col:
            unit = row[unit_col].strip()
            if unit:
                item["unit"] = unit
        extras[metric] = item
    return extras


def collect_metrics_csv(
    ncu_bin: str,
    report_file: str,
    metrics,
    env: dict | None = None,
    timeout_s: float = 20.0,
    instances: bool = False,
    all_metrics: bool = False,
) -> dict:
    """Harvest a metric list from a .ncu-rep -> ``{metric: float|None}`` (NCU's names verbatim;
    None for absent or non-numeric). An import failure gives all-None plus ``"_error"``; an
    instance-grammar refusal keeps the parsed metrics and names the refused ones.
    ``all_metrics`` reads every collected counter from the raw report page while retaining
    missing requested counters as None. Only a requested metric refuses the instance grammar:
    the raw page also holds text attributes such as the device name, which read as None."""
    metrics = requested = list(metrics)
    extras = _import_metrics_csv(ncu_bin, report_file, metrics, env, timeout_s,
                                 instances=instances, all_metrics=all_metrics)
    if all_metrics:
        metrics = list(dict.fromkeys([*metrics, *(m for m in extras if not m.startswith("_"))]))
    out: dict = {m: None for m in metrics}
    if "_error" in extras:
        out["_error"] = extras["_error"]
        return out
    for m in metrics:
        item = extras.get(m)
        if isinstance(item, dict):
            out[m] = item.get("numeric")
    if instances:
        # Popped by the caller: per-instance values plus raw cells, so a CSV format drift shows.
        out["_instances"] = {
            m: list(extras[m].get("instances") or [])
            for m in metrics if isinstance(extras.get(m), dict)}
        out["_instances_raw"] = {
            m: extras[m].get("raw")
            for m in metrics if isinstance(extras.get(m), dict)}
        errors = [f"{m}: {extras[m]['parse_error']}" for m in requested
                  if isinstance(extras.get(m), dict) and extras[m].get("parse_error")]
        if errors:
            out["_error"] = "NCU instance parse refused: " + "; ".join(errors)
    return out


def _ncu_full_extras_via_csv(
    ncu_bin: str,
    report_file: str,
    env: dict,
    timeout_s: float,
) -> tuple[dict, dict]:
    """Re-import ``report_file`` as CSV for the pipe/tensor extras: ``(extras, summary)``, the
    raw flat dict and the curated ``pipe_utilization_pct``, ``pipe_subpipe_utilization_pct`` and
    ``tensor_utilization_pct``. Both empty on failure."""
    extras = _import_metrics_csv(
        ncu_bin, report_file, _NCU_FULL_EXTRAS_METRICS, env, timeout_s)
    if "_error" in extras:
        return ({"_error": extras["_error"]}, {})
    if not extras:
        return ({}, {})

    pipe_pct: dict = {}
    subpipe_pct: dict = {}
    tensor_pct: dict = {}
    stall_pct: dict = {}
    for metric, item in extras.items():
        value = item.get("numeric", item.get("value"))
        match = _NCU_PIPE_NAME_RE.match(metric)
        if match:
            name = match.group("pipe")
            if name in _NCU_SUBPIPE_NAMES:
                # Numeric only: a tolerant ncu reports a missing sub-pipe as 'n/a'.
                if isinstance(value, (int, float)):
                    subpipe_pct[name] = value
            else:
                pipe_pct[name] = value
            continue
        match = _NCU_TENSOR_GENERAL_RE.match(metric)
        if match:
            # The headline tensor number (works on tcgen05); active basis preferred.
            key = "tensor" if match.group("basis") == "active" else "tensor_elapsed"
            tensor_pct[key] = value
            continue
        match = _NCU_TENSOR_PRECISION_RE.match(metric)
        if match:
            # Per-op rows: absent on Blackwell, the per-precision split
            # on Hopper; a 0 is informative.
            tensor_pct[match.group("prec")] = value
            continue
        match = _NCU_STALL_RE.match(metric)
        if match:
            stall_pct[match.group("reason")] = value
    summary: dict = {}
    if pipe_pct:
        summary["pipe_utilization_pct"] = pipe_pct
    if subpipe_pct:
        summary["pipe_subpipe_utilization_pct"] = subpipe_pct
    if tensor_pct:
        summary["tensor_utilization_pct"] = tensor_pct
    if stall_pct:
        summary["stall_breakdown"] = stall_pct
    return (extras, summary)


def import_ncu_report(cfg: dict) -> dict:
    from ._isolated_env import build_child_env
    from .nvrtc import _scrub_paths_in_text
    from ._output_parsers import (
        _extract_ncu_key_metrics,
        _extract_ncu_metrics,
        _extract_ncu_summary,
    )

    ncu_bin = cfg["bin"]
    report_file = cfg["report_file"]
    log_path = cfg["log_path"]
    result = {
        "tool": "ncu",
        "ok": False,
        "report_file": report_file,
        "log_file": log_path,
        "summary": [],
        "timings": {},
    }
    def _scrub_result() -> None:
        for key, value in list(result.items()):
            if key == "report_b64":
                continue
            if isinstance(value, str):
                result[key] = _scrub_paths_in_text(value)
            elif isinstance(value, list):
                result[key] = [
                    _scrub_paths_in_text(v) if isinstance(v, str) else v
                    for v in value
                ]

    try:
        t0 = time.monotonic()
        if os.path.exists(log_path):
            with open(log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 65536))
                result["launcher_log_tail"] = f.read().decode(errors="replace")
                result["log_bytes"] = size
        result["timings"]["log_tail_s"] = round(
            time.monotonic() - t0, 4)
    except OSError as exc:
        result["launcher_log_error"] = f"{type(exc).__name__}: {exc}"

    if cfg.get("log_only"):
        text = result.get("launcher_log_tail", "")
        t_parse = time.monotonic()
        summary = _extract_ncu_summary(text)
        metrics = _extract_ncu_metrics(text)
        key_metrics = _extract_ncu_key_metrics(metrics)
        passes = _extract_ncu_passes(text)
        result["timings"]["parse_text_s"] = round(
            time.monotonic() - t_parse, 4)
        result.update({
            "ok": bool(text) and "==ERROR==" not in text,
            "log_only": True,
            "text": text,
            "text_bytes": result.get("log_bytes", len(text.encode())),
            "text_truncated": False,
            "summary": summary,
            "metrics": metrics,
            "key_metrics": key_metrics,
        })
        if passes is not None:
            result["passes"] = passes
        _scrub_result()
        return result

    t0 = time.monotonic()
    if not os.path.isfile(report_file):
        # Nsight Compute 2025+ writes `<base>.ncu-repz` by default; without this a good
        # profile reports no report file.
        if os.path.isfile(report_file + "z"):
            report_file += "z"
            result["report_file"] = report_file
        else:
            result["error"] = "ncu report file was not produced"
            result["timings"]["report_stat_s"] = round(
                time.monotonic() - t0, 4)
            _scrub_result()
            return result
    report_bytes = os.path.getsize(report_file)
    result["report_bytes"] = report_bytes
    result["timings"]["report_stat_s"] = round(
        time.monotonic() - t0, 4)
    if cfg.get("include_report_b64"):
        t_report = time.monotonic()
        max_report_bytes = int(cfg.get(
            "report_artifact_max_bytes", _MAX_NCU_REPORT_ARTIFACT_BYTES))
        if report_bytes <= max_report_bytes:
            with open(report_file, "rb") as f:
                raw_report = f.read()
            result["report_artifact"] = {
                "filename": Path(report_file).name,
                "encoding": "base64",
                "bytes": report_bytes,
            }
            result["report_b64"] = base64.b64encode(raw_report).decode("ascii")
        else:
            result["report_artifact"] = {
                "filename": Path(report_file).name,
                "omitted": True,
                "bytes": report_bytes,
                "max_bytes": max_report_bytes,
            }
        result["timings"]["report_b64_s"] = round(
            time.monotonic() - t_report, 4)

    env = build_child_env(gpu_hidden=False)
    try:
        t_run = time.monotonic()
        with tempfile.TemporaryFile() as out_tf:
            proc = subprocess.run(
                [ncu_bin, "--import", report_file, "--page", "details"],
                stdin=subprocess.DEVNULL,
                stdout=out_tf,
                stderr=subprocess.PIPE,
                timeout=cfg["import_timeout_s"],
                env=env,
            )
            result["timings"]["import_subprocess_s"] = round(
                time.monotonic() - t_run, 4)
            t_read = time.monotonic()
            out_tf.seek(0, os.SEEK_END)
            total = out_tf.tell()
            if total <= _MAX_NCU_IMPORT_BYTES:
                out_tf.seek(0)
                raw = out_tf.read(_MAX_NCU_IMPORT_BYTES)
            else:
                marker = (
                    b"\n... [kbox: ncu import output truncated; "
                    b"kept head and tail] ...\n"
                )
                head_bytes = max(0, (_MAX_NCU_IMPORT_BYTES - len(marker)) // 2)
                tail_bytes = max(0, _MAX_NCU_IMPORT_BYTES - len(marker) - head_bytes)
                out_tf.seek(0)
                head = out_tf.read(head_bytes)
                out_tf.seek(max(0, total - tail_bytes))
                tail = out_tf.read(tail_bytes)
                raw = head + marker + tail
            result["timings"]["read_stdout_s"] = round(
                time.monotonic() - t_read, 4)
        t_decode = time.monotonic()
        text = raw.decode(errors="replace")
        result["timings"]["decode_s"] = round(
            time.monotonic() - t_decode, 4)
        t_parse = time.monotonic()
        summary = _extract_ncu_summary(text)
        metrics = _extract_ncu_metrics(text)
        key_metrics = _extract_ncu_key_metrics(metrics)
        result["timings"]["parse_text_s"] = round(
            time.monotonic() - t_parse, 4)
        result.update({
            "ok": proc.returncode == 0,
            "import_returncode": proc.returncode,
            "text": text,
            "text_bytes": total,
            "text_truncated": total > _MAX_NCU_IMPORT_BYTES,
            "summary": summary,
            "metrics": metrics,
            "key_metrics": key_metrics,
        })
        passes = _extract_ncu_passes(result.get("launcher_log_tail"))
        if passes is not None:
            result["passes"] = passes
        if proc.stderr:
            result["import_stderr"] = proc.stderr.decode(errors="replace")[-65536:]

        # ``set: full``: harvest the per-pipe and tensor rows --page details
        # aggregates away. Best effort.
        if _full_like(cfg) and proc.returncode == 0:
            t_extras = time.monotonic()
            extras, extras_summary = _ncu_full_extras_via_csv(
                ncu_bin, report_file, env, cfg["import_timeout_s"])
            result["timings"]["full_extras_s"] = round(
                time.monotonic() - t_extras, 4)
            if extras:
                if "_error" in extras:
                    result["full_extras_error"] = extras["_error"]
                else:
                    result["full_extras"] = extras
            for key, value in extras_summary.items():
                result[key] = value
    except subprocess.TimeoutExpired as exc:
        result["error"] = f"ncu import timed out after {exc.timeout}s"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    _scrub_result()
    return result
