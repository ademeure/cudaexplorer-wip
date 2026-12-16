"""/api/profile request validation and the ncu_profile@1 item it becomes on the wire.

``collection_request`` checks what a profile collects (mode, sections, metrics, report, page,
clock and cache frames, timeout, launch count) in the order a request with several faults sees
its refusals, and returns one ``ProfileCollection``.
"""
from __future__ import annotations

import base64
import ctypes as C
import math
import os
import re
import zlib
from dataclasses import dataclass, replace
from typing import Optional, Tuple


from .. import kbox_client, mcp_exec, mcp_result, mcp_seeds, page_side as _page_side, sasspatch
from ..abi import ELEM_BYTES
from . import profile_sides
from .profile_diff import (DEFAULT_SECTIONS, FULL_NO_PM_SECTIONS, HARDWARE_SECTIONS, INSTRUMENTED_SECTIONS,
                           instrumented_metric, normalize_sections, PROFILE_MODES, SECTION_LIST_MODES,
                           section_metrics)
from .run import req400
from .run.base import bad_request
from .validate import bool_arg, checked, raise_bad_request, Refusal


_MAX_PROFILE_METRICS = 64
# measure_clock appends counters before the worker's 64-name cap; count the combined request.
_CLOCK_METRICS = ("sm__cycles_elapsed.avg", "gpu__time_duration.sum")


def _profile_deadline_s():
    """KernelBox's deadline for one profile dispatch: the default, or its per-item floor plus placement."""
    return max(kbox_client.dispatch_deadline_s(),
               kbox_client.dispatch_deadline_s(_MAX_NCU_TIMEOUT_S))


# The host cannot raise the one-item server deadline: respect its 240s floor plus placement.
_MAX_NCU_TIMEOUT_S = 240.0
_METRICS_TIMEOUT_S = 60.0
_SECTION_TIMEOUT_S = 180.0
# A public serve's GPU is shared by every visitor, so one profile there holds it at most this long (the maintainer,
# 2026-12-16: 180 s on a shared deployment blocks everybody else). Private serves keep the limits above.
PUBLIC_NCU_MAX_ENV = "KSCOPE_PUBLIC_NCU_MAX_S"
_PUBLIC_NCU_MAX_DEFAULT_S = 20.0
# KernelBox's deadline for the whole call is the public limit itself (profile_ops._dispatch sends it), and NCU's own
# watchdog, which bounds only the kernel's passes, gets this much less, for NCU's start and its report.
_PUBLIC_NCU_MARGIN_S = 5.0


def public_ncu_max_s() -> Optional[float]:
    """The most seconds one profile may hold the GPU on a public serve (server.public_switch), from
    ``KSCOPE_PUBLIC_NCU_MAX_S`` (20 s when unset or unreadable, never above 240 s). None on a private serve, and for a
    visitor's own Modal GPU (own_gpu.py: every KernelBox call of its page worker is relayed), which nobody shares."""
    from rsi_core import mcp as _mcp
    from .server import public_switch
    if not public_switch() or _mcp.relayed():
        return None
    raw = os.environ.get(PUBLIC_NCU_MAX_ENV, "").strip()
    try:
        v = float(raw) if raw else _PUBLIC_NCU_MAX_DEFAULT_S
    except ValueError:
        v = _PUBLIC_NCU_MAX_DEFAULT_S
    return min(v, _MAX_NCU_TIMEOUT_S) if math.isfinite(v) and v >= 1.0 else _PUBLIC_NCU_MAX_DEFAULT_S


def public_ncu_run_s(shared: float) -> float:
    """The most NCU's own watchdog may allow the kernel's passes inside a public limit of ``shared`` seconds."""
    return max(1.0, shared - _PUBLIC_NCU_MARGIN_S)


def default_timeout_s(mode: str) -> float:
    """NCU's limit for a whole profile whose request names none. A section set replays the kernel
    once per group of counters, so it gets longer than the single replay of 'metrics'. A public serve
    holds both under its own limit (public_ncu_max_s)."""
    own = _METRICS_TIMEOUT_S if mode == "metrics" else _SECTION_TIMEOUT_S
    shared = public_ncu_max_s()
    return own if shared is None else min(own, public_ncu_run_s(shared))


def shared_cut_words(mode: str, shared: float) -> str:
    """What a public serve tells a visitor whose profile did not fit its limit of ``shared`` seconds."""
    less = ("a smaller launch" if mode == "metrics"
            else "profile 'metrics' or a smaller launch" if mode == "hardware"
            else "profile 'hardware', which leaves out the passes that instrument the SASS, 'metrics' or a "
                 "smaller launch")
    return (f"This kernel's {mode!r} profile is too long for a shared server: one profile may hold its GPU at most "
            f"{shared:g} s here, and NCU did not finish within it, so it was stopped. Nothing here says the kernel "
            f"faulted. Collect less ({less}), or profile it on a private server, which allows up to "
            f"{_MAX_NCU_TIMEOUT_S:g} s.")


def timeout_failure(mode: str, timeout_s: float, person_limit: Optional[dict] = None,
                    automatic: bool = False) -> str:
    """What to tell a person whose profile NCU did not finish within ``timeout_s``: the worker's
    own words call it a fault of the kernel, which a profile that only needed longer is not.
    ``person_limit`` is KernelBox's echo of a person-tier caller's limit (mcp_result.person_limit_of):
    no 'timeout' lifts it, so a profile that ran to it is told so, and no advice names more.
    ``automatic`` is the hardware part the serve started itself (hardware_part), whose limit nobody sent."""
    less = ("a smaller launch" if mode == "metrics"
            else "profile 'metrics', fewer sections or a smaller launch" if mode == "hardware"
            else "profile 'hardware', which leaves out the passes that instrument the SASS, or 'metrics', "
                 "fewer sections or a smaller launch")
    shared = public_ncu_max_s()
    most = _MAX_NCU_TIMEOUT_S if shared is None else public_ncu_run_s(shared)
    if person_limit is not None:
        most = min(most, float(person_limit["limit_s"]))
        if timeout_s >= most:
            return (f"NCU did not finish this {mode!r} profile. "
                    + mcp_result.person_limit_words("profile", most, there="profile it",
                                                    fix=f"collect less ({less})"))
    if shared is not None:
        # a public page sends no 'timeout' (page_surface.py), so its advice never names one
        return shared_cut_words(mode, shared)
    whose = ("half the full profile's limit, which the serve gave this second part" if automatic
             else "the default for this profile mode" if timeout_s == default_timeout_s(mode)
             else "the 'timeout' this request sent")
    send = "profile mode 'hardware' with a 'timeout'" if automatic else "send 'timeout'"
    longer = (f"{send} up to {most:g} (seconds), or collect less ({less})"
              if timeout_s < most else f"collect less ({less})")
    return (f"NCU did not finish this {mode!r} profile within its {timeout_s:g} s limit ({whose}), "
            "so the worker stopped it. A profile takes longer than a plain run, because NCU does "
            "work of its own around each pass and a section set can launch the kernel many times, "
            "so nothing here says the kernel faulted. "
            f"If a plain Run of the same launch finishes, the profile needs longer: {longer}. If "
            "the plain Run does not finish either, the kernel is too slow for that run's timeout "
            "or it hangs.")


# Inline result transport fails around 2 MiB encoded; use 1.4 MiB raw by default.
_DEFAULT_REPORT_MAX_BYTES = 1_400_000
# The most a KernelBox returns is what it names as profile_cubin_report_max_bytes, at most this (50 MiB since
# 2026-11-17); one that names nothing is older, and its worker refuses a report_max_bytes over 24 MiB.
_MAX_REPORT_MAX_BYTES = 50 * 1024 * 1024
_UNNAMED_REPORT_MAX_BYTES = 24 * 1024 * 1024
# An inline report rides KernelBox's GPU result, which its router refuses past 64 MiB: inline stays at 24 MiB on
# every KernelBox, so a studio whose reports always travel inline (a public one, a storeless KernelBox) keeps 24 MiB.
_INLINE_REPORT_MAX_BYTES = 24 * 1024 * 1024
# The volume sink bypasses the GPU result ceiling (artifact_read pages the bytes).
_REPORT_SINKS = ("inline", "volume")
_CLOCK_CONTROLS = ("base", "boost", "none")
_CACHE_CONTROLS = ("all", "none")
_RUN_ID_RE = re.compile(r"^rn_[0-9a-f]{8,48}$")

_ADMIN_HINT = (
    "profiling is ADMIN-tier on the KernelBox server (NCU spends and needs "
    "privileged perf counters) — set KBOX_MCP_AGENT to an admin agent in "
    "the token file (KBOX_MCP_TOKEN_FILE), or ask the server operator for "
    "an admin token")
# What to do where a cooperative profile cannot run: a plain launch of a grid.sync() kernel
# traps, so profile it once the server takes the field, or measure it another way.
COOPERATIVE_INSTEAD = (
    "time the cooperative launch with ktime or run (both launch it cooperatively), or profile a "
    "persistent build that launches one block per SM and meets at a ticket barrier (an atomic "
    "counter each block bumps and spins on), which needs no cooperative launch while every block "
    "is resident")
# Request field families landed in different KernelBox redeploys: advice names only the
# families this request actually sent.
_EXTRA_FAMILIES = {
    "clock": ("the clock-frame fields (clock_control/measure_clock)",
              "profile_cubin_clock_controls",
              "drop 'clock_control' and 'measure_clock' — the profile then "
              "runs under ncu's own base-clock pin, which is exactly what "
              "every profile got before the field existed (or, on a host that "
              "refuses the lock, at 'none', named in its summary_header)"),
    "sections": ("the section-set fields (profile/sections)",
                 "profile_cubin_sets",
                 "drop back to the default metrics-only profile (omit "
                 "'profile' and 'sections')"),
    "cache": ("the cache frame (cache_control)",
              "profile_cubin_cache_controls",
              'Remove the cache override to flush caches before every replay pass.'),
    "report": ("the raw-report fields (report/report_max_bytes/report_sink)",
               "profile_cubin_report",
               "untick “keep the .ncu-rep report” on the NCU profile "
               "tab (API: omit 'report') — the metrics still come back, only "
               "the .ncu-rep does not"),
    # no capability names it: an older server refuses the argument before any GPU time
    "cooperative": ("the cooperative launch (cooperative)", None, COOPERATIVE_INSTEAD),
    "smem_carveout": ("the plan's shared-memory carveout (smem_carveout)",
                      "profile_cubin_smem_carveout",
                      "profile a plan without smem_carveout, which shows the driver's own split"),
}


def _caps() -> dict:
    """The KernelBox server's capabilities, or {} when it gives no answer (boundary down, older
    server)."""
    try:
        caps = kbox_client.capabilities()
    except Exception:                          # noqa: BLE001 - an unreachable boundary answers nothing
        return {}
    return caps if isinstance(caps, dict) else {}


def _report_support(report_sink: str):
    """``(sink to use or None to skip the report, note or None)`` from the KernelBox's capabilities.

    Only a definite answer changes anything; an empty one (boundary down, older server) leaves the
    worker's echo as the check, so an old worker does not turn every default profile into a refusal.
    """
    caps = _caps()
    if not caps:
        return report_sink, None
    sinks = caps.get("profile_cubin_report_sinks")
    if caps.get("profile_cubin_report") is not True and not isinstance(sinks, list):
        return None, ("this KernelBox server cannot return the .ncu-rep, so "
                      "the profile ran without it — untick “keep the "
                      ".ncu-rep report” or redeploy KernelBox")
    if report_sink == "volume" and not (isinstance(sinks, list) and "volume" in sinks):
        return "inline", ("this KernelBox server has no volume sink, so the "
                          ".ncu-rep came back inline (at most 1.4 MB)")
    return report_sink, None


def _profiling_unavailable() -> Optional[str]:
    """The KernelBox server's stated reason it cannot profile at all (no perf counters), or None."""
    why = _caps().get("profile_unavailable")
    return why if isinstance(why, str) and why.strip() else None


_SOURCE_SKIP_WHY = ("this KernelBox server cannot return the .ncu-rep the "
                    "per-instruction page is read from, so the profile ran "
                    "without it (the SASS pane's ncu column stays empty) — "
                    "redeploy KernelBox")


def _redeploy_hint(used) -> str:
    """The redeploy hint for exactly the boundary families ``_profile_item_extras`` stamped."""
    fams = ([f for f in _EXTRA_FAMILIES if f in (used or ())]
            or ["clock", "cache", "sections", "report"])
    what = " and ".join(_EXTRA_FAMILIES[f][0] for f in fams)
    caps = " / ".join("`" + _EXTRA_FAMILIES[f][1] + "`" for f in fams if _EXTRA_FAMILIES[f][1])
    back = "; or ".join(_EXTRA_FAMILIES[f][2] for f in fams)
    check = f"Check {caps} in /api/boundary's capabilities and redeploy" if caps else "Redeploy"
    return (f"this request used {what} of the ncu_profile@1 boundary; a "
            f"KernelBox server deployed before that worker half will reject "
            f"them. {check} the server, or {back}")
_REPORT_PAYLOAD_HINT = (
    "the raw .ncu-rep crossed Modal's ~2 MiB RESULT-leg ceiling on its way "
    f"back. Lower 'report_max_bytes' (default {_DEFAULT_REPORT_MAX_BYTES}) "
    "or narrow 'sections' — this is a transport limit, not a token problem")


_MAX_SEED_BUFFER_BYTES = 8 * 1024 * 1024


def _args_spec_to_ncu(args_spec: list) -> Tuple[list, list]:
    """sassrun's args as ncu_profile@1 buffers and args, preserving bytes and scalar casts.

    An imported kernel's ``[buffers]`` rows are hidden buffers and its ``param_bytes`` row becomes
    the byte image (docs/IMPORT_BINARY.md §8.8). A ``CUtensorMap`` becomes a ``tma_desc`` row whose
    ``index`` is the target's position in ``buffers``, since ncu binds every buffer in order.
    """
    buffers, args, encoder, seed_plan = [], [], None, None
    names = {}
    # Index all buffers first: maps can reference later hidden buffers.
    position = {pi: i for i, pi in enumerate(
        pi for pi, a in enumerate(args_spec) if a["kind"] == "buffer")}
    for pi, a in enumerate(args_spec):
        if a["kind"] == "param_bytes":
            from .import_verbs import ncu_param_rows
            args.extend(ncu_param_rows(a, names))
            continue
        if a["kind"] == "tensor_map":
            from rsi_core import tensormap as _tm
            if "tensor_map" not in a:
                raise ValueError(f"parameter {pi} is a CUtensorMap with no "
                                 "binding (plan_generate {name, function, "
                                 "format: \"toml\", comments: true} lists "
                                 "a tensor_map row's keys)")
            if args_spec[a["buffer"]].get("pack"):
                raise ValueError("NCU profiling does not support packed "
                                 "buffers; use an unpacked plan")
            args.append(_tm.wire(a["tensor_map"], "output", position[a["buffer"]]))
            continue
        if a.get("gpu_id") or a.get("num_gpu"):
            args.append({"gpu_id" if a.get("gpu_id") else "num_gpu": mcp_exec._SCALAR_NP[a["ctype"]]})
            continue
        if a["kind"] != "buffer":
            cname, pycast = sasspatch._ELEM_CTYPES[a["ctype"]]
            cval = getattr(C, cname)(pycast(a["value"])).value
            args.append({"scalar": mcp_exec._SCALAR_NP[a["ctype"]], "value": cval})
            continue
        name = f"b{pi}"
        place = {"place": a["place"]} if a.get("place") is not None else {}
        if _page_side.is_table(a):
            # measured-table dwords derive from the target's whole dwords
            tgt = a.get("page_side_of")
            tdw = None
            if tgt is not None:
                ta = args_spec[tgt]
                tdw = (ta["count"] * ELEM_BYTES[ta["elem"]] + 3) // 4
            entry = {"name": name, "dwords": _page_side.ncu_dwords(a["init"], tdw),
                     "seed": _page_side.ncu_seed(a["init"], None if tgt is None else f"b{tgt}"),
                     **place}
        else:
            nbytes = a["count"] * ELEM_BYTES[a["elem"]]
            entry = {"name": name, "dwords": (nbytes + 3) // 4, **place}
            if nbytes <= _MAX_SEED_BUFFER_BYTES:
                seed = mcp_exec._seed_bytes(a, pi)
                entry["seed"] = {"data_b64": base64.b64encode(
                    zlib.compress(seed, 6)).decode(), "encoding": "zlib+b64"}
                if a.get("measured_on"):
                    # an sm_side map and the chip it was measured on: KernelBox measures its own
                    # chip's map when the profile lands on another one
                    entry["measured_on"] = a["measured_on"]
            elif a.get("init", "zero") == "zero" or (
                    a.get("init") == "constant" and mcp_seeds._zero_constant(a.get("value", 0))):
                # default zero allocation is exact; verify any recorded zero digest
                mcp_seeds._check_zero_digest(a, pi)
            else:
                if encoder is None:
                    if kbox_client.capabilities().get("profile_cubin_seed_patterns") is not True:
                        raise ValueError(
                            f"profile buffer {pi} needs {nbytes} exact seed bytes; "
                            "update KernelBox for profile_cubin_seed_patterns support")
                    encoder = mcp_exec.SeedEncoder("NCU profiling")
                    seed_plan = mcp_exec.compile_seeds(args_spec, encoder)
                fast = seed_plan.rows[pi].wire()
                if fast is None or fast[1]["source"] != "pattern" or nbytes % 4:
                    raise ValueError(
                        f"profile buffer {pi} exceeds the {_MAX_SEED_BUFFER_BYTES}-byte "
                        "inline seed limit; use a saved plan with a supported, "
                        "digest-bound recipe and a byte count divisible by four")
                entry["seed"] = fast[0]
        buffers.append(entry)
        names[pi] = name
        if not a.get("hidden"):
            args.append(name)
    return buffers, args


def _validated_metrics(body: dict) -> Optional[list]:
    """An optional raw-ncu-metric list, or None for the mode's default set.

    An explicit list replaces the default; its ``metric_set`` compare key keeps it from being
    diffed against a default-set profile as if the missing rows were zeros.
    """
    m = body.get("metrics")
    if m is None:
        return None
    if not isinstance(m, list) or not m or len(m) > _MAX_PROFILE_METRICS \
            or not all(isinstance(x, str) and x and len(x) <= 256
                       and not any(c.isspace() for c in x) and "," not in x
                       for x in m):
        raise_bad_request(f"'metrics' must be a non-empty list of at most {_MAX_PROFILE_METRICS} "
                          "RAW ncu metric names (no whitespace/commas), or absent for the "
                          "default SpeedOfLight summary set")
    return list(m)


def _validated_profile_mode(body: dict):
    """``(mode, sections, error)``: what to collect, decided on the host.

    ``sections`` alone implies section mode; ``profile: "metrics"`` with ``sections`` refuses.
    """
    raw_mode = body.get("profile")
    raw_sections = body.get("sections")
    if raw_mode is None:
        mode = "sections" if raw_sections is not None else "metrics"
    elif not isinstance(raw_mode, str) or raw_mode.strip().lower() not in PROFILE_MODES:
        return None, None, req400(
            f"'profile' must be one of {list(PROFILE_MODES)}: 'metrics' "
            "(default) is the cheap metrics-only single replay, 'sections' "
            f"collects {list(DEFAULT_SECTIONS)} and produces a .ncu-rep you "
            "can open in Nsight Compute, and the rest are NCU section sets "
            "in increasing order of cost: sol, kbox, basic, "
            "detailed, full, roofline; 'full_no_pm' is full without the PM "
            "sampling timelines, which make a long kernel's report large; "
            "'hardware' is full_no_pm without the sections NCU fills by "
            "instrumenting the SASS, which can take far longer. "
            "Every set replays the kernel many "
            "times over, so they share the longer section timeout")
    else:
        mode = raw_mode.strip().lower()
    preset = list(SECTION_LIST_MODES.get(mode, ()))
    if raw_sections is None:
        return mode, preset, None
    if mode == "metrics":
        return None, None, req400(
            "'sections' cannot be combined with profile='metrics' (a "
            "metrics-only replay collects no sections) — use "
            "profile='sections' or drop 'profile' entirely")
    secs, err = normalize_sections(raw_sections)
    if err is not None:
        return None, None, req400(err)
    instrumented = [s for s in secs if s in INSTRUMENTED_SECTIONS]
    if mode == "hardware" and instrumented:
        # the mode's name promises the profile runs none of the passes that instrument the SASS
        return None, None, req400(
            f"profile 'hardware' leaves out the sections NCU fills by instrumenting the SASS, so it cannot add "
            f"{instrumented}: profile 'full_no_pm' or 'sections' to collect them")
    if mode in ("full_no_pm", "hardware"):
        # the preset first, so the name runs what it promises; explicit sections add to it
        return mode, preset + [s for s in secs if s not in preset], None
    return mode, secs, None


def _validated_report(body: dict) -> Tuple[bool, int, str]:
    """``(want_report, report_max_bytes, report_sink)`` for raw .ncu-rep retrieval.

    The sink defaults to ``volume`` when the worker advertises it, which routes around the
    result-leg cliff, else ``inline`` with its 1.4 MB ceiling.

    Through the private remote transport (rsi_core.serve_mode.remote_keep_nothing), and to a
    storeless KernelBox, which keeps no artifact (kbox_client.inline_only), the report always travels
    inline, the one sink that leaves nothing on KernelBox, up to the worker's ceiling, and either
    ``report`` or ``download_files`` brings it back.
    """
    want = bool_arg(body, "report", "'report' must be a bool — true brings the raw .ncu-rep back and "
                                    "stores it for GET /api/profile_report")
    download = bool_arg(body, "download_files", "'download_files' must be a bool — true when the "
                                                "page saves the .ncu-rep as soon as it exists")
    from .. import kbox_client
    keep_nothing = kbox_client.inline_only()
    sink = body.get("report_sink")
    if sink is None:
        sink = "inline" if keep_nothing else _default_report_sink()
    if not isinstance(sink, str) or sink.lower() not in _REPORT_SINKS:
        raise_bad_request(f"'report_sink' must be one of {list(_REPORT_SINKS)}: 'inline' caps at "
                          f"{_DEFAULT_REPORT_MAX_BYTES} bytes (the GPU result leg); 'volume' "
                          "stages the report on the shared volume, which a --set full report "
                          "needs")
    sink = "inline" if keep_nothing else sink.lower()
    if keep_nothing:
        want = want or download
    ceiling = report_ceiling(sink)
    rmb = body.get("report_max_bytes",
                   ceiling if sink == "volume" or keep_nothing else _DEFAULT_REPORT_MAX_BYTES)
    if isinstance(rmb, bool) or not isinstance(rmb, int) or not 1 <= rmb <= ceiling:
        if keep_nothing:
            more = ("this serve keeps nothing, so every report travels inline and a larger one needs fewer "
                    "sections or fewer launches")
        elif sink == "inline" and _default_report_sink() == "volume" and report_ceiling("volume") > ceiling:
            more = f"for more, use report_sink='volume' (up to {report_ceiling('volume') / (1 << 20):.1f} MiB)"
        else:
            more = "a larger report needs fewer sections or fewer launches"
        raise_bad_request(f"'report_max_bytes' must be an int in [1, {ceiling}] ({ceiling / (1 << 20):.1f} "
                          f"MiB), the most this KernelBox returns on the {sink} sink; {more}")
    return want, int(rmb), sink


def _validated_source(body: dict, mode: str, sections: list) -> bool:
    """Whether to extract the per-instruction SASS page (docs/NCU_SOURCE.md).

    On whenever the mode collects ``SourceCounters``; asked for on a mode that does not, it refuses,
    since an empty page would read as "no stalls anywhere".
    """
    from .ncu_source import SOURCE_SECTION, collects_source
    collected = collects_source(mode, sections)
    want = body.get("source")
    if want is None:
        return collected
    if not isinstance(want, bool):
        raise_bad_request("'source' must be a bool — true extracts the per-instruction stall page "
                          "(ncu's SourceCounters) for the SASS pane")
    if want and not collected:
        raise Refusal(req400(
            f"'source' needs the {SOURCE_SECTION} section, which profile "
            f"mode {mode!r} does not collect: use profile 'full', 'full_no_pm', "
            f"'detailed' or 'sections', or add sections: [\"{SOURCE_SECTION}\"]",
            "source_not_collected"))
    return want


def report_ceiling(sink: str = "volume") -> int:
    """The largest .ncu-rep this KernelBox returns on ``sink``: the size it names, at most _MAX_REPORT_MAX_BYTES,
    else 24 MiB; at most 24 MiB inline."""
    named = _caps().get("profile_cubin_report_max_bytes")
    if isinstance(named, int) and not isinstance(named, bool) and named >= 1:
        ceiling = min(named, _MAX_REPORT_MAX_BYTES)
    else:
        ceiling = _UNNAMED_REPORT_MAX_BYTES
    return ceiling if sink == "volume" else min(ceiling, _INLINE_REPORT_MAX_BYTES)


def _default_report_sink() -> str:
    """``volume`` whenever the deployed worker advertises it, else ``inline`` (an older worker's)."""
    sinks = _caps().get("profile_cubin_report_sinks")
    return "volume" if isinstance(sinks, list) and "volume" in sinks else "inline"


def _validated_clock(body: dict) -> Tuple[Optional[str], bool]:
    """``(clock_control, measure_clock)`` for the NCU clock frame.

    Unset sends neither field but is still a frame: ncu pins base clock itself (H100: 1.590 GHz under
    base, 1.980 under none, a 1.24x per-cycle error). The worker states the frame in ``report.clock``.
    """
    clock = body.get("clock_control")
    if clock is not None:
        if not isinstance(clock, str) or clock.lower() not in _CLOCK_CONTROLS:
            raise_bad_request(f"'clock_control' must be one of {list(_CLOCK_CONTROLS)}: 'base' "
                              "(KernelBox's default) pins the GPU to base clock for run-to-run "
                              "stability; 'none' leaves the boost clock production sees. "
                              "Per-cycle figures compare only within one of them")
        clock = clock.lower()
    measure = bool_arg(body, "measure_clock", "'measure_clock' must be a bool — it adds the two "
                       "counters the clock is derived from, so report.clock.ghz comes back measured")
    return clock, measure


def clock_note(asked: Optional[str], frame) -> Optional[str]:
    """What an agent that never chose a clock should know, or None: with ``clock_control`` unset
    the worker reports ``report.clock.control`` "base", because NCU locked the SM clock there. A
    kernel-lab agent read a B200 per-SM-clock engine's GB/s as low (1.145 GHz at base, about 1.96
    GHz unlocked). ``frame`` is the record's clock (profile_diff.clock_frame); a frame the host
    fixed or forced to "none" is already said in it, so it gets no note."""
    if asked is not None or not isinstance(frame, dict) or frame.get("control") != "base" \
            or frame.get("fixed") or frame.get("fallback"):
        return None
    ghz = frame.get("ghz") if frame.get("measured") else None
    at = f" ({ghz:.3f} GHz measured)" if isinstance(ghz, (int, float)) else ""
    return (f"clock_control was unset, so NCU ran with the SM clock locked at base{at}; a B200 runs "
            "1.145 GHz at base against about 1.96 GHz unlocked. Durations read longer and per-second "
            "rates (bytes/s, FLOP/s) read lower than at the GPU's running clock, and per-cycle figures "
            "compare only within one clock frame. clock_control: \"none\" runs at the GPU's own "
            "clock, and measure_clock: true reports the GHz in profile_record.clock")


def _profile_item_extras(item: dict, want: "ProfileCollection") -> frozenset:
    """Stamp the section/report/clock fields onto the ncu_profile@1 item; -> the families added.

    A metrics-mode item with no report keeps its historical shape, so the default works against an
    older server (docs/KBOX_BOUNDARY.md).
    """
    extras = set()
    if want.clock_control is not None:
        item["clock_control"] = want.clock_control
        extras.add("clock")
    if want.measure_clock:
        item["measure_clock"] = True
        extras.add("clock")
    if want.cache_control is not None:
        item["cache_control"] = want.cache_control
        extras.add("cache")
    if want.mode != "metrics":
        # a section list sends no --set; other real mode names map directly to worker sets
        if want.mode not in SECTION_LIST_MODES:
            item["profile"] = want.mode
        if want.sections:
            item["sections"] = list(want.sections)
        item["metrics"] = list(want.metrics or want.section_default or section_metrics())
        extras.add("sections")
    elif want.metrics is not None:
        item["metrics"] = list(want.metrics)
    if want.cooperative:
        item["cooperative"] = True
        extras.add("cooperative")
    if want.smem_carveout is not None:
        item["smem_carveout"] = want.smem_carveout
        extras.add("smem_carveout")
    if want.wire_report:
        item["return_report"] = True
        item["report_max_bytes"] = want.report_max_bytes
        if want.report_sink == "volume":
            # volume bytes require store_artifact=True for the handoff
            item["report_sink"] = "volume"
            item["store_artifact"] = True
        else:
            item["report_compression"] = "zlib"
            item["store_artifact"] = False
        extras.add("report")
    return frozenset(extras)


_REAL_NCU_SETS = ("basic", "detailed", "full", "roofline", "nvlink", "pmsampling")


def _echo_refusal(res: dict, want: "ProfileCollection") -> Optional[str]:
    """Why the worker's echo of the profile it ran does not match what was asked, or None.

    A skew refuses rather than store a record saying "full" over metrics-only numbers. The legacy
    default path is exempt: an older worker echoes none of this.
    """
    rep = res.get("report")
    if not isinstance(rep, dict):
        return "the worker returned no 'report' echo: nothing shows it ran the profile asked for"
    sections, want_report, clock_control = want.sections, want.wire_report, want.clock_control
    measure_clock, cache_control = want.measure_clock, want.cache_control
    want_mode = "metrics" if want.mode == "metrics" or want.mode in SECTION_LIST_MODES else want.mode
    got_mode = rep.get("profile") or "metrics"
    if got_mode != want_mode:
        return f"the worker ran profile={got_mode!r}; this request asked for profile={want_mode!r}"
    got_set = rep.get("set") or ""
    got_sections = list(rep.get("sections") or [])
    # alias names are not NVIDIA sets: a pre-normalized request echo is not applied provenance
    if got_set and got_set not in _REAL_NCU_SETS:
        return (f"the worker echoed set={got_set!r}, which is not a profile section set: it echoes the "
                f"request before normalization, so its sections echo ({got_sections}) says "
                "nothing either: redeploy that worker (it predates the alias fix)")
    if want_mode != "metrics" and want_mode not in _REAL_NCU_SETS:
        # alias presets merge sections: containment, not exact equality
        if got_set:
            return (f"the worker ran {want_mode!r} with set={got_set!r}; the alias modes collect "
                    "sections without a named section set")
        missing = [s for s in sections if s not in got_sections]
        if not got_sections or missing:
            return (f"the worker collected sections {got_sections} for profile={want_mode!r}"
                    + (f", missing the requested {missing}" if missing else
                       ": an alias mode that collected nothing is a metrics-only run"))
    else:
        want_set = "" if want_mode == "metrics" else want_mode
        if got_set != want_set:
            return (f"the worker ran profile={got_mode!r} set={got_set!r}; this request asked "
                    f"for set={want_set!r}")
        if got_sections != list(sections):
            return (f"the worker collected sections {got_sections}; this request asked for "
                    f"{list(sections)}")
    if bool(rep.get("return_report")) != bool(want_report):
        return (f"the worker's return_report echo is {rep.get('return_report')!r}, but this "
                f"request {'asked for' if want_report else 'did not ask for'} the raw .ncu-rep")
    # a silent inline fallback would take the leg with the transport cliff
    if want_report and want.report_sink == "volume" \
            and (rep.get("sink") or "inline") != "volume":
        return (f"the worker returned the report via {(rep.get('sink') or 'inline')!r}, not the "
                "requested 'volume' sink: it predates report_sink")
    if want.smem_carveout is not None:
        got = rep.get("smem_carveout") if isinstance(rep.get("smem_carveout"), dict) else {}
        if got.get("value") != want.smem_carveout or not got.get("launches"):
            return (f"this request asked for smem_carveout {want.smem_carveout}, but the worker's "
                    f"echo is {rep.get('smem_carveout')!r}: it profiled with the driver's own "
                    "shared-memory split")
    if want.cooperative and rep.get("cooperative") is not True:
        return ("this request asked for a cooperative launch but the worker returned no "
                "report.cooperative echo: it launched the kernel plainly, where grid.sync() is "
                "no barrier")
    # explicitly requested clock/cache fields need an echo; unasked legacy profiles do not
    if cache_control is not None and rep.get("cache_control") != cache_control:
        return (f"this request asked for cache_control={cache_control!r} but the worker echoes "
                f"{rep.get('cache_control')!r}: the numbers are of another cache frame")
    clock = rep.get("clock") if isinstance(rep.get("clock"), dict) else None
    if clock_control is not None or measure_clock:
        if clock is None:
            return (f"this request asked for a clock frame (clock_control={clock_control!r}, "
                    f"measure_clock={measure_clock!r}) but the worker returned no "
                    "'report.clock': it predates the clock fields, so its frame is unknown")
        if clock_control is not None and clock.get("control") != clock_control:
            return (f"the worker applied clock_control={clock.get('control')!r}; this request "
                    f"asked for {clock_control!r}: per-cycle numbers are off by the "
                    "base-to-boost ratio (~1.25x on an H100)")
        if measure_clock and not clock.get("measure_clock"):
            return (f"this request asked for measure_clock=true but the worker's report.clock "
                    f"says measure_clock={clock.get('measure_clock')!r}: the clock counters were "
                    "never collected")
    return None


@dataclass(frozen=True)
class ProfileCollection:
    """What one profile collects and in which frame, decided on the host before any GPU."""
    mode: str
    sections: list
    metrics: Optional[list]             # an explicit metric list; None: the mode's default
    section_default: Optional[list]     # the cubin arch's section metrics
    want_report: bool
    report_max_bytes: int
    report_sink: str
    want_source: bool                   # extract the per-instruction page (docs/NCU_SOURCE.md)
    report_note: Optional[str]          # why the report was skipped or came by another sink
    source_skip: Optional[dict]         # why the per-instruction page was skipped
    clock_control: Optional[str]
    measure_clock: bool
    cache_control: Optional[str]
    timeout_s: float
    launch_count: int
    preset: Optional[str] = None        # a named metric preset (profile_sides), already in metrics
    cooperative: bool = False           # the plan's or request's cooperative launch
    smem_carveout: Optional[int] = None  # the plan's smem_carveout (launch_attrs.py), 0..100

    @property
    def wire_report(self) -> bool:
        """One report request serves the kept bytes and the page extraction."""
        return self.want_report or self.want_source

    def collect(self) -> dict:
        """The reply's ``collect`` block: the request's settings are intent, the worker's echo
        is what applied."""
        return {"mode": self.mode, "sections": list(self.sections),
                "metrics": (list(self.metrics) if self.metrics is not None
                            else (list(self.section_default) if self.mode != "metrics"
                                  else None)),
                "report_requested": self.want_report,
                "report_sink": self.report_sink if self.wire_report else None,
                "source": self.want_source,
                "clock_control": self.clock_control,
                "measure_clock": self.measure_clock,
                "cache_control": self.cache_control,
                **({"preset": self.preset} if self.preset else {})}


def collection_request(body: dict, cubin_path: str) -> ProfileCollection:
    """What a profile of the cubin at ``cubin_path`` collects; a bad field raises its refusal.

    ``body`` is the resolved request, so its ``cooperative`` may be the plan's.
    """
    mode, sections = checked(*_validated_profile_mode(body))
    want_report, report_max_bytes, report_sink = _validated_report(body)
    # source extraction fetches a report even when the caller does not keep it
    want_source = _validated_source(body, mode, sections)
    report_note = source_skip = None
    if want_report or want_source:
        sink, why = _report_support(report_sink)
        if sink is None:
            if want_report:
                report_note = why
            if want_source:
                source_skip = {"requested": True, "stored": False,
                               "code": "report_unsupported", "why": _SOURCE_SKIP_WHY}
            want_report = want_source = False
        elif sink != report_sink:
            report_sink = sink
            report_max_bytes = min(report_max_bytes, _DEFAULT_REPORT_MAX_BYTES)
            if want_report:
                report_note = why
    clock_control, measure_clock = _validated_clock(body)
    cache_control = body.get("cache_control")
    if cache_control is not None and cache_control not in _CACHE_CONTROLS:
        raise_bad_request(f"'cache_control' must be one of {list(_CACHE_CONTROLS)}: 'all' (the "
                          "default: caches flushed before every replay pass, a cold-cache frame) "
                          "or 'none' (each pass starts from the previous pass's cache state)")
    timeout_s = body.get("timeout", default_timeout_s(mode))
    shared = public_ncu_max_s()
    if shared is not None and isinstance(timeout_s, (int, float)) and not isinstance(timeout_s, bool) \
            and timeout_s > public_ncu_run_s(shared):
        raise Refusal(bad_request(
            f"bad 'timeout': one profile may hold this shared server's GPU at most {shared:g} s "
            f"({PUBLIC_NCU_MAX_ENV}), which leaves NCU's passes {public_ncu_run_s(shared):g} s; a private "
            f"server allows up to {_MAX_NCU_TIMEOUT_S:g} s"))
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) \
            or not math.isfinite(timeout_s) or not 1.0 <= float(timeout_s) <= _MAX_NCU_TIMEOUT_S:
        raise Refusal(bad_request(
            f"bad 'timeout': NCU dispatch seconds must be a finite number in "
            f"[1, {_MAX_NCU_TIMEOUT_S:g}] (replay passes multiply kernel wall time): the KernelBox "
            f"server awaits one profile for max(its gpu_task_timeout_s, {_MAX_NCU_TIMEOUT_S:g}s), "
            "queue wait and cold start included, and CUDA Explorer cannot raise that floor"))
    launch_count = body.get("launch_count", 1)
    if not isinstance(launch_count, int) or isinstance(launch_count, bool) \
            or not 1 <= launch_count <= 1024:
        raise Refusal(bad_request("'launch_count' must be an int 1..1024"))
    if body.get("setup"):                 # an empty plan means no setup launches
        # dropping a setup plan would profile the kernel's uninitialised state
        raise_bad_request("'setup' is not implemented on /api/profile, which profiles ONE cubin "
                          "with no setup launches; the worker supports it (ncu_profile@1 "
                          "'setup'): call the KernelBox boundary directly for setup launches")
    cooperative = body.get("cooperative") is not None and bool_arg(
        body, "cooperative", "'cooperative' must be a boolean (true asks for a cooperative grid "
        "launch, what grid.sync() needs) or absent")
    metrics = _validated_metrics(body)
    section_default = section_metrics(_cubin_sm(cubin_path))
    if mode == "hardware":
        section_default = [m for m in section_default if not instrumented_metric(m)]
    preset = profile_sides.validated_preset(body)
    if preset is not None:
        # an explicit list replaces the worker's default one, so the preset sends that too and
        # ncu.summary keeps every figure
        metrics = profile_sides.preset_metrics(
            metrics if metrics is not None else section_default if mode != "metrics"
            else list(profile_sides.WORKER_DEFAULT_METRICS))
        if len(metrics) > _MAX_PROFILE_METRICS:
            raise_bad_request(f"preset {preset!r} brings the metric list to {len(metrics)} names, "
                              f"over the {_MAX_PROFILE_METRICS}-metric boundary cap: send fewer "
                              "'metrics', or use profile 'metrics' instead of a section set")
    _clock_metric_cap(mode, metrics, section_default, measure_clock)
    return ProfileCollection(
        mode=mode, sections=sections, metrics=metrics, section_default=section_default,
        want_report=want_report, report_max_bytes=report_max_bytes, report_sink=report_sink,
        want_source=want_source, report_note=report_note, source_skip=source_skip,
        clock_control=clock_control, measure_clock=measure_clock, cache_control=cache_control,
        timeout_s=float(timeout_s), launch_count=launch_count, preset=preset,
        cooperative=cooperative)


# NCU's predicated-on thread count (thread_inst_executed_true, one of the metrics of the page's default profile)
# clears the uniform predicates UP1 to UP5 in hand-written SASS. Measured on a B200 with a standalone
# repro: every one of 75,776 threads read UP1 to UP5 false after the probe (set as 0x55
# it read 0x41, set as 0x2a it read 0), under NCU 2026.2 and 2026.4 alike, whether UISETP or UR2UP had set them,
# while 63 uniform registers, P0 to P6, UP0, UP6 and a BRA.U.ANY loop came through intact. The SASS megakernel routes
# its warps on UP1 to UP4 (UR2UP, then BRA.U UP4), so its default profile never finished. A patched kernel (SASS
# someone wrote) that names UP2 to UP5 gets its hardware part at once; a request that names its sections still
# profiles them. UP1 is left out, and so is ptxas's own code: ptxas uses only UP0 and UP1 (the megakernel's pure
# CUDA twin, which uses both, finished), so its per-instruction columns, which work today, stay.
# The register only: not a symbol's tail such as a call target's `($k$UP2)`.
NCU_HANG_ROW = re.compile(r"(?<![\w$])UP[2-5](?![\w$])")
NCU_HANG_WHY = "NCU clobbers this kernel's uniform predicates"       # six words, the card's line
NCU_HANG_SOURCE = "NCU 2026.2 and 2026.4 clear UP1 to UP5 while they count predicated-on threads"
NCU_HANG_OFFER = "SASS Trace counts every instruction of this kernel instead."


def ncu_hang_row(cubin: "bytes | str", symbol: str, patched: bool) -> Optional[str]:
    """The first row of ``symbol``'s SASS that NCU's instrumented passes break (NCU_HANG_ROW), or None. Only a
    ``patched`` cubin (a SASS patch or inline-SASS build is active) is read. None too when the cubin cannot be read:
    the profile then runs as asked, and NCU's own limit still stops it."""
    if not patched:
        return None
    from ..inline_sass import matcher
    try:
        fns, _data = matcher.decode_functions(cubin, only=symbol)
    except Exception:                                   # noqa: BLE001 - a listing failure must not stop a profile
        return None
    rows = fns.get(symbol)
    for text in (rows.texts if rows is not None else ()):
        if NCU_HANG_ROW.search(text or ""):
            return " ".join(text.split())
    return None


def hardware_part(want: ProfileCollection, named: bool, hang: Optional[str] = None) -> Optional[ProfileCollection]:
    """What to profile at once when NCU did not finish the page's default profile (full_no_pm with nothing added)
    within its limit: the 'hardware' mode under half that limit (its 13 sections took 30 passes and 33 s on a B200
    megakernel whose full set did not finish in 180 s), its per-instruction page replaced by the reason it is
    missing, which the Profile tab shows on that line. None for any other request, which keeps the refusal it got:
    a person who ``named`` sections (even ones the preset holds) or metrics asked for exactly those.

    With ``hang`` (ncu_hang_row's row), the default profile is not sent at all, because NCU's instrumented passes
    break that SASS: the hardware part runs under the whole limit, and the line says why in six words."""
    if named or want.mode != "full_no_pm" or want.metrics is not None \
            or list(want.sections) != list(FULL_NO_PM_SECTIONS):
        return None
    missing = [s for s in want.sections if s in INSTRUMENTED_SECTIONS]
    if hang is not None:
        limit_s, code, why = want.timeout_s, "ncu_hangs_on_sass", NCU_HANG_WHY
        hint = (f"Not collected: {NCU_HANG_SOURCE}, and this kernel's SASS relies on them ({hang!r}), so the serve "
                f"profiled its {len(HARDWARE_SECTIONS)} hardware sections without the instrumented ones "
                f"({', '.join(missing)}). {NCU_HANG_OFFER}")
    else:
        limit_s, code, hint = max(1.0, want.timeout_s / 2), "instrumented_part_unfinished", None
        why = (f"not collected. NCU did not finish this full_no_pm profile within its {want.timeout_s:g} s limit, "
               f"so these are the counters of a second profile, under a {limit_s:g} s limit, without the "
               f"{len(missing)} sections NCU fills by instrumenting the SASS ({', '.join(missing)}), which hold the "
               "per-instruction counts. Profile mode 'hardware' collects the same without the wait.")
    # a page the boundary could not carry was already cleared from want_source, and its skip still says it was asked
    requested = bool(want.want_source) or bool((want.source_skip or {}).get("requested"))
    skip = {"requested": requested, "stored": False, "code": code, "why": why}
    if hint:
        skip["hint"] = hint
    return replace(want, mode="hardware", timeout_s=limit_s, sections=list(HARDWARE_SECTIONS),
                   section_default=[m for m in want.section_default or section_metrics()
                                    if not instrumented_metric(m)],
                   want_source=False, source_skip=skip)


def _cubin_sm(cubin_path: str) -> Optional[int]:
    """The cubin's SM number (``sm_90a`` -> 90), or None when unreadable."""
    from .run import cubin_arch
    sm = re.match(r"sm_(\d+)", cubin_arch(cubin_path) or "")
    return int(sm.group(1)) if sm else None


def _clock_metric_cap(mode: str, metrics, section_default, measure_clock: bool) -> None:
    """The worker appends the clock counters to the metric list and then caps the total: a
    request over the cap would reserve a GPU and die."""
    effective = (metrics if metrics is not None
                 else (section_default if mode != "metrics" else None))
    if not measure_clock or effective is None:
        return
    added = [m for m in _CLOCK_METRICS if m not in effective]
    if len(effective) + len(added) > _MAX_PROFILE_METRICS:
        raise_bad_request(f"'metrics' has {len(effective)} names and measure_clock adds "
                          f"{len(added)} more ({', '.join(added)}): over the "
                          f"{_MAX_PROFILE_METRICS}-metric boundary cap, which the worker checks "
                          "after appending them. Drop a metric or unset measure_clock")
