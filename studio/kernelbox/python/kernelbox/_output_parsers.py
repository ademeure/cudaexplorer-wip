"""Pure-Python digests of noisy ncu, compute-sanitizer and benchmark
output for MCP failure entries."""
from __future__ import annotations

import re


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(s):
    return _ANSI_RE.sub("", s)


def _summarize_errors(raw):
    """Unique [kbox] ERROR lines from captured output."""
    lines = _strip_ansi(raw).splitlines()
    errors = []
    seen = set()
    for line in lines:
        stripped = line.strip()
        if ("ERROR:" in stripped or "FAIL:" in stripped) and stripped not in seen:
            msg = stripped
            if msg.startswith("[kbox]"):
                msg = msg[len("[kbox]"):].strip()
            errors.append(msg)
            seen.add(stripped)
    return "\n".join(errors) if errors else _strip_ansi(raw).strip()


def _compact_lines(raw, limit=12):
    # 4096 chars is far above any real dump line; the marker says it was cut.
    _MAX_CHARS_PER_LINE = 4096
    out = []
    for line in _strip_ansi(raw).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped) > _MAX_CHARS_PER_LINE:
            stripped = (stripped[:_MAX_CHARS_PER_LINE]
                        + " ... [kbox: line truncated]")
        out.append(stripped)
        if len(out) >= limit:
            break
    return out


def _extract_ncu_summary(raw):
    lines = _strip_ansi(raw).splitlines()
    summary = []
    printing = False
    for line in lines:
        stripped = line.strip()
        if not printing:
            if (stripped.endswith(")")
                    and "Context" in stripped and "CC" in stripped):
                summary.append(stripped)
            if "Section: GPU Speed Of Light Throughput" in line:
                printing = True
            continue
        if (stripped.startswith("Section:")
                or stripped.startswith("OPT ")
                or stripped.startswith("INF ")):
            break
        if (not stripped
                or stripped.startswith("---")
                or stripped.startswith("Metric Name")):
            continue
        summary.append(stripped)
    return summary or _compact_lines(raw)


def _parse_ncu_number(value):
    text = str(value).replace(",", "").strip()
    try:
        if text.lower() in {"nan", "+nan", "-nan", "inf", "+inf", "-inf"}:
            return None
        return float(text)
    except ValueError:
        return None


def _extract_ncu_metrics(raw):
    """Nsight Compute's text tables by section, conservatively: rows of 2-3 columns split on two
    or more spaces, advisory text ignored, raw strings kept beside derived numbers."""
    sections = {}
    current = None
    in_table = False
    for line in _strip_ansi(raw).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("Section:"):
            current = stripped.split(":", 1)[1].strip()
            sections.setdefault(current, {})
            in_table = False
            continue
        if current is None:
            continue
        if stripped.startswith("---"):
            in_table = True
            continue
        if stripped.startswith(("Metric Name", "OPT ", "WRN ", "INF ")):
            continue
        if (not in_table
                or stripped.startswith("-----")
                or stripped.startswith("Check ")
                or stripped.startswith("Every ")
                or stripped.startswith("Out of ")
                or stripped.startswith("This ")
                or stripped.startswith("See ")
                or stripped.startswith("Look at ")):
            continue
        parts = re.split(r"\s{2,}", stripped)
        if len(parts) == 2:
            name, value = parts
            unit = ""
        elif len(parts) >= 3:
            name, unit, value = parts[0], parts[1], parts[-1]
        else:
            continue
        name = name.strip()
        if not name or name in {"Metric Name"}:
            continue
        value = value.strip()
        item = {"value": value}
        if unit:
            item["unit"] = unit.strip()
        numeric = _parse_ncu_number(value)
        if numeric is not None:
            item["numeric"] = numeric
        sections[current][name] = item
    return sections


_NCU_KEY_METRIC_PATHS = (
    ("GPU Speed Of Light Throughput", "Duration"),
    ("GPU Speed Of Light Throughput", "Compute (SM) Throughput"),
    ("GPU Speed Of Light Throughput", "Memory Throughput"),
    ("GPU Speed Of Light Throughput", "DRAM Throughput"),
    ("GPU Speed Of Light Throughput", "L1/TEX Cache Throughput"),
    ("GPU Speed Of Light Throughput", "L2 Cache Throughput"),
    ("Memory Workload Analysis", "Memory Throughput"),
    ("Memory Workload Analysis", "Mem Busy"),
    ("Memory Workload Analysis", "Max Bandwidth"),
    ("Memory Workload Analysis", "L1/TEX Hit Rate"),
    ("Memory Workload Analysis", "L2 Hit Rate"),
    ("Launch Statistics", "Block Size"),
    ("Launch Statistics", "Grid Size"),
    ("Launch Statistics", "Registers Per Thread"),
    ("Launch Statistics", "Static Shared Memory Per Block"),
    ("Launch Statistics", "Dynamic Shared Memory Per Block"),
    ("Launch Statistics", "Waves Per SM"),
    ("Occupancy", "Theoretical Occupancy"),
    ("Occupancy", "Achieved Occupancy"),
    ("Occupancy", "Achieved Active Warps Per SM"),
    ("Scheduler Statistics", "Issued Warp Per Scheduler"),
    ("Scheduler Statistics", "No Eligible"),
    ("Scheduler Statistics", "Eligible Warps Per Scheduler"),
    ("Warp State Statistics", "Warp Cycles Per Issued Instruction"),
    ("Warp State Statistics", "Warp Cycles Per Executed Instruction"),
    ("Warp State Statistics", "Avg. Active Threads Per Warp"),
)


def _extract_ncu_key_metrics(metrics):
    out = {}
    for section, metric in _NCU_KEY_METRIC_PATHS:
        value = metrics.get(section, {}).get(metric)
        if value is not None:
            out[f"{section}.{metric}"] = value
    return out


def _extract_sanitizer_summary(raw):
    lines = _compact_lines(raw, limit=20)
    highlighted = [
        line for line in lines
        if ("ERROR SUMMARY" in line
            or "Invalid" in line
            or "No memory errors detected" in line
            or line.startswith("Full log:")
            or line.startswith("compute-sanitizer")
            or line.startswith("compute-analyzer"))
    ]
    return highlighted or lines


def _sanitizer_found_errors(raw):
    clean = _strip_ansi(raw)
    for match in re.finditer(r"ERROR SUMMARY:\s*(\d+)", clean):
        if int(match.group(1)) > 0:
            return True
    return any(token in clean for token in (
        "Invalid __global__", "Invalid __shared__",
        "Invalid __local__", "Invalid global"))
