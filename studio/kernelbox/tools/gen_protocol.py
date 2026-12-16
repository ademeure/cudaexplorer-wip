#!/usr/bin/env python3
"""Single-source protocol generator for KernelBox C headers and stdlib-only Python constants.

Reads ``tools/kbox_protocol_spec.json`` and emits:
  - ``tools/kbox_protocol_gen.h``
  - ``python/kernelbox/_worker_proto_gen.py``

Run ``python3 tools/gen_protocol.py --check`` in CI or tests to verify neither
generated file drifted from the JSON specification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TOOLS_DIR.parent
SPEC_PATH = TOOLS_DIR / "kbox_protocol_spec.json"
OUT_C_PATH = TOOLS_DIR / "kbox_protocol_gen.h"
OUT_PY_PATH = ROOT_DIR / "python" / "kernelbox" / "_worker_proto_gen.py"


def load_spec(path: Path = SPEC_PATH) -> dict:
    """Load the canonical protocol specification JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_bit_map(name: str, mapping: dict[str, int]) -> None:
    vals = list(mapping.values())
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in vals):
        raise ValueError(f"{name} bit positions must be non-negative ints: {mapping!r}")
    if len(set(vals)) != len(vals):
        raise ValueError(f"{name} contains duplicate bit positions: {mapping!r}")


def render_c_header(spec: dict) -> str:
    """Render ``tools/kbox_protocol_gen.h`` deterministically from *spec*."""
    assert spec["capability_bits"]["WORKER_CAP_ARENA_APPEND"] == 0
    assert spec["capability_bits"]["WORKER_CAP_ARENA_REPLACE"] == 1
    _validate_bit_map("capability_bits", spec["capability_bits"])
    _validate_bit_map("flag_bits", spec["flag_bits"])
    lim = spec["limits"]
    arena = spec["arena_slots"]
    la = spec["launch_attrs"]
    lines = [
        "/* GENERATED FILE -- DO NOT EDIT BY HAND.",
        " * Source: tools/kbox_protocol_spec.json via tools/gen_protocol.py.",
        " */",
        "#ifndef KBOX_PROTOCOL_GEN_H",
        "#define KBOX_PROTOCOL_GEN_H",
        "",
        f"#define WORKER_PROTOCOL_VERSION {spec['protocol_version']}",
        f"#define WORKER_HELLO_MAGIC 0x{spec['hello_magic']:08X}u",
        f"#define WORKER_SERVER_HELLO_LEN {spec['server_hello_len']}u",
        f"#define WORKER_SERVER_HELLO_MAX_LEN {spec['server_hello_max_len']}u",
        f"#define IPC_FD_BATCH_MAX {spec['ipc_fd_batch_max']}",
        f"#define WORKER_SHUTDOWN_N 0x{spec['shutdown_n']:X}u",
        "",
        "/* Core buffer & request limits */",
        f"#define MAX_BUFS {lim['MAX_BUFS']}",
        f"#define WORKER_MAX_KERNEL_PARAMS {lim['WORKER_MAX_KERNEL_PARAMS']}",
        f"#define WORKER_ARENA_NAME_LEN {lim['WORKER_ARENA_NAME_LEN']}",
        f"#define WORKER_MAX_PLACED (MAX_BUFS * 2)",
        f"#define WORKER_MAX_PLACED_FDS {lim['WORKER_MAX_PLACED_FDS']}",
        f"#define WORKER_MAX_REPLICA_READ ({lim['WORKER_MAX_REPLICA_READ_BASE']}u << {lim['WORKER_MAX_REPLICA_READ_SHIFT']})",
        f"#define WORKER_MAX_GLOBALS {lim['WORKER_MAX_GLOBALS']}",
        f"#define WORKER_MAX_GLOBAL_NAME {lim['WORKER_MAX_GLOBAL_NAME']}",
        f"#define WORKER_MAX_GLOBAL_BYTES ({lim['WORKER_MAX_GLOBAL_BYTES_BASE']}u << {lim['WORKER_MAX_GLOBAL_BYTES_SHIFT']})",
        f"#define WORKER_MAX_EVENT_POOL {lim['WORKER_MAX_EVENT_POOL']}",
        f"#define WORKER_GLOBAL_ZERO {lim['WORKER_GLOBAL_ZERO']}",
        f"#define WORKER_GLOBAL_WRITE {lim['WORKER_GLOBAL_WRITE']}",
        f"#define WORKER_GLOBAL_READ {lim['WORKER_GLOBAL_READ']}",
        "",
        "/* Arena slot & placement encoding */",
        f"#define WORKER_ARENA_IN {arena['WORKER_ARENA_IN']}",
        f"#define WORKER_ARENA_OUT {arena['WORKER_ARENA_OUT']}",
        f"#define WORKER_ARENA_S0_IN {arena['WORKER_ARENA_S0_IN']}",
        f"#define WORKER_ARENA_S0_OUT {arena['WORKER_ARENA_S0_OUT']}",
        f"#define WORKER_ARENA_S1_IN {arena['WORKER_ARENA_S1_IN']}",
        f"#define WORKER_ARENA_S1_OUT {arena['WORKER_ARENA_S1_OUT']}",
        f"#define WORKER_ARENA_COUNT {arena['WORKER_ARENA_COUNT']}",
        f"#define WORKER_SIDE_ARENA_COUNT {arena['WORKER_SIDE_ARENA_COUNT']}",
        f"#define WORKER_BUF_PLACED_BIT (1ULL << {arena['WORKER_BUF_PLACED_BIT_SHIFT']})",
        f"#define WORKER_BUF_SIDE_SHIFT {arena['WORKER_BUF_SIDE_SHIFT']}",
        "#define WORKER_BUF_SIDE_MASK (7ULL << WORKER_BUF_SIDE_SHIFT)",
        "#define WORKER_BUF_OFFSET_MASK ((1ULL << WORKER_BUF_SIDE_SHIFT) - 1ULL)",
        f"#define WORKER_BUF_SIDE_NONE {arena['WORKER_BUF_SIDE_NONE']}ULL",
        f"#define WORKER_BUF_SIDE_0 {arena['WORKER_BUF_SIDE_0']}ULL",
        f"#define WORKER_BUF_SIDE_1 {arena['WORKER_BUF_SIDE_1']}ULL",
        "",
        "/* 64-bit HELLO capability bits (bit 0 preserved = WORKER_CAP_ARENA_APPEND) */",
    ]
    for name, bit in spec["capability_bits"].items():
        lines.append(f"#define {name} (1ULL << {bit})")
    lines.extend(["", "/* Request types */"])
    for name, val in spec["requests"].items():
        lines.append(f"#define {name} {val}")
    lines.extend(["", "/* Status codes */"])
    for name, val in spec["status_codes"].items():
        lines.append(f"#define {name} {val}")
    lines.extend(["", "/* Request & L2 flush flags */"])
    for name, bit in spec["flag_bits"].items():
        lines.append(f"#define {name} (1u << {bit})")
    lines.extend([
        "",
        "/* Launch attribute sub-protocol */",
        f"#define WORKER_LA_FLAG_REPORT (1u << {la['flag_report_bit']})",
    ])
    for name, bit in la["mask_bits"].items():
        lines.append(f"#define {name} (1u << {bit})")
    lines.extend([
        f"#define WORKER_LA_FEATURE_CARVEOUT (1u << {la['feature_carveout_bit']})",
        f"#define WORKER_LA_SET_V1_BYTES {la['set_v1_bytes']}u",
    ])
    for name, val in la["errors"].items():
        lines.append(f"#define {name} {val}")
    lines.extend(["", "#endif /* KBOX_PROTOCOL_GEN_H */", ""])
    return "\n".join(lines)


def render_python_module(spec: dict) -> str:
    """Render stdlib-only ``python/kernelbox/_worker_proto_gen.py`` from *spec*."""
    assert spec["capability_bits"]["WORKER_CAP_ARENA_APPEND"] == 0
    assert spec["capability_bits"]["WORKER_CAP_ARENA_REPLACE"] == 1
    _validate_bit_map("capability_bits", spec["capability_bits"])
    _validate_bit_map("flag_bits", spec["flag_bits"])
    lim = spec["limits"]
    arena = spec["arena_slots"]
    la = spec["launch_attrs"]
    lines = [
        '"""GENERATED FILE -- DO NOT EDIT BY HAND.',
        "",
        "Generated from tools/kbox_protocol_spec.json by tools/gen_protocol.py.",
        "Remains strictly stdlib-only so torch-free modules may import it safely.",
        '"""',
        "from __future__ import annotations",
        "",
        f"_WORKER_PROTOCOL_VERSION = {spec['protocol_version']}",
        f"_WORKER_HELLO_MAGIC = 0x{spec['hello_magic']:08X}",
        f"_WORKER_SERVER_HELLO_LEN = {spec['server_hello_len']}",
        f"_WORKER_SERVER_HELLO_MAX_LEN = {spec['server_hello_max_len']}",
        f"_IPC_FD_BATCH_MAX = {spec['ipc_fd_batch_max']}",
        f"_WORKER_SHUTDOWN_N = 0x{spec['shutdown_n']:X}",
        "",
        f"_MAX_BUFS = {lim['MAX_BUFS']}",
        f"_WORKER_MAX_KERNEL_PARAMS = {lim['WORKER_MAX_KERNEL_PARAMS']}",
        f"_WORKER_ARENA_NAME_LEN = {lim['WORKER_ARENA_NAME_LEN']}",
        f"_WORKER_MAX_PLACED = {lim['MAX_BUFS'] * 2}",
        f"_WORKER_MAX_PLACED_FDS = {lim['WORKER_MAX_PLACED_FDS']}",
        f"_WORKER_MAX_REPLICA_READ = {lim['WORKER_MAX_REPLICA_READ_BASE']} << {lim['WORKER_MAX_REPLICA_READ_SHIFT']}",
        f"_WORKER_MAX_GLOBALS = {lim['WORKER_MAX_GLOBALS']}",
        f"_WORKER_MAX_GLOBAL_NAME = {lim['WORKER_MAX_GLOBAL_NAME']}",
        f"_WORKER_MAX_GLOBAL_BYTES = {lim['WORKER_MAX_GLOBAL_BYTES_BASE']} << {lim['WORKER_MAX_GLOBAL_BYTES_SHIFT']}",
        f"_WORKER_MAX_EVENT_POOL = {lim['WORKER_MAX_EVENT_POOL']}",
        f"_WORKER_GLOBAL_ZERO = {lim['WORKER_GLOBAL_ZERO']}",
        f"_WORKER_GLOBAL_WRITE = {lim['WORKER_GLOBAL_WRITE']}",
        f"_WORKER_GLOBAL_READ = {lim['WORKER_GLOBAL_READ']}",
        "",
        f"_ARENA_IN = {arena['WORKER_ARENA_IN']}",
        f"_ARENA_OUT = {arena['WORKER_ARENA_OUT']}",
        f"_ARENA_S0_IN = {arena['WORKER_ARENA_S0_IN']}",
        f"_ARENA_S0_OUT = {arena['WORKER_ARENA_S0_OUT']}",
        f"_ARENA_S1_IN = {arena['WORKER_ARENA_S1_IN']}",
        f"_ARENA_S1_OUT = {arena['WORKER_ARENA_S1_OUT']}",
        f"_ARENA_COUNT = {arena['WORKER_ARENA_COUNT']}",
        f"_SIDE_ARENA_COUNT = {arena['WORKER_SIDE_ARENA_COUNT']}",
        f"_WORKER_BUF_PLACED_BIT = 1 << {arena['WORKER_BUF_PLACED_BIT_SHIFT']}",
        f"_WORKER_BUF_SIDE_SHIFT = {arena['WORKER_BUF_SIDE_SHIFT']}",
        "_WORKER_BUF_SIDE_MASK = 7 << _WORKER_BUF_SIDE_SHIFT",
        "_WORKER_BUF_OFFSET_MASK = (1 << _WORKER_BUF_SIDE_SHIFT) - 1",
        f"_WORKER_BUF_SIDE_NONE = {arena['WORKER_BUF_SIDE_NONE']}",
        f"_WORKER_BUF_SIDE_0 = {arena['WORKER_BUF_SIDE_0']}",
        f"_WORKER_BUF_SIDE_1 = {arena['WORKER_BUF_SIDE_1']}",
        "",
    ]
    for name, bit in spec["capability_bits"].items():
        lines.append(f"_{name} = 1 << {bit}")
    lines.append("")
    for name, val in spec["requests"].items():
        lines.append(f"_{name} = {val}")
    lines.append("")
    for name, val in spec["status_codes"].items():
        lines.append(f"{name} = {val}")
    lines.append("")
    for name, bit in spec["flag_bits"].items():
        lines.append(f"_{name} = 1 << {bit}")
    lines.extend([
        "",
        f"WORKER_LA_FLAG_REPORT = 1 << {la['flag_report_bit']}",
    ])
    for name, bit in la["mask_bits"].items():
        lines.append(f"{name} = 1 << {bit}")
    lines.extend([
        f"WORKER_LA_FEATURE_CARVEOUT = 1 << {la['feature_carveout_bit']}",
        f"WORKER_LA_SET_V1_BYTES = {la['set_v1_bytes']}",
        f"WORKER_LA_SET_BYTES = {la['set_bytes']}",
        f"WORKER_LA_REPORT_BYTES = {la['report_bytes']}",
        "WORKER_LA_ERRORS = {",
    ])
    for name, val in la["errors"].items():
        lines.append(f"    {name!r}: {val},")
    lines.extend(["}", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate or check KernelBox protocol C and Python files.")
    ap.add_argument("--check", action="store_true", help="verify generated files match kbox_protocol_spec.json")
    args = ap.parse_args(argv)
    spec = load_spec()
    targets = {
        OUT_C_PATH: render_c_header(spec),
        OUT_PY_PATH: render_python_module(spec),
    }
    if args.check:
        bad = []
        for path, expected in targets.items():
            actual = path.read_text(encoding="utf-8") if path.exists() else None
            if actual != expected:
                bad.append(str(path))
        if bad:
            print(f"gen_protocol: out of date: {', '.join(bad)}")
            return 1
        return 0
    for path, content in targets.items():
        path.write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
